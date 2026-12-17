"""
The coarse levels of a project's labels, made for viewers as they ask.

A viewer zoomed out far enough to see the whole volume can't fetch every
full-resolution label chunk, so the label zarr also offers `class_1`,
`class_2`, ... : the labels at the image's pyramid levels 1, 2, ... (`class` is
level 0). They have the image's level shapes, and a voxel at level k covers the
same block of the volume as the image's voxel there. Chunks stay 64-cubed.

These levels exist only to be looked at. Edits never touch them, and
training, exports, accepts, and segmentation read the full resolution labels.
How a level shrinks the one below it (`downsample_labels`) is in
`ml4paleo.labels.pyramid`. A class that has been retired still has its
voxels in the chunks, but viewers draw them as nothing, so here they count as
unlabeled and can't outvote a class that shows.

A chunk of level k is made from the chunks of level k - 1 under it (level 1,
from the full resolution chunks), when someone asks for it:

- What it was made from is known without reading any pixels. A level-k chunk
  covers a box of full-resolution chunks (`footprint`), and every edit of one
  of those chunks (an undo or redo too) raises its version. So the sum of the
  versions of the chunks in the box says exactly which state of the labels the
  chunk shows: it goes up whenever anything in the box changes. One query on
  the label chunk rows gives it, with how many of the chunks have labels. The
  sum is the chunk's `X-Pyramid-Version`, and its `ETag` has it too, so a
  viewer's revalidation costs one query. A chunk with no labeled chunk under
  it is simply missing (unlabeled), as at level 0. The `ETag` also names what
  else the pixels follow: the image whose levels these are, and the shape and
  factors of each (replacing the image can change them, labels unchanged), the
  retired classes, but only for a chunk that has voxels of any of them (the
  same query says so, testing each chunk's voxel counts per class once, for
  up to `TESTED_RETIRED` classes: it runs on every request, and its cost grows
  with the classes it looks for), so retiring a class changes the chunks that
  have retired voxels (of it, or of an earlier one) and none of the others, and
  `RULE_VERSION`. It is only unique to its URL: two chunks can have the same one.
- A computed chunk is kept, as the bytes a viewer gets, in a cache that holds
  the most recently used ones under a memory limit. Its key includes that sum,
  so an edit leaves the stale copy behind rather than finding it. An edit
  therefore costs recomputing the chunk above it at each level, each from one
  new chunk and seven cached ones, and an untouched chunk is never recomputed.
  A chunk that is made and shows nothing (everything under it is of retired
  classes) is kept like any other, as an empty one: it took the same work to
  find out, and asking again must not do it again.
- Nothing is cached below level 1, so the first request for a chunk high in
  the pyramid has to build everything under it, which can mean reading every
  labeled chunk below. One request works on that for about a second and a half,
  or until it has read 512 stored chunks (`seconds`, `blobs`), and always
  finishes the chunk it is on. Then it gives up with `Busy`, having cached what
  it made. The viewer asks again and carries on from there, so no request holds
  the server for long however big the volume, and each is cheap once the levels
  below it are cached.
- What a build finished is kept until the chunk above it is made. A request
  that gives up has only its finished chunks (the ones under a chunk not yet
  made) to show for it, and the next request needs them. So they are pinned:
  they are exempt from the cache's limit (up to a limit of their own, `PIN_BYTES`
  or the cache's, whichever is more) and are released when the chunk above them
  is made, or after two minutes if nobody asks again, so a build nobody comes
  back to can't hold memory.
- Requests share the work, and the memory it takes is bounded. A chunk is
  built by one request at a time: another that wants it waits for that build
  (and gets `Busy` if it gives up). A chunk of level 1 is read and shrunk, or a
  chunk of a higher level combined, only when one of a few slots is free, and a
  request that would queue behind too many others, or for longer than it may
  wait for anything (what is left of its time and a few seconds more, whether
  for a slot or for other requests' builds, in all), gets `Busy`. The
  slots are never held while waiting for another chunk, so they can't deadlock;
  a request holds no database connection while it waits for one, or for
  storage.
- Each process has its own cache, so a build one process made is not another's:
  asked in turn, several processes would each make the same chunks, and they
  would start over after a restart. So a chunk that stands for many labeled
  chunks (`STORED_COUNT`), and so took long to make, is also kept in the
  project's label storage, under `pyramid/`, as one object per chunk (replaced
  when the chunk changes, headed by the state it shows, which has to be the one
  asked for to be used). It is a cache of what can be made again: if it can't
  be read or written, the chunk is made without it.
"""

import asyncio
import contextlib
import functools
import hashlib
import logging
import math
import struct
import time
import uuid
import zlib
from collections import OrderedDict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import obstore
from sqlalchemy import Integer, Text, and_, func, literal, select
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from ml4paleo.labels import LABEL_CHUNK_ZYX, UNLABELED
from ml4paleo.labels.codec import blob_key, decode_chunk, encode_chunk
from ml4paleo.labels.pyramid import downsample_labels
from ml4paleo.ome import (
    DEFAULT_CHUNK_ZYX,
    OME_VERSION,
    SPATIAL_AXES,
    LevelSpec,
    plan_levels,
)

from .db import LabelChunk, LabelClass

log = logging.getLogger(__name__)

ChunkKey = tuple[int, int, int]
Box = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
# A chunk's place in the cache: level, chunk, labeled chunks, versions.
_KEY = struct.Struct(">BIIIIq")

# Bump when `downsample_labels` or the chunk codec changes the bytes a chunk
# is made of, so viewers drop the chunks they kept (and chunks kept in storage,
# which outlast deploys, aren't used). A test pins both. How the levels are
# planned (`plan_levels`, `levels_of`) needs no bump: a plan's digest names
# every level's shape and factors, so a change to them is a change of plan.
RULE_VERSION = 2
# Memory for cached chunks, in each API process.
CACHE_BYTES = 64 * 1024 * 1024
# How long one request works on a chunk, and how many stored chunks it reads,
# before it gives up and asks the viewer to come back. Shrinking a chunk takes
# from under a millisecond (a few classes in big regions) to 5 ms (many classes,
# mixed everywhere), so a request makes some hundreds.
SECONDS = 1.5
BLOBS = 512
# How many retired classes a chunk's voxel counts are tested for (see `_seen`).
# Every request pays for the test, and it costs more the more there are (the
# state of the top chunk of 500,000 label rows takes 15 ms to tell with none
# retired, 22 with one, and 38 with sixteen; testing for the 253 classes a
# project can come to have retired takes 150 to 430 ms). A project that has
# retired more than this is rare, so past it every chunk follows the retired
# classes, as if it had voxels of them.
TESTED_RETIRED = 16
# Pieces of work (the chunks under a chunk of level 1 read and shrunk, or a
# chunk of a higher level combined) running at once in each process, and how
# many more may wait for a slot before a request is turned away.
BUILD_SLOTS = 2
BUILD_QUEUE = 8
# How much longer than its own budget a request waits, in all, for the builds
# of others and for a slot to work in.
WAIT_SECONDS = 5
# How long chunks a build finished stay pinned without anyone using them, and
# the least memory (more, if the cache is bigger) they may take in all. A build
# has at most seven chunks per level pinned, so this is room for several.
PIN_SECONDS = 120
PIN_BYTES = 16 * 1024 * 1024
# A chunk that stands for at least this many labeled chunks (a few hundred
# milliseconds' work, however it is spread over requests) is also kept in
# storage.
STORED_COUNT = 64
# What a cached chunk costs besides its bytes: its key, the cache's own entry
# for it, and a pinned one's pin. Measured for tiny chunks, which are the ones
# it matters for: 253 bytes, or 333 pinned (a test checks).
ENTRY_OVERHEAD = 320
# What a chunk that shows nothing is, as kept in the cache and in storage (a
# chunk is never empty otherwise).
_NOTHING = b""


class Busy(Exception):
    """
    The chunk takes more work than one request does. What was done is kept:
    ask again.
    """


class MissingBlob(Exception):
    """
    A label chunk the database lists isn't in storage.
    """


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """
    Which state of the labels a chunk shows: how many full-resolution chunks
    under it have labels, the sum of the versions of all the chunks under it,
    erased ones too (which only goes up), and the project's retired classes if
    any of them has voxels in them, as those are left out of what it shows
    (none otherwise: with no voxels of them, which are retired doesn't matter;
    all of them, if there are too many to tell).
    """

    count: int
    versions: int
    retired: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Plan:
    """
    What a project's coarse levels follow besides its labels: the image whose
    levels they share, the levels themselves, and the classes retired, which
    they leave out.
    """

    image: uuid.UUID
    levels: list[LevelSpec]
    retired: frozenset[int] = frozenset()

    @functools.cached_property
    def _levels_digest(self) -> bytes:
        digest = hashlib.blake2s(self.image.bytes, digest_size=6)
        for level in self.levels:
            digest.update(struct.pack(">6Q", *level.shape_zyx, *level.factor_zyx))
        return digest.digest()

    def digest(self, retired: frozenset[int]) -> bytes:
        """
        Says in a few bytes what a chunk's pixels follow besides the versions
        of the labels under it: the image and its levels, and the `retired`
        classes they leave out, which is all the project's if the chunk has
        voxels of any of them and none if it hasn't. So a chunk without retired
        voxels has the digest it had before any class was retired, whatever is
        retired since (if no more than `TESTED_RETIRED` are).
        """
        digest = hashlib.blake2s(self._levels_digest, digest_size=6)
        digest.update(bytes(sorted(retired)))
        return digest.digest()

    def etag(self, level: int, state: Fingerprint) -> str:
        z, y, x = self.levels[level].factor_zyx
        digest = self.digest(state.retired).hex()
        return f'"p{RULE_VERSION}.{digest}.{z}.{y}.{x}.{state.versions}"'


def retry_after(level: int, key: ChunkKey) -> int:
    """
    Seconds to tell a viewer to wait before asking for a chunk again: one or
    two, by the chunk, so chunks asked for together don't all come back at once.
    """
    return 1 + zlib.crc32(f"{level}/{key[0]}/{key[1]}/{key[2]}".encode()) % 2


def array_name(level: int) -> str:
    """
    The label zarr's array for a level of the pyramid.
    """
    return "class" if level == 0 else f"class_{level}"


def levels_of(manifest: Mapping) -> list[LevelSpec]:
    """
    The levels of a project's labels, which are its image's. Images don't
    record them, but a pyramid follows from the shape and voxel size, so
    this plans it as ingest did, for the 64-cubed chunks every image has (an
    image made with others would need its levels recorded in its manifest). If
    a scan stops early, labels can still be reduced on demand all the way
    from level 0, while the worker builds the remaining image levels. More
    levels than planned indicates a different layout.
    """
    z, y, x = manifest["shape_czyx"][1:]
    try:
        levels = plan_levels(
            (z, y, x), manifest.get("voxel_size_zyx"), DEFAULT_CHUNK_ZYX
        )
    except (TypeError, ValueError) as exc:
        _warn(f"An image's levels can't be planned: {exc}")
        return [LevelSpec("0", (z, y, x), (1, 1, 1))]
    declared = manifest.get("levels")
    if isinstance(declared, int) and not 1 <= declared <= len(levels):
        _warn(f"An image has {declared} levels, not the {len(levels)} planned")
        return levels[:1]
    return levels


def multiscales(manifest: Mapping, levels: Sequence[LevelSpec]) -> dict:
    """
    The `ome` attribute that makes the label zarr's arrays one multiscale
    volume for viewers that read OME-Zarr 0.5 (Neuroglancer opens a group of
    arrays as a pyramid only when its metadata lists them this way): axes
    z, y, x, and a dataset for each of `levels`, named as the arrays are, with
    the scale of a voxel there, which is the image's voxel size times the
    level's factors. A voxel size that is missing, or isn't three positive
    numbers, is taken as one along each axis with no unit, as images are made
    without one.
    """
    size, unit = _voxel_size(manifest)
    scales = [
        [s * f for s, f in zip(size, spec.factor_zyx, strict=True)] for spec in levels
    ]
    if not all(math.isfinite(s) for scale in scales for s in scale):
        unit = None
        scales = [[float(f) for f in spec.factor_zyx] for spec in levels]
    axes = [
        {"name": axis, "type": "space", **({"unit": unit} if unit else {})}
        for axis in SPATIAL_AXES
    ]
    datasets = [
        {
            "path": array_name(level),
            "coordinateTransformations": [{"type": "scale", "scale": scale}],
        }
        for level, scale in enumerate(scales)
    ]
    return {
        "version": OME_VERSION,
        "multiscales": [{"name": "labels", "axes": axes, "datasets": datasets}],
    }


def _voxel_size(manifest: Mapping) -> tuple[tuple[float, float, float], str | None]:
    """
    An image's voxel size (z, y, x) and its unit, as its OME-Zarr records
    them: one voxel along each axis, and no unit, when the size isn't known.
    """
    raw, unit = manifest.get("voxel_size_zyx"), manifest.get("unit")
    try:
        z, y, x = (float(v) for v in raw or ())
    except (TypeError, ValueError):
        return (1.0, 1.0, 1.0), None
    if not all(math.isfinite(v) and v > 0 for v in (z, y, x)):
        return (1.0, 1.0, 1.0), None
    return (z, y, x), unit if isinstance(unit, str) and unit else None


@functools.cache
def _warn(message: str) -> None:
    # Once per message: this runs for every request.
    log.warning(message)


def grid(level: LevelSpec) -> ChunkKey:
    """
    How many chunks a level has along each axis.
    """
    z, y, x = (
        -(-n // c) for n, c in zip(level.shape_zyx, LABEL_CHUNK_ZYX, strict=True)
    )
    return (z, y, x)


def footprint(level: LevelSpec, key: ChunkKey) -> Box:
    """
    The full-resolution chunks under a chunk of `level`, as half-open ranges
    of chunk positions. A chunk covers 64 voxels of its level along each axis,
    which are 64 times the level's factor full-resolution voxels.
    """
    z, y, x = ((c * f, (c + 1) * f) for c, f in zip(key, level.factor_zyx, strict=True))
    return (z, y, x)


def _step(levels: Sequence[LevelSpec], level: int) -> ChunkKey:
    """
    How many voxels of `level - 1` make one voxel of `level`, along each axis.
    """
    below = levels[level - 1].factor_zyx
    z, y, x = (a // b for a, b in zip(levels[level].factor_zyx, below, strict=True))
    return (z, y, x)


def _within(project_id: uuid.UUID, box: Box):
    (z0, z1), (y0, y1), (x0, x1) = box
    return and_(
        LabelChunk.project_id == project_id,
        LabelChunk.cz >= z0,
        LabelChunk.cz < z1,
        LabelChunk.cy >= y0,
        LabelChunk.cy < y1,
        LabelChunk.cx >= x0,
        LabelChunk.cx < x1,
    )


# Chunks that have labels, and the versions of every chunk in the box.
_COUNT = func.count(LabelChunk.class_sha)
_VERSIONS = func.coalesce(func.sum(LabelChunk.version), 0)


def _seen(retired: frozenset[int]) -> list:
    """
    The column that says whether any of the chunks in a box has voxels of a
    retired class (a chunk's counts of its voxels per class say): one test of
    each chunk however many classes are retired, which matters, since a viewer
    asks for the state of a chunk on every request and the top chunk's box is
    every chunk of the project. No column if none are retired, or too many to
    test (`TESTED_RETIRED`).
    """
    if not retired or len(retired) > TESTED_RETIRED:
        return []
    names = literal([str(value) for value in sorted(retired)], type_=ARRAY(Text))
    return [func.coalesce(func.bool_or(LabelChunk.class_counts.has_any(names)), False)]


def _present(retired: frozenset[int], seen: Iterable) -> frozenset[int]:
    """
    What a chunk's fingerprint says of the retired classes: all of them if any
    has voxels in it (see `Plan.digest`), or if there were too many to test,
    else none.
    """
    return retired if any(seen) or len(retired) > TESTED_RETIRED else frozenset()


async def fingerprint(
    db: AsyncSession,
    project_id: uuid.UUID,
    levels: Sequence[LevelSpec],
    level: int,
    key: ChunkKey,
    retired: frozenset[int] = frozenset(),
) -> Fingerprint:
    """
    Which state of the labels a chunk of `level` shows (one query), and
    whether any of the `retired` classes has voxels in it.
    """
    box = footprint(levels[level], key)
    row = (
        await db.execute(
            select(_COUNT, _VERSIONS, *_seen(retired)).where(_within(project_id, box))
        )
    ).one()
    return Fingerprint(
        count=int(row[0]), versions=int(row[1]), retired=_present(retired, row[2:])
    )


async def _children(
    db: AsyncSession,
    project_id: uuid.UUID,
    levels: Sequence[LevelSpec],
    level: int,
    key: ChunkKey,
    retired: frozenset[int] = frozenset(),
) -> dict[ChunkKey, Fingerprint]:
    """
    The chunks of `level - 1` under a chunk of `level` that have labels, and
    their fingerprints, in one query (grouping the full-resolution chunks by
    the chunk of `level - 1` they are in).
    """
    fz, fy, fx = levels[level - 1].factor_zyx
    gz = LabelChunk.cz.op("/", return_type=Integer)(fz).label("gz")
    gy = LabelChunk.cy.op("/", return_type=Integer)(fy).label("gy")
    gx = LabelChunk.cx.op("/", return_type=Integer)(fx).label("gx")
    rows = await db.execute(
        select(gz, gy, gx, _COUNT, _VERSIONS, *_seen(retired))
        .where(_within(project_id, footprint(levels[level], key)))
        .group_by("gz", "gy", "gx")
    )
    return {
        (z, y, x): Fingerprint(
            count=int(count), versions=int(versions), retired=_present(retired, seen)
        )
        for z, y, x, count, versions, *seen in rows
        if count
    }


async def _leaves(
    db: AsyncSession,
    project_id: uuid.UUID,
    levels: Sequence[LevelSpec],
    key: ChunkKey,
) -> list[tuple[ChunkKey, str]]:
    """
    The full-resolution chunks with labels under a chunk of level 1, and their
    blobs.
    """
    rows = await db.execute(
        select(LabelChunk.cz, LabelChunk.cy, LabelChunk.cx, LabelChunk.class_sha)
        .where(
            _within(project_id, footprint(levels[1], key)),
            LabelChunk.class_sha.is_not(None),
        )
        .order_by(LabelChunk.cz, LabelChunk.cy, LabelChunk.cx)
    )
    return [((z, y, x), sha) for z, y, x, sha in rows if sha is not None]


async def retired_classes(db: AsyncSession, project_id: uuid.UUID) -> frozenset[int]:
    """
    The values of the project's retired classes.
    """
    rows = await db.scalars(
        select(LabelClass.value).where(
            LabelClass.project_id == project_id, LabelClass.deleted_at.is_not(None)
        )
    )
    return frozenset(rows)


async def _read(store, sha: str) -> bytes:
    try:
        result = await obstore.get_async(store, blob_key(sha))
    except FileNotFoundError:
        raise MissingBlob(sha) from None
    return bytes(await result.bytes_async())


# What heads a stored chunk: what it must show for it to be used.
_HEADER = struct.Struct(">4sB6sIq")


def _stored_key(level: int, key: ChunkKey) -> str:
    z, y, x = key
    return f"pyramid/{level}/{z}/{y}/{x}"


def _stored_header(plan: Plan, state: Fingerprint) -> bytes:
    return _HEADER.pack(
        b"m4py", RULE_VERSION, plan.digest(state.retired), state.count, state.versions
    )


async def _load(
    store, plan: Plan, level: int, key: ChunkKey, state: Fingerprint
) -> tuple[bytes | None, int | None]:
    """
    A chunk kept in storage, if it is there and shows the state asked for;
    and the sum of versions of the labels under whatever is there, if it was
    made for this plan (rule, image, levels, and retired classes), whatever
    state it shows, so a build for an older one can leave it be. A chunk made
    for another plan says nothing of which is newer.
    """
    try:
        result = await obstore.get_async(store, _stored_key(level, key))
        data = bytes(await result.bytes_async())
    except FileNotFoundError:
        return None, None
    except Exception:
        _warn("Reading chunks of the label pyramid from storage failed")
        log.debug("Reading a stored chunk failed", exc_info=True)
        return None, None
    header = _stored_header(plan, state)
    if data.startswith(header):
        return data[len(header) :], state.versions
    if len(data) >= _HEADER.size:
        magic, rule, digest, _, versions = _HEADER.unpack_from(data)
        if (magic, rule, digest) == (b"m4py", RULE_VERSION, plan.digest(state.retired)):
            return None, versions
    return None, None


async def _save(
    store, plan: Plan, level: int, key: ChunkKey, state: Fingerprint, data: bytes
) -> None:
    try:
        await obstore.put_async(
            store,
            _stored_key(level, key),
            _stored_header(plan, state) + data,
            use_multipart=False,
        )
    except Exception:
        _warn("Storing chunks of the label pyramid failed")
        log.debug("Storing a chunk failed", exc_info=True)


def _combine(
    parts: Sequence[tuple[ChunkKey, bytes]],
    step: ChunkKey,
    retired: frozenset[int] = frozenset(),
) -> bytes | None:
    """
    Make the chunk covering `parts`, which are chunks (as stored) at the given
    positions among the `step` chunks along each axis that it covers. The
    `retired` values count as unlabeled.
    """
    made = np.zeros(LABEL_CHUNK_ZYX, dtype=np.uint8)
    size = [n // s for n, s in zip(LABEL_CHUNK_ZYX, step, strict=True)]
    keep = np.arange(256, dtype=np.uint8)
    if retired:
        keep[list(retired)] = UNLABELED
    for position, data in parts:
        start = [p * n for p, n in zip(position, size, strict=True)]
        place = tuple(slice(a, a + n) for a, n in zip(start, size, strict=True))
        chunk = decode_chunk(data)
        made[place] = downsample_labels(keep[chunk] if retired else chunk, step)
    return encode_chunk(made) if made.any() else None


class _Cache:
    """
    Byte strings under a memory limit, least recently used first to go. Some
    can be pinned, which exempts them from the limit (they go last, and only
    when the pinned ones themselves exceed `pin_limit`, oldest first) until
    they are unpinned or go unused for `pin_seconds`.
    """

    def __init__(
        self,
        limit: int,
        pin_limit: int | None = None,
        pin_seconds: float = PIN_SECONDS,
        clock=time.monotonic,
    ):
        self.limit = limit
        self.pin_limit = max(limit, PIN_BYTES) if pin_limit is None else pin_limit
        self.pin_seconds = pin_seconds
        self.size = 0
        self.pinned_size = 0
        self._clock = clock
        self._items = OrderedDict[Hashable, bytes]()
        # Pinned entries, in the order their pins end.
        self._pinned = OrderedDict[Hashable, tuple[bytes, float]]()

    def get(self, key: Hashable) -> bytes | None:
        if (data := self._items.get(key)) is not None:
            self._items.move_to_end(key)
            return data
        if (held := self._pinned.get(key)) is not None:
            # Still wanted: the pin starts over.
            self._pinned[key] = (held[0], self._clock() + self.pin_seconds)
            self._pinned.move_to_end(key)
            return held[0]
        return None

    def put(self, key: Hashable, data: bytes, pin: bool = False) -> None:
        cost = len(data) + ENTRY_OVERHEAD
        if cost > (self.pin_limit if pin else self.limit):
            return
        self._drop(key)
        if pin:
            self._pinned[key] = (data, self._clock() + self.pin_seconds)
            self.pinned_size += cost
        else:
            self._items[key] = data
            self.size += cost
        self._trim()

    def unpin(self, key: Hashable) -> None:
        """
        Let go of a pin: the entry stays, as the most recently used.
        """
        if (held := self._pinned.pop(key, None)) is not None:
            cost = len(held[0]) + ENTRY_OVERHEAD
            self.pinned_size -= cost
            self.size += cost
            self._items[key] = held[0]
            self._trim()

    def _drop(self, key: Hashable) -> None:
        if (old := self._items.pop(key, None)) is not None:
            self.size -= len(old) + ENTRY_OVERHEAD
        if (held := self._pinned.pop(key, None)) is not None:
            self.pinned_size -= len(held[0]) + ENTRY_OVERHEAD

    def _release(self, key: Hashable, first: bool) -> None:
        data, _ = self._pinned.pop(key)
        cost = len(data) + ENTRY_OVERHEAD
        self.pinned_size -= cost
        self.size += cost
        self._items[key] = data
        if first:
            self._items.move_to_end(key, last=False)

    def _trim(self) -> None:
        # Pins that nobody came back for end; the oldest go if there are too many.
        now = self._clock()
        while self._pinned:
            key, (_, until) = next(iter(self._pinned.items()))
            if until > now and self.pinned_size <= self.pin_limit:
                break
            self._release(key, first=True)
        while self.size > self.limit:
            _, gone = self._items.popitem(last=False)
            self.size -= len(gone) + ENTRY_OVERHEAD

    @property
    def total(self) -> int:
        return self.size + self.pinned_size


class _Budget:
    """
    How long a request may keep working, and how many stored chunks it may
    read, checked as it goes from chunk to chunk. The first chunk is always
    done, so every request gets somewhere.
    """

    def __init__(self, seconds: float, blobs: int):
        self.deadline = time.monotonic() + seconds
        self.blobs = blobs
        self.started = False

    def spend(self, blobs: int = 0) -> None:
        self.blobs -= blobs
        if self.started and (self.blobs < 0 or time.monotonic() > self.deadline):
            raise Busy
        self.started = True

    def patience(self) -> float:
        """
        How much longer a request may wait for others, in seconds: until a little
        after its time is up. The same moment ends every wait, so a request that
        waits for several chunks, one after another, waits no longer in all than
        for one.
        """
        return max(0.0, self.deadline + WAIT_SECONDS - time.monotonic())


class _Gate:
    """
    Lets a few pieces of work run at once, and a few more wait for a turn; one
    that would wait behind more, or for longer than its `patience` (seconds),
    is turned away (`Busy`) instead of held.
    """

    def __init__(self, slots: int, queue: int):
        self._slots = asyncio.Semaphore(slots)
        self._queue = queue
        self._waiting = 0

    @contextlib.asynccontextmanager
    async def __call__(self, patience: float | None = None):
        if self._slots.locked() and self._waiting >= self._queue:
            raise Busy
        self._waiting += 1
        try:
            if self._slots.locked():
                await asyncio.wait_for(self._slots.acquire(), patience)
            else:
                await self._slots.acquire()
        except TimeoutError:
            raise Busy from None
        finally:
            self._waiting -= 1
        try:
            yield
        finally:
            self._slots.release()


class LabelPyramid:
    """
    Computes, and keeps, chunks of a project's coarse label levels. Use one
    per process, from one event loop.
    """

    def __init__(
        self,
        cache_bytes: int = CACHE_BYTES,
        seconds: float = SECONDS,
        blobs: int = BLOBS,
        slots: int = BUILD_SLOTS,
        queue: int = BUILD_QUEUE,
    ):
        self.seconds = seconds
        self.blobs = blobs
        self._cache = _Cache(cache_bytes)
        self._gate = _Gate(slots, queue)
        # The chunks being built now, by cache key, and what each will be.
        self._building: dict[Hashable, asyncio.Future[bytes]] = {}

    async def chunk(
        self,
        db: AsyncSession,
        store,
        project_id: uuid.UUID,
        plan: Plan,
        level: int,
        key: ChunkKey,
        state: Fingerprint,
    ) -> bytes | None:
        """
        A chunk of `level` (1 or more), as zarr chunk bytes; None if nothing
        under it shows a label. `state` says which state to compute, from
        `fingerprint`. Raises `Busy` if that takes more than the budget. The
        session's connection is given back, as storage and computing are slow.
        """
        made = await self._build(
            db,
            store,
            project_id,
            plan,
            level,
            key,
            state,
            _Budget(self.seconds, self.blobs),
            pin=False,
        )
        return made or None

    async def _build(
        self,
        db: AsyncSession,
        store,
        project_id: uuid.UUID,
        plan: Plan,
        level: int,
        key: ChunkKey,
        state: Fingerprint,
        budget: _Budget,
        pin: bool,
    ) -> bytes:
        cached = _cache_key(project_id, plan, level, key, state)
        if (data := self._cache.get(cached)) is not None:
            return data
        if (building := self._building.get(cached)) is not None:
            # Someone is already making it: wait for that, not holding a
            # connection, and share whatever comes of it.
            await db.rollback()
            return await self._wait(building, budget)
        made: asyncio.Future[bytes] = asyncio.get_running_loop().create_future()
        self._building[cached] = made
        try:
            data = await self._make(
                db, store, project_id, plan, level, key, state, cached, budget, pin
            )
        except BaseException as exc:
            # Anyone waiting can only ask again, whatever stopped this.
            made.set_exception(exc if isinstance(exc, Exception) else Busy())
            made.exception()
            raise
        else:
            made.set_result(data)
            return data
        finally:
            del self._building[cached]

    async def _wait(self, building: asyncio.Future[bytes], budget: _Budget) -> bytes:
        try:
            return await asyncio.wait_for(asyncio.shield(building), budget.patience())
        except TimeoutError:
            raise Busy from None

    async def _make(
        self,
        db: AsyncSession,
        store,
        project_id: uuid.UUID,
        plan: Plan,
        level: int,
        key: ChunkKey,
        state: Fingerprint,
        cached: Hashable,
        budget: _Budget,
        pin: bool,
    ) -> bytes:
        stored = state.count >= STORED_COUNT
        stored_versions = None
        if stored:
            # Storage can be slow, and a transaction is open from taking the
            # state (or the chunks under this one).
            await db.rollback()
            data, stored_versions = await _load(store, plan, level, key, state)
            if data is not None:
                self._cache.put(cached, data, pin=pin)
                return data
        data, kept = await self._assemble(
            db, store, project_id, plan, level, key, budget
        )
        # Even one that shows nothing: finding that out was the work.
        self._cache.put(cached, data, pin=pin)
        try:
            # Not over a chunk this found kept for a newer state, which a build
            # that took its state earlier would only replace with an older one.
            # One stored after this looked, or made for other retired classes,
            # can still be replaced by an older one (a conditional write would
            # stop the first, but not every store has one); the next build for
            # a newer state replaces that, and no pixels are wrong, as a stored
            # chunk is only used for the state it says.
            if stored and (
                stored_versions is None or stored_versions <= state.versions
            ):
                await _save(store, plan, level, key, state, data)
        finally:
            # However storing it ends, what it was made of is let go of.
            for child_key in kept:
                self._cache.unpin(child_key)
        return data

    async def _assemble(
        self,
        db: AsyncSession,
        store,
        project_id: uuid.UUID,
        plan: Plan,
        level: int,
        key: ChunkKey,
        budget: _Budget,
    ) -> tuple[bytes, list[Hashable]]:
        """
        A chunk made of the ones under it, and the cache keys of the chunks of
        the level below that were made into it.
        """
        levels = plan.levels
        step = _step(levels, level)
        origin = (key[0] * step[0], key[1] * step[1], key[2] * step[2])
        kept: list[Hashable] = []
        if level == 1:
            leaves = await _leaves(db, project_id, levels, key)
            budget.spend(len(leaves))
            await db.rollback()
            async with self._gate(budget.patience()):
                blobs = await asyncio.gather(*(_read(store, sha) for _, sha in leaves))
                parts = [
                    (_position(at, origin), blob)
                    for (at, _), blob in zip(leaves, blobs, strict=True)
                ]
                data = await run_in_threadpool(_combine, parts, step, plan.retired)
            return data or _NOTHING, kept
        parts = []
        below = await _children(db, project_id, levels, level, key, plan.retired)
        for child, child_state in sorted(below.items()):
            # What is made of a chunk under this one is kept (pinned) until
            # this one is made, so a request that gives up before then leaves
            # its work for the next. That includes chunks that show nothing.
            made = await self._build(
                db,
                store,
                project_id,
                plan,
                level - 1,
                child,
                child_state,
                budget,
                pin=True,
            )
            kept.append(_cache_key(project_id, plan, level - 1, child, child_state))
            if made:
                parts.append((_position(child, origin), made))
        budget.spend()
        await db.rollback()
        if not parts:
            return _NOTHING, kept
        async with self._gate(budget.patience()):
            data = await run_in_threadpool(_combine, parts, step)
        return data or _NOTHING, kept


def _cache_key(
    project_id: uuid.UUID, plan: Plan, level: int, key: ChunkKey, state: Fingerprint
) -> bytes:
    # One small string of bytes, which costs the cache far less than a tuple of
    # objects would.
    z, y, x = key
    return (
        project_id.bytes
        + plan.digest(state.retired)
        + _KEY.pack(level, z, y, x, state.count, state.versions)
    )


def _position(key: ChunkKey, origin: ChunkKey) -> ChunkKey:
    """
    Where a chunk is among the ones under a chunk starting at `origin`.
    """
    z, y, x = (k - o for k, o in zip(key, origin, strict=True))
    return (z, y, x)
