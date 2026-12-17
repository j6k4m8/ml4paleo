/**
 * Which pyramid level and which chunks a plane view needs.
 *
 * Coordinates are in full-resolution (level 0) voxels, ordered (z, y, x) as
 * in storage. A view shows the plane through `position` normal to one axis,
 * centered on `position`; its horizontal axis is `u` and its vertical axis
 * `v`. `zoom` is screen pixels per level-0 voxel along the finest axis, and
 * `aspect` stretches coarser axes so voxels show their physical shape.
 */

export const CHUNK = 64;
export const MAX_IMAGE_TILES = 400;

export type Axis = 0 | 1 | 2;
export type Vec3 = [number, number, number];

export interface Plane {
	name: "xy" | "xz" | "yz";
	normal: Axis;
	u: Axis;
	v: Axis;
}

// Laid out 2 × 2 as XY | YZ over XZ, so rows share y and columns share x.
export const PLANES: Record<Plane["name"], Plane> = {
	xy: { name: "xy", normal: 0, u: 2, v: 1 },
	xz: { name: "xz", normal: 1, u: 2, v: 0 },
	yz: { name: "yz", normal: 2, u: 0, v: 1 },
};

export interface Level {
	index: number;
	/** Separate immutable store for levels added by a background downsample. */
	url?: string;
	/** The level's array, within the image. */
	path: string;
	/** Shape of the level, (z, y, x). */
	shape: Vec3;
	/** Level-0 voxels per voxel of this level, (z, y, x). */
	scale: Vec3;
}

export interface View {
	plane: Plane;
	position: Vec3;
	zoom: number;
	aspect: Vec3;
	width: number;
	height: number;
	/** Device pixels per CSS pixel; levels are chosen per CSS pixel. */
	pixelRatio?: number;
}

export interface TileKey {
	level: number;
	cz: number;
	cy: number;
	cx: number;
}

/** A rectangle of a plane: (u0, v0, u1, v1) in level-0 voxels, half-open. */
export type Rect = [number, number, number, number];

export function tileId(key: TileKey): string {
	return `${key.level}/${key.cz}/${key.cy}/${key.cx}`;
}

/**
 * Where a (z0, y0, x0, z1, y1, x1) box crosses the plane at level-0 index
 * `slice`, or null if it doesn't.
 */
export function boxOnPlane(box: readonly number[], plane: Plane, slice: number): Rect | null {
	const { normal, u, v } = plane;
	if (slice < box[normal]! || slice >= box[normal + 3]!) return null;
	return [box[u]!, box[v]!, box[u + 3]!, box[v + 3]!];
}

/** Whether a level-0 chunk's part of a plane overlaps `rect`. */
export function tileCrosses(key: TileKey, plane: Plane, rect: Rect): boolean {
	const corner = [key.cz, key.cy, key.cx].map((c) => c * CHUNK);
	const [u0, v0, u1, v1] = rect;
	const u = corner[plane.u]!;
	const v = corner[plane.v]!;
	return u < u1 && u + CHUNK > u0 && v < v1 && v + CHUNK > v0;
}

/** Physical voxel size per axis relative to the finest axis. */
export function aspectOf(voxelSize: Vec3 | null | undefined): Vec3 {
	if (!voxelSize || voxelSize.some((s) => !(s > 0))) return [1, 1, 1];
	const finest = Math.min(...voxelSize);
	return voxelSize.map((s) => s / finest) as Vec3;
}

/** Screen pixels per level-0 voxel along each axis. */
export function pixelsPerVoxel(view: View): Vec3 {
	return view.aspect.map((a) => a * view.zoom) as Vec3;
}

/** Device pixels a level's voxels cover on screen, along the plane's finer axis. */
function voxelPixels(level: Level, view: View): number {
	const { u, v } = view.plane;
	const px = pixelsPerVoxel(view);
	return Math.min(level.scale[u] * px[u], level.scale[v] * px[v]);
}

/**
 * Zooming in, a view keeps the level it shows until that level's voxels
 * cover this much more than the limit, so zooming back and forth near the
 * switch doesn't flip between two levels (reloading each time).
 */
export const LEVEL_HYSTERESIS = 1.25;

/**
 * The coarsest level whose voxels still cover at most about one and a half
 * CSS pixels in the view's plane. A view showing level `current` keeps it a
 * little past that point as it zooms in (see LEVEL_HYSTERESIS).
 */
export function chooseLevel(levels: Level[], view: View, current?: number): Level {
	let best = levels[0];
	if (!best) throw new Error("An image has at least one level");
	const limit = 1.5 * (view.pixelRatio ?? 1);
	for (const level of levels) {
		const size = voxelPixels(level, view);
		if (size <= limit && size > voxelPixels(best, view)) best = level;
	}
	const kept = current === undefined ? undefined : levels[current];
	if (
		kept &&
		kept.index > best.index &&
		voxelPixels(kept, view) > voxelPixels(best, view) &&
		voxelPixels(kept, view) <= limit * LEVEL_HYSTERESIS
	) {
		return kept;
	}
	return best;
}

/**
 * Kept to a coarser level by the chunk limit, a view goes finer again only
 * once that takes this many times fewer chunks than the limit, so panning
 * near it doesn't flip levels.
 */
export const TILE_HYSTERESIS = 1.25;

/**
 * A single-scale image or a short pyramid may still exceed the tile budget
 * at its coarsest level. Limit zoom-out so every pan fits, allowing for a
 * partial chunk on either edge. Complete pyramids need no limit.
 */
export function minimumImageZoom(coarsest: Level, plane: Plane, aspect: Vec3, width: number, height: number): number {
	const { u, v } = plane;
	const across = Math.ceil(coarsest.shape[u] / CHUNK);
	const down = Math.ceil(coarsest.shape[v] / CHUNK);
	if (across * down <= MAX_IMAGE_TILES) return 0;
	const side = Math.floor(Math.sqrt(MAX_IMAGE_TILES));
	// A narrow volume can spend the remaining budget along its long axis.
	const bound = (axis: Axis, pixels: number, count: number, other: number) => {
		const limit = Math.floor(MAX_IMAGE_TILES / Math.min(side, other));
		if (count <= limit) return 0;
		return pixels / ((limit - 1) * CHUNK * coarsest.scale[axis] * aspect[axis]);
	};
	return Math.max(bound(u, width, across, down), bound(v, height, down, across));
}

/**
 * The level a view shows: the one `chooseLevel` picks, or a coarser one if
 * drawing it (with the coarser levels under it) would take more than
 * `maxTiles` chunks, or, finer than `current`, more than `maxTiles` over
 * TILE_HYSTERESIS.
 */
export function viewLevel(levels: Level[], view: View, current: number | undefined, maxTiles: number): Level {
	let level = chooseLevel(levels, view, current);
	while (level.index < levels.length - 1) {
		const limit = current !== undefined && level.index < current ? maxTiles / TILE_HYSTERESIS : maxTiles;
		if (countDrawn(levels, level, view) <= limit) break;
		level = levels[level.index + 1]!;
	}
	return level;
}

/** How many chunks a view shows at `level`: its own and every coarser level's under them. */
export function countDrawn(levels: Level[], level: Level, view: View): number {
	let count = 0;
	for (let i = level.index; i < levels.length; i++) count += countTiles(levels[i]!, view);
	return count;
}

/** The plane's index along its normal axis, in `level`'s voxels. */
export function sliceIndex(level: Level, view: View): number {
	const n = view.plane.normal;
	return Math.floor(Math.floor(view.position[n]) / level.scale[n]);
}

/**
 * The chunks of `level` a view shows, with `padding` more on every side, as
 * the chunk index along the normal and inclusive ranges along u and v (empty
 * when first > last); null if the plane misses the level.
 */
function tileRange(level: Level, view: View, padding: number) {
	const { normal, u, v } = view.plane;
	const slice = sliceIndex(level, view);
	if (slice < 0 || slice >= level.shape[normal]) return null;
	const px = pixelsPerVoxel(view);
	const span = (axis: Axis, half: number): [number, number] => {
		const center = view.position[axis] / level.scale[axis];
		const extent = half / (px[axis] * level.scale[axis]);
		const last = Math.ceil(level.shape[axis] / CHUNK) - 1;
		return [
			Math.max(0, Math.floor((center - extent) / CHUNK) - padding),
			Math.min(last, Math.floor((center + extent) / CHUNK) + padding),
		];
	};
	const [u0, u1] = span(u, view.width / 2);
	const [v0, v1] = span(v, view.height / 2);
	return { normal: Math.floor(slice / CHUNK), u0, u1, v0, v1 };
}

/** How many chunks of `level` the view shows (with `padding` more on every side). */
export function countTiles(level: Level, view: View, padding = 0): number {
	const range = tileRange(level, view, padding);
	if (!range) return 0;
	return Math.max(0, range.u1 - range.u0 + 1) * Math.max(0, range.v1 - range.v0 + 1);
}

/**
 * The chunks of `level` that the view shows, nearest its center on screen
 * first, then `padding` chunks around them (to load before they scroll into
 * view), also nearest first.
 */
export function visibleTiles(level: Level, view: View, padding = 1): TileKey[] {
	const inner = tileRange(level, view, 0);
	const outer = tileRange(level, view, padding);
	if (!inner || !outer) return [];
	const { normal, u, v } = view.plane;
	const px = pixelsPerVoxel(view);
	// Screen pixels from the view's center to a chunk's center along an axis.
	const offset = (axis: Axis, c: number) => ((c + 0.5) * CHUNK * level.scale[axis] - view.position[axis]) * px[axis];
	const tiles: (TileKey & { margin: boolean; distance: number })[] = [];
	for (let cv = outer.v0; cv <= outer.v1; cv++) {
		for (let cu = outer.u0; cu <= outer.u1; cu++) {
			const c: Vec3 = [0, 0, 0];
			c[normal] = outer.normal;
			c[u] = cu;
			c[v] = cv;
			const margin = cu < inner.u0 || cu > inner.u1 || cv < inner.v0 || cv > inner.v1;
			const distance = Math.hypot(offset(u, cu), offset(v, cv));
			tiles.push({ level: level.index, cz: c[0], cy: c[1], cx: c[2], margin, distance });
		}
	}
	tiles.sort((a, b) => Number(a.margin) - Number(b.margin) || a.distance - b.distance);
	return tiles.map(({ level, cz, cy, cx }) => ({ level, cz, cy, cx }));
}

/** Which of `keys`, chunks of `level`, the view shows, nearest its center first. */
export function tilesShown(keys: Iterable<TileKey>, level: Level, view: View): TileKey[] {
	const range = tileRange(level, view, 0);
	if (!range) return [];
	const { normal, u, v } = view.plane;
	const px = pixelsPerVoxel(view);
	const offset = (axis: Axis, c: number) => ((c + 0.5) * CHUNK * level.scale[axis] - view.position[axis]) * px[axis];
	const shown: (TileKey & { distance: number })[] = [];
	for (const key of keys) {
		const c = [key.cz, key.cy, key.cx];
		const [n, cu, cv] = [c[normal]!, c[u]!, c[v]!];
		if (n !== range.normal || cu < range.u0 || cu > range.u1 || cv < range.v0 || cv > range.v1) continue;
		shown.push({ ...key, distance: Math.hypot(offset(u, cu), offset(v, cv)) });
	}
	shown.sort((a, b) => a.distance - b.distance);
	return shown.map(({ level, cz, cy, cx }) => ({ level, cz, cy, cx }));
}

/**
 * The chunks a view loads, most wanted first: every level coarser than
 * `level`, coarsest first, where the view shows it (backdrops that arrive
 * quickly and show while finer chunks load), then `level` itself, nearest
 * the center first, then `padding` chunks around it. The first `shown`
 * are the ones the view draws (`countDrawn`); the rest load ahead.
 */
export function tilesToLoad(levels: Level[], level: Level, view: View, padding = 1): { tiles: TileKey[]; shown: number } {
	const tiles: TileKey[] = [];
	for (let i = levels.length - 1; i > level.index; i--) tiles.push(...visibleTiles(levels[i]!, view, 0));
	const shown = tiles.length + countTiles(level, view);
	tiles.push(...visibleTiles(level, view, padding));
	return { tiles, shown };
}

/** Near a slice boundary, spend part of the pan margin on the center of
 * the next slab. These are decoded chunks only, never textures for this slice. */
export function imageTilesToLoad(levels: Level[], level: Level, view: View) {
	const { tiles, shown } = tilesToLoad(levels, level, view);
	const slice = sliceIndex(level, view);
	const local = slice % CHUNK;
	const direction = local < 4 ? -1 : local >= CHUNK - 4 ? 1 : 0;
	const axis = view.plane.normal;
	const next = Math.floor(slice / CHUNK) + direction;
	if (direction && next >= 0 && next * CHUNK < level.shape[axis]) {
		const field = (["cz", "cy", "cx"] as const)[axis];
		const count = Math.min(8, tiles.length - shown);
		const ahead = tiles.slice(0, shown).filter((key) => key.level === level.index)
			.slice(0, count).map((key) => ({ ...key, [field]: next }));
		tiles.length -= ahead.length;
		tiles.splice(shown, 0, ...ahead);
	}
	return { tiles, shown };
}

/**
 * The chunks of the finer level `finer` the view shows under `missing`, ids
 * of chunks of the coarser `level` it shows, nearest the center first.
 */
export function tilesUnder(finer: Level, level: Level, missing: ReadonlySet<string>, view: View): TileKey[] {
	return visibleTiles(finer, view, 0).filter((key) => missing.has(tileId(coveringTile(key, finer, level, view))));
}

/**
 * The chunk of the coarser level `to` that holds `key`'s part of the plane
 * the view shows.
 */
export function coveringTile(key: TileKey, from: Level, to: Level, view: View): TileKey {
	const { normal, u, v } = view.plane;
	const c = [key.cz, key.cy, key.cx];
	const out: Vec3 = [0, 0, 0];
	out[normal] = Math.floor(sliceIndex(to, view) / CHUNK);
	for (const axis of [u, v]) out[axis] = Math.floor((c[axis]! * from.scale[axis]) / to.scale[axis]);
	return { level: to.index, cz: out[0], cy: out[1], cx: out[2] };
}

/** The level-0 voxel under a point on the view, from the view's center. */
export function voxelAt(view: View, dx: number, dy: number): Vec3 {
	const px = pixelsPerVoxel(view);
	const { u, v } = view.plane;
	const point = [...view.position] as Vec3;
	point[u] += dx / px[u];
	point[v] += dy / px[v];
	return point;
}

/**
 * A voxel the view covers by less than this much is not counted, so rounding
 * in the zoom and position can't pull in a voxel the view shows none of.
 */
const EDGE = 1e-6;

/**
 * The part of its slice a view shows, as a (z0, y0, x0, z1, y1, x1) box of
 * level-0 voxels, half-open: every voxel the canvas covers, even in part, on
 * the plane through `position`, cut to an image of `shape`, and one voxel
 * thick along the plane's normal. Null if there is none: the view has no
 * size, or its slice is outside the image.
 */
export function visibleBox(view: View, shape: Vec3): [number, number, number, number, number, number] | null {
	const { normal, u, v } = view.plane;
	const px = pixelsPerVoxel(view);
	const slice = Math.floor(view.position[normal]);
	if (!(slice >= 0 && slice < shape[normal])) return null;
	if (!(view.width > 0 && view.height > 0 && px[u] > 0 && px[v] > 0)) return null;
	const lo: Vec3 = [0, 0, 0];
	const hi: Vec3 = [0, 0, 0];
	lo[normal] = slice;
	hi[normal] = slice + 1;
	for (const [axis, pixels] of [
		[u, view.width],
		[v, view.height],
	] as const) {
		// The canvas is centered on the position; its edges are this far off, in voxels.
		const half = pixels / 2 / px[axis];
		lo[axis] = Math.max(0, Math.floor(view.position[axis] - half + EDGE));
		hi[axis] = Math.min(shape[axis], Math.ceil(view.position[axis] + half - EDGE));
		if (!(lo[axis] < hi[axis])) return null;
	}
	return [...lo, ...hi];
}

/** Map a stored value into [0, 1] for display, given a window [low, high]. */
export function windowed(value: number, low: number, high: number): number {
	if (high <= low) return value >= high ? 1 : 0;
	return Math.min(1, Math.max(0, (value - low) / (high - low)));
}
