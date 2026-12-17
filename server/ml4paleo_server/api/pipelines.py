"""
A project's pipelines and image.

    POST /api/projects/{id}/ingest                       start ingesting an upload
    GET  /api/projects/{id}/pipelines                    recent pipelines
    GET  /api/projects/{id}/pipelines/{pipeline}         one pipeline's status
    GET  /api/projects/{id}/pipelines/{pipeline}/events  status updates (SSE)
    POST /api/projects/{id}/pipelines/{pipeline}/cancel  cancel it
    GET  /api/projects/{id}/image                        the current image

A pipeline's id is the id of its first job.
"""

import asyncio
import datetime
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from ml4paleo.ome import plan_levels
from ml4paleo.protocol import Tier

from .. import artifacts, audit, jobs, pipelines, quotas, streams
from ..auth.deps import CurrentAuth, DbSession, SettingsDep
from ..db import Artifact, Job, Project, ProjectMember, Upload, User, UserSession
from ..jobs.queue import FINISHED
from ..viewer import neuroglancer_link
from .gateway import zarr_path
from .projects import MemberProject

router = APIRouter(prefix="/api/projects/{project_id}", tags=["pipelines"])

# Status updates are sent at most this often, and a stream ends after
# STREAM_FOR (browsers reconnect by themselves).
EVENT_INTERVAL_SECONDS = 1.0
STREAM_FOR = datetime.timedelta(minutes=30)


class IngestIn(BaseModel):
    upload_id: uuid.UUID


class PipelineOut(BaseModel):
    id: uuid.UUID
    kind: str
    # "waiting", "running", "succeeded", "failed", or "cancelled".
    status: str
    progress: float
    jobs: int
    created_at: datetime.datetime
    # Why it failed, in a sentence.
    error: str | None = None
    # The model a training or prediction is for.
    model_id: uuid.UUID | None = None
    # Who started it, if anyone did (and their account is still there).
    created_by: uuid.UUID | None = None


async def pipeline_out(db, root: Job) -> PipelineOut:
    status = await jobs.pipeline_status(db, root.id)
    error = await pipelines.failure(db, root.id) if status.status == "failed" else None
    return PipelineOut(
        id=root.id,
        kind=pipelines.NAMES.get(root.kind, root.kind),
        status=status.status,
        progress=round(status.progress, 4),
        jobs=status.jobs,
        created_at=root.created_at,
        error=error,
        model_id=root.payload.get("model_id"),
        created_by=root.created_by,
    )


async def _root(db, project, pipeline_id: uuid.UUID) -> Job:
    root = await db.scalar(
        select(Job).where(
            Job.id == pipeline_id,
            Job.root_id == pipeline_id,
            Job.project_id == project.id,
        )
    )
    if root is None:
        raise HTTPException(status_code=404, detail="No such pipeline.")
    return root


@router.post("/ingest", status_code=202)
async def start_ingest(
    body: IngestIn,
    project: MemberProject,
    request: Request,
    auth: CurrentAuth,
    db: DbSession,
) -> PipelineOut:
    """
    Turn a finished upload into the project's image.
    """
    upload = await db.scalar(
        select(Upload).where(
            Upload.id == body.upload_id, Upload.project_id == project.id
        )
    )
    if upload is None or upload.state != "complete":
        raise HTTPException(status_code=404, detail="No finished upload with that id.")
    try:
        root, artifact = await pipelines.ingest.start(db, upload, auth.user.id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    audit.record(
        db,
        actor_id=auth.user.id,
        action="ingest.start",
        target_type="project",
        target_id=project.id,
        request=request,
        details={"upload_id": str(upload.id), "pipeline_id": str(root.id)},
    )
    await db.commit()
    await db.refresh(root)
    return await pipeline_out(db, root)


@router.get("/pipelines")
async def list_pipelines(
    project: MemberProject, db: DbSession, include_live_previews: bool = True
) -> list[PipelineOut]:
    query = select(Job).where(Job.project_id == project.id, Job.id == Job.root_id)
    if not include_live_previews:
        # Filter before the limit: frequent previews must not push deliberate
        # project actions out of Activity. Individual status reads still work.
        query = query.where(Job.kind != "predict.live")
    roots = (await db.scalars(query.order_by(Job.created_at.desc()).limit(50))).all()
    return [await pipeline_out(db, root) for root in roots]


@router.get("/pipelines/{pipeline_id}")
async def get_pipeline(
    pipeline_id: uuid.UUID, project: MemberProject, db: DbSession
) -> PipelineOut:
    return await pipeline_out(db, await _root(db, project, pipeline_id))


@router.get("/pipelines/{pipeline_id}/events", response_model=None)
async def pipeline_events(
    pipeline_id: uuid.UUID,
    project: MemberProject,
    auth: CurrentAuth,
    db: DbSession,
    request: Request,
) -> StreamingResponse | Response:
    """
    Server-sent events: a `status` event (a pipeline, as JSON) whenever the
    pipeline changes, ending once it has finished. For a pipeline that has
    already finished the answer is 204, which tells a browser's EventSource
    not to reconnect (fetch the pipeline instead).
    """
    root = await _root(db, project, pipeline_id)
    if (await pipeline_out(db, root)).status in FINISHED:
        return Response(status_code=204)
    # Read what the stream needs before ending the transaction, which
    # expires loaded objects (the job is detached, so it keeps its values).
    user_id, session_hash, project_id = (
        auth.user.id,
        auth.session.token_hash,
        project.id,
    )
    db.expunge(root)
    # Give the request's connection back; each update uses a short session.
    await db.rollback()
    sessionmaker = request.app.state.sessionmaker

    async def still_allowed(session) -> bool:
        """
        The person is still signed in and still a member.
        """
        allowed = await session.scalar(
            select(ProjectMember.user_id)
            .join(Project, Project.id == ProjectMember.project_id)
            .where(
                ProjectMember.project_id == project_id,
                ProjectMember.user_id == user_id,
                Project.deleted_at.is_(None),
            )
        )
        signed_in = await session.scalar(
            select(UserSession.token_hash).where(
                UserSession.token_hash == session_hash,
                UserSession.expires_at > datetime.datetime.now(datetime.UTC),
            )
        )
        return allowed is not None and signed_in is not None

    async def events():
        deadline = datetime.datetime.now(datetime.UTC) + STREAM_FOR
        last = None
        while datetime.datetime.now(datetime.UTC) < deadline:
            async with sessionmaker() as session:
                if not await still_allowed(session):
                    return
                current = await pipeline_out(session, root)
            payload = current.model_dump_json()
            if payload != last:
                last = payload
                yield f"event: status\ndata: {payload}\n\n"
            if current.status in FINISHED or await request.is_disconnected():
                return
            await asyncio.sleep(EVENT_INTERVAL_SECONDS)

    return streams.response(streams.reserve(user_id), events())


@router.post("/pipelines/{pipeline_id}/cancel", status_code=204)
async def cancel_pipeline(
    pipeline_id: uuid.UUID,
    project: MemberProject,
    request: Request,
    auth: CurrentAuth,
    db: DbSession,
) -> None:
    root = await _root(db, project, pipeline_id)
    await jobs.cancel_pipeline(db, root.id)
    audit.record(
        db,
        actor_id=auth.user.id,
        action="pipeline.cancel",
        target_type="project",
        target_id=project.id,
        request=request,
        details={"pipeline_id": str(root.id)},
    )
    await db.commit()


class ImageOut(BaseModel):
    artifact_id: uuid.UUID
    committed_at: datetime.datetime
    # The manifest: shape_czyx, dtype, levels, voxel_size_zyx, unit, window,
    # histogram, and source.
    manifest: dict[str, Any]
    # The OME-Zarr image, through the data gateway.
    zarr_url: str
    # The image in the bundled Neuroglancer.
    neuroglancer_url: str


class PyramidIn(BaseModel):
    image_artifact_id: uuid.UUID
    levels: int = Field(ge=1, le=32)


class PyramidOut(BaseModel):
    # Only read the new store after this job succeeds. None means already ready.
    pipeline_id: uuid.UUID | None
    zarr_url: str
    # Level-zero voxels per voxel of the first array in the new store.
    scale: tuple[int, int, int]


@router.post("/image/pyramid")
async def ensure_pyramid(
    body: PyramidIn,
    project: MemberProject,
    request: Request,
    auth: CurrentAuth,
    db: DbSession,
    settings: SettingsDep,
    response: Response,
) -> PyramidOut | None:
    """Share one background downsample across viewers of a short image pyramid."""
    await db.execute(
        select(
            func.pg_advisory_xact_lock(
                func.hashtextextended(f"m4p_pyramid:{project.id}", 0)
            )
        )
    )
    image = await artifacts.head(db, project.id, "image")
    if image is None or image.id != body.image_artifact_id or not image.manifest:
        raise HTTPException(409, "The project image has changed.")
    manifest = image.manifest
    if manifest.get("levels", body.levels) != body.levels:
        raise HTTPException(409, "The image level count differs from the manifest.")
    try:
        plan = plan_levels(manifest["shape_czyx"][1:], manifest.get("voxel_size_zyx"))
    except (KeyError, TypeError, ValueError):
        raise HTTPException(422, "Cannot plan this image pyramid.") from None
    if body.levels >= len(plan):
        return None
    key = f"image-pyramid/{image.id}/{body.levels}/1"
    keep_until = artifacts.now() + datetime.timedelta(days=30)
    output = await db.scalar(
        select(Artifact)
        .where(
            Artifact.project_id == project.id,
            Artifact.cache_key == key,
            Artifact.state.in_(("staging", "committed")),
        )
        .order_by(Artifact.created_at.desc())
        .limit(1)
        .with_for_update()
    )
    if output is not None and output.state == "staging":
        job = (
            await db.get(Job, output.produced_by_job)
            if output.produced_by_job
            else None
        )
        if job is None or job.status in FINISHED:
            output = None
    if output is None:
        owner = await db.get(User, project.owner_id)
        assert owner is not None
        await quotas.check_storage(db, settings, owner)
        payload = {"image_artifact_id": str(image.id), "levels": body.levels}
        output = await artifacts.create_staging(
            db,
            project_id=project.id,
            kind="image-pyramid",
            inputs=payload,
            cache_key=key,
            expires_at=keep_until,
        )
        job = await jobs.enqueue(
            db,
            "pyramid.overview",
            payload,
            project_id=project.id,
            created_by=auth.user.id,
            tier=Tier.BACKGROUND,
            grants=[artifacts.grant_for(image, "r"), artifacts.grant_for(output)],
        )
        output.produced_by_job = job.id
        audit.record(
            db,
            actor_id=auth.user.id,
            action="pyramid.start",
            target_type="project",
            target_id=project.id,
            request=request,
            details={**payload, "pipeline_id": str(job.id)},
        )
    else:
        output.expires_at = keep_until
    ready = output.state == "committed"
    result = PyramidOut(
        pipeline_id=None if ready else output.produced_by_job,
        zarr_url=zarr_path(project.id, output.id),
        scale=plan[body.levels].factor_zyx,
    )
    response.status_code = 200 if ready else 202
    await db.commit()
    return result


@router.get("/image")
async def current_image(
    project: MemberProject, db: DbSession, settings: SettingsDep
) -> ImageOut:
    image = await artifacts.head(db, project.id, "image")
    if image is None:
        raise HTTPException(status_code=404, detail="This project has no image yet.")
    zarr_url = zarr_path(project.id, image.id)
    manifest = image.manifest or {}
    return ImageOut(
        artifact_id=image.id,
        committed_at=image.state_changed_at,
        manifest=manifest,
        zarr_url=zarr_url,
        neuroglancer_url=neuroglancer_link(settings.public_url, zarr_url, manifest),
    )
