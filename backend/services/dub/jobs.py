"""The dub job runner: a persistent, serial, resumable queue of staged jobs.

A job is an ordered list of stage names (``steps``). The single worker runs one
job at a time, so only one dub stage ever holds a heavy model, and a second
project's jobs wait behind the first. Each finished stage is appended to
``done_steps``; each stage also skips work whose artifacts are still valid, so
a job that was interrupted by a crash or quit resumes from its finished units.

Stages register themselves with :func:`stage`. Progress is published on the
dub event stream and written to the job row (throttled), so a client that
missed events can poll ``GET /dub/jobs/{id}``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, AsyncExitStack, ExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from types import ModuleType

from sqlalchemy.orm import Session

from ...config import is_dubduo_worker
from ...database import DubJob, DubProject, get_db
from ...utils import cuda_memory
from ..generation import DUBDUO_GPU_OOM, is_dubduo_gpu_out_of_memory
from ..task_queue import create_background_task
from . import events

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = ("queued", "running")
RESUMABLE_STATUSES = ("interrupted", "failed", "cancelled")
PROGRESS_WRITE_INTERVAL = 1.0
MODEL_STAGES = frozenset({"clone", "translate", "shorten", "generate", "autofit"})
OMNIVOICE_MINIMUM_FREE_MIB = 4096


class JobCancelled(Exception):  # noqa: N818 - a signal, not an error
    """Raised at a unit boundary after the user cancelled the job."""


class StageError(Exception):
    """A stage failed in a way the user can act on.

    ``code`` is stable for clients; ``action`` names the fix the UI offers,
    e.g. ``{"kind": "install_model", "model": "uvr-mdx-net-voc-ft"}``.
    """

    def __init__(self, message: str, code: str = "stage_failed", action: dict | None = None):
        super().__init__(message)
        self.code = code
        self.action = action


@dataclass(frozen=True)
class Stage:
    name: str
    label: str
    fn: Callable[[JobContext], Awaitable[None]]


_STAGES: dict[str, Stage] = {}


def stage(name: str, label: str):
    """Register an async stage function under ``name``."""

    def decorator(fn: Callable[[JobContext], Awaitable[None]]):
        _STAGES[name] = Stage(name=name, label=label, fn=fn)
        return fn

    return decorator


def split_step(step: str) -> tuple[str, str | None]:
    """``"generate@es"`` -> ``("generate", "es")``: a step can carry its own language."""
    name, _, language = step.partition("@")
    return name, language or None


def stage_label(step: str | None) -> str | None:
    if step is None:
        return None
    name, language = split_step(step)
    registered = _STAGES.get(name)
    label = registered.label if registered else name
    return f"{label} ({language})" if language else label


def registered_stages() -> list[str]:
    return list(_STAGES)


class JobContext:
    """What a stage gets: the job, a DB session, progress and cancellation."""

    def __init__(self, job: DubJob, db: Session, step_index: int):
        self.job_id = job.id
        self.project_id = job.project_id
        self.kind = job.kind
        self.language = split_step(job.steps[step_index])[1] or job.language
        self.params = dict(job.params or {})
        self.steps = list(job.steps or [])
        self.step_index = step_index
        self.db = db
        self._last_write = 0.0

    @property
    def stage(self) -> str:
        return self.steps[self.step_index]

    def project(self) -> DubProject:
        project = self.db.get(DubProject, self.project_id)
        if project is None:
            raise StageError("The project was deleted.", code="project_deleted")
        return project

    def job(self) -> DubJob:
        job = self.db.get(DubJob, self.job_id)
        assert job is not None
        return job

    def check_cancel(self) -> None:
        if self.job_id in _cancel_requested:
            raise JobCancelled()

    async def progress(self, fraction: float, message: str | None = None, *, force: bool = False) -> None:
        """Report progress within the current stage (0..1) and yield to the loop."""
        fraction = min(max(fraction, 0.0), 1.0)
        overall = (self.step_index + fraction) / max(len(self.steps), 1)
        job = self.job()
        job.progress = round(overall, 4)
        if message is not None:
            job.message = message
        now = time.monotonic()
        if force or now - self._last_write >= PROGRESS_WRITE_INTERVAL or fraction >= 1.0:
            self._last_write = now
            self.db.commit()
        _publish(job)
        await asyncio.sleep(0)
        self.check_cancel()


_queue: asyncio.Queue[str] | None = None
_loop: asyncio.AbstractEventLoop | None = None
_worker: asyncio.Task | None = None
_cancel_requested: set[str] = set()
_running_job_id: str | None = None
# DubDuo #399: jobs whose models were unloaded for a relay LLM call and not yet admitted again.
_gpu_lent: set[str] = set()


def _now() -> datetime:
    return datetime.now(UTC)


def job_payload(job: DubJob) -> dict:
    return {
        "id": job.id,
        "project_id": job.project_id,
        "kind": job.kind,
        "language": job.language,
        "status": job.status,
        "stage": job.stage,
        "stage_label": stage_label(job.stage),
        "progress": job.progress or 0.0,
        "message": job.message,
        "error": job.error,
        "error_code": job.error_code,
        "steps": list(job.steps or []),
        "done_steps": list(job.done_steps or []),
        "params": dict(job.params or {}),
        "result": job.result,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


def _publish(job: DubJob) -> None:
    payload = job_payload(job)
    if is_dubduo_worker():
        for key in ("message", "error", "params", "result"):
            payload.pop(key)
    for key in ("created_at", "started_at", "finished_at"):
        value = payload[key]
        payload[key] = value.isoformat() if value else None
    events.publish("job", {"job_id": job.id, **payload})


def submit(
    db: Session,
    project_id: str,
    kind: str,
    steps: list[str],
    *,
    language: str | None = None,
    params: dict | None = None,
) -> DubJob:
    """Create a queued job and hand it to the worker."""
    job = add_job(db, project_id, kind, steps, language=language, params=params)
    db.commit()
    db.refresh(job)
    enqueue(job)
    return job


def add_job(
    db: Session,
    project_id: str,
    kind: str,
    steps: list[str],
    *,
    language: str | None = None,
    params: dict | None = None,
) -> DubJob:
    """Add a queued job to the session without committing, so it lands in the caller's transaction.

    Call :func:`enqueue` after the commit.
    """
    unknown = [s for s in steps if split_step(s)[0] not in _STAGES]
    if unknown:
        raise ValueError(f"Unknown dub stage(s): {', '.join(unknown)}")
    job = DubJob(
        project_id=project_id,
        kind=kind,
        language=language,
        status="queued",
        steps=list(steps),
        done_steps=[],
        params=params or {},
        progress=0.0,
    )
    db.add(job)
    db.flush()
    return job


def enqueue(job: DubJob) -> None:
    """Hand a committed job to the worker."""
    _enqueue(job.id)
    _publish(job)


def _enqueue(job_id: str) -> None:
    if _queue is None or _loop is None:
        raise RuntimeError("The dub job queue isn't running")
    try:
        on_worker_loop = asyncio.get_running_loop() is _loop
    except RuntimeError:
        on_worker_loop = False
    if on_worker_loop:
        _queue.put_nowait(job_id)
    else:
        # asyncio queues aren't thread-safe; a request handled in a worker thread hands over this way.
        _loop.call_soon_threadsafe(_queue.put_nowait, job_id)


def cancel(db: Session, job_id: str) -> DubJob | None:
    """Cancel a queued job now, or a running one at its next unit boundary."""
    job = db.get(DubJob, job_id)
    if job is None:
        return None
    if job.status == "queued":
        job.status = "cancelled"
        job.finished_at = _now()
        db.commit()
        _publish(job)
    elif job.status == "running":
        _cancel_requested.add(job_id)
        job.message = "Cancelling…"
        db.commit()
        _publish(job)
    return job


def resume(db: Session, job_id: str) -> DubJob | None:
    """Queue an interrupted, failed or cancelled job again from its finished steps."""
    job = db.get(DubJob, job_id)
    if job is None:
        return None
    if job.status not in RESUMABLE_STATUSES:
        return job
    job.status = "queued"
    job.error = None
    job.error_code = None
    job.finished_at = None
    job.message = "Resuming…"
    if job.result and "action" in job.result:
        job.result = {key: value for key, value in job.result.items() if key != "action"}
    db.commit()
    _enqueue(job.id)
    _publish(job)
    return job


def active_jobs(db: Session, project_id: str | None = None) -> list[DubJob]:
    query = db.query(DubJob).filter(DubJob.status.in_(ACTIVE_STATUSES))
    if project_id is not None:
        query = query.filter(DubJob.project_id == project_id)
    return query.order_by(DubJob.created_at).all()


def latest_jobs(db: Session, project_id: str, limit: int = 20) -> list[DubJob]:
    return (
        db.query(DubJob)
        .filter(DubJob.project_id == project_id)
        .order_by(DubJob.created_at.desc())
        .limit(limit)
        .all()
    )


def running_job_id() -> str | None:
    return _running_job_id


async def _finish_thread_call[T](fn: Callable[[], T]) -> T:
    """Let a GPU admission or cleanup thread finish before unwinding its lock."""
    task = asyncio.create_task(asyncio.to_thread(fn))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


def _release_gpu_memory(job_id: str, models_unloaded: int) -> None:
    """Empty the allocator cache once no model call runs, and log the job's load and release in MiB."""
    from ...backends import run_when_models_idle

    numbers = run_when_models_idle(cuda_memory.release)
    if numbers is None:
        logger.info("dubduo_gpu_release job_id=%s models_unloaded=%d cuda_initialized=0", job_id, models_unloaded)
        return
    logger.info(
        "dubduo_gpu_release job_id=%s models_unloaded=%d peak_reserved_mib=%d reserved_before_mib=%d "
        "reserved_after_mib=%d allocated_after_mib=%d device_used_before_mib=%d device_used_after_mib=%d",
        job_id,
        models_unloaded,
        numbers["peak_reserved_mib"],
        numbers["reserved_before_mib"],
        numbers["reserved_after_mib"],
        numbers["allocated_after_mib"],
        numbers["device_used_before_mib"],
        numbers["device_used_after_mib"],
    )


class GPUStageError(StageError):
    """The job's GPU could not be admitted, lent or released: the job stops with ``code``."""

    def __init__(self, code: str):
        super().__init__(code, code=code)


def _gpu_module() -> ModuleType:
    try:
        from tools.training_studio_mvp import gpu_execution_v01
    except ImportError:
        raise GPUStageError("GPU_UNAVAILABLE") from None
    return gpu_execution_v01


async def _admit(job_id: str, guard: Callable[[], AbstractContextManager], held: ExitStack | None = None) -> None:
    """Enter ``guard`` off the event loop (kept in ``held`` when given, else left at once).
    A GPU that is not admitted stops the job with the admission's code."""
    gpu = _gpu_module()

    def enter() -> None:
        gpu.initialize_window_gate()
        with ExitStack() as stack:
            stack.enter_context(guard())
            if held is not None:
                held.enter_context(stack.pop_all())

    try:
        await _finish_thread_call(enter)
    except gpu.GPUFailure as exc:
        if job_id in _cancel_requested:
            raise JobCancelled() from None
        raise GPUStageError(exc.code) from None


async def _release_models(job_id: str) -> int:
    """Unload every loaded model and empty the allocator cache; the number unloaded.

    The cache is emptied even after a failed sweep: the models that did unload left their
    blocks reserved. Any failure is GPU_UNAVAILABLE, raised once both steps were tried.
    """
    from ...backends import unload_all_loaded_models

    failed = False
    unloaded: list[str] = []
    try:
        unloaded = await _finish_thread_call(unload_all_loaded_models)
    except Exception:
        logger.error("model_unload_failed job_id=%s", job_id)
        failed = True
    try:
        await _finish_thread_call(partial(_release_gpu_memory, job_id, len(unloaded)))
    except Exception:
        logger.exception("gpu_memory_release_failed job_id=%s", job_id)
        failed = True
    if failed:
        raise GPUStageError("GPU_UNAVAILABLE")
    return len(unloaded)


async def lend_gpu(job_id: str) -> None:
    """DubDuo #399: free the GPU before a relay LLM call.

    DubDuo's relay answers translate and shorten requests with an LLM on the same GPU, so
    OmniVoice must not be resident while it runs (live run 424d750b: the LLM loaded beside
    OmniVoice and the next take failed with GPU_CUDA_OOM). Every loaded model is unloaded and
    the allocator cache released, as at the job's end. The job's next model use admits the
    GPU again first (``reclaim_gpu``); the job keeps its window gate hold throughout. A sweep
    that fails is GPU_UNAVAILABLE and the relay is not asked.
    """
    unloaded = await _release_models(job_id)
    _gpu_lent.add(job_id)
    logger.info("dubduo_gpu_lend job_id=%s models_unloaded=%d", job_id, unloaded)


async def reclaim_gpu(job_id: str) -> None:
    """Before a model loads again after ``lend_gpu``: wait for OmniVoice's free VRAM, as at the
    job's start. A GPU that does not come back fails the stage with the admission's code
    (GPU_VRAM_WAIT_EXHAUSTED), never with a CUDA OOM. Nothing to do when the GPU was not lent.
    """
    if job_id not in _gpu_lent:
        return
    gpu = _gpu_module()
    await _admit(job_id, partial(gpu.admission, minimum_free_mib=OMNIVOICE_MINIMUM_FREE_MIB))
    _gpu_lent.discard(job_id)
    logger.info("dubduo_gpu_reclaim job_id=%s", job_id)


@asynccontextmanager
async def _dubduo_gpu_job(job_id: str, *, cleanup_only: bool = False):
    gpu = _gpu_module()
    guard = gpu.production_gate if cleanup_only else partial(gpu.admission, minimum_free_mib=OMNIVOICE_MINIMUM_FREE_MIB)
    with ExitStack() as held:
        await _admit(job_id, guard, held)
        await _finish_thread_call(cuda_memory.reset_peak)
        try:
            yield
        finally:
            await _release_models(job_id)


async def _run_job(job_id: str) -> None:
    global _running_job_id
    db = next(get_db())
    try:
        job = db.get(DubJob, job_id)
        if job is None or job.status != "queued":
            return
        _running_job_id = job_id
        job.status = "running"
        job.started_at = job.started_at or _now()
        db.commit()
        _publish(job)

        worker = is_dubduo_worker()
        gpu_held = False
        async with AsyncExitStack() as resources:
            for index, name in enumerate(job.steps or []):
                job = db.get(DubJob, job_id)
                if name in (job.done_steps or []):
                    continue
                ctx = JobContext(job, db, index)
                ctx.check_cancel()
                job.stage = name
                job.message = stage_label(name)
                db.commit()
                await ctx.progress(0.0, stage_label(name), force=True)
                stage_name, _ = split_step(name)
                if worker and not gpu_held and stage_name in MODEL_STAGES:
                    await resources.enter_async_context(_dubduo_gpu_job(job_id))
                    gpu_held = True
                    ctx.check_cancel()
                await _STAGES[stage_name].fn(ctx)
                db.expire_all()
                job = db.get(DubJob, job_id)
                job.done_steps = [*(job.done_steps or []), name]
                db.commit()
            if worker and not gpu_held and any(split_step(name)[0] in MODEL_STAGES for name in job.done_steps or []):
                # A retry can resume past all model checkpoints after cleanup failed.
                await resources.enter_async_context(_dubduo_gpu_job(job_id, cleanup_only=True))

        if worker and job_id in _cancel_requested:
            raise JobCancelled()
        job = db.get(DubJob, job_id)
        job.status = "done"
        job.progress = 1.0
        job.stage = None
        job.message = None
        job.finished_at = _now()
        db.commit()
        _publish(job)
    except JobCancelled:
        db.rollback()
        job = db.get(DubJob, job_id)
        if job is not None:
            job.status = "cancelled"
            job.message = "Cancelled"
            job.finished_at = _now()
            db.commit()
            _publish(job)
    except asyncio.CancelledError:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        if is_dubduo_gpu_out_of_memory(exc):
            exc = StageError(DUBDUO_GPU_OOM, code=DUBDUO_GPU_OOM)
        if not isinstance(exc, StageError):
            traceback.print_exc()
        job = db.get(DubJob, job_id)
        if job is not None:
            job.status = "failed"
            job.error = str(exc) or exc.__class__.__name__
            job.error_code = getattr(exc, "code", "stage_failed")
            if getattr(exc, "action", None):
                job.result = {**(job.result or {}), "action": exc.action}
            job.finished_at = _now()
            db.commit()
            _publish(job)
    finally:
        _cancel_requested.discard(job_id)
        _gpu_lent.discard(job_id)
        _running_job_id = None
        db.close()


async def _worker_loop() -> None:
    assert _queue is not None
    while True:
        job_id = await _queue.get()
        try:
            await _run_job(job_id)
        except Exception:
            traceback.print_exc()
        finally:
            _queue.task_done()


def recover_interrupted(db: Session) -> int:
    """Mark jobs a previous process left queued or running as interrupted."""
    rows = db.query(DubJob).filter(DubJob.status.in_(ACTIVE_STATUSES)).all()
    for job in rows:
        job.status = "interrupted"
        job.message = "Voicebox closed before this finished. Resume to continue."
    db.commit()
    return len(rows)


def init(force: bool = False) -> None:
    """Start the worker. Call once from app startup, inside the running loop."""
    global _queue, _worker, _loop
    if _worker is not None and not _worker.done() and not force:
        return
    if _worker is not None:
        _worker.cancel()
    _queue = asyncio.Queue()
    _loop = asyncio.get_running_loop()
    _cancel_requested.clear()
    db = next(get_db())
    try:
        count = recover_interrupted(db)
        if count:
            logger.info("Marked %d dub job(s) as interrupted", count)
    finally:
        db.close()
    _worker = create_background_task(_worker_loop())


async def wait_idle() -> None:
    """Wait until every queued job has run (tests)."""
    if _queue is not None:
        await _queue.join()
