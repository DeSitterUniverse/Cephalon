"""Import queue and reindex operations."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request

from .. import storage


router = APIRouter()


async def _queue_reindex(request: Request, *, stale_only: bool) -> dict:
    app_state = request.app.state
    if getattr(app_state, "retrieval_error", None):
        raise HTTPException(status_code=503, detail=app_state.retrieval_error)
    return await app_state.job_manager.enqueue_reindex(stale_only=stale_only)


@router.post("/reindex/full")
async def reindex_full(request: Request):
    return await _queue_reindex(request, stale_only=False)


@router.post("/reindex/stale")
async def reindex_stale(request: Request):
    return await _queue_reindex(request, stale_only=True)


@router.get("/reindex/progress")
def reindex_progress(request: Request):
    app_state = request.app.state
    stale_count = storage.fetchone(
        app_state.sqlite, "SELECT COUNT(*) FROM documents WHERE type = 'file' AND stale_embedding = 1",
    )[0]
    run = storage.latest_reindex_run(app_state.sqlite)
    if run is None:
        return {
            "status": "idle", "processed": 0, "total": 0, "succeeded": 0, "failed": 0,
            "cancelled": 0, "stale_document_count": stale_count, "reindex_required": bool(stale_count),
        }
    return {
        "run_id": run["id"],
        "status": run["status"],
        "processed": run["processed_documents"],
        "total": run["total_documents"],
        "succeeded": run["succeeded_documents"],
        "failed": run["failed_documents"],
        "cancelled": run["cancelled_documents"],
        "stale_document_count": stale_count,
        "reindex_required": bool(stale_count),
    }


@router.get("/jobs")
def list_jobs(request: Request):
    return {"jobs": request.app.state.job_manager.list_jobs()}


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(request: Request, job_id: str):
    try:
        return await request.app.state.job_manager.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc


@router.post("/jobs/{job_id}/retry")
async def retry_job(request: Request, job_id: str):
    try:
        return await request.app.state.job_manager.retry_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/files")
def job_files(
    request: Request,
    job_id: str,
    status: Literal["queued", "running", "ready", "skipped", "failed"] | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
):
    try:
        return request.app.state.job_manager.list_files(job_id, status=status, offset=offset, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc
