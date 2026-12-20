import asyncio
from contextlib import contextmanager
import os

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from .. import storage
from ..schemas import DocumentUpdateRequest, TagRequest
from ..services import document_assets, document_scope, ingestion, local_vision, parser_worker, pdf_preview, retrieval
from ..validators import validate_document_id, validate_tag


router = APIRouter()


@router.get("/documents")
def get_documents(request: Request):
    return {"documents": storage.list_document_payloads(request.app.state.sqlite)}


@router.get("/documents/search")
def search_documents(
    request: Request,
    q: str = Query(min_length=1, max_length=512),
    limit: int = Query(default=20, ge=1, le=100),
    document_ids: list[str] | None = Query(default=None, max_length=2000),
):
    """Local keyword search remains available while inference is offline."""
    with document_scope.selected_documents(document_ids):
        sources = retrieval.keyword_search(request.app.state, q, limit)
        if not document_scope.sources_current(request.app.state.sqlite, sources):
            raise HTTPException(status_code=409, detail="The library changed. Retry the search.")
    return {"sources": sources}


@router.get("/documents/{doc_id}")
def get_document(request: Request, doc_id: str):
    doc_id = validate_document_id(doc_id)
    payload = storage.get_document_payload(request.app.state.sqlite, doc_id)
    if not payload:
        raise HTTPException(status_code=404, detail="Document not found.")
    return payload


@contextmanager
def _reader_errors():
    try:
        yield
    except local_vision.VisionUnavailable as exc:
        raise HTTPException(status_code=503, detail="Confirm the configured local vision server before reading.") from exc
    except local_vision.VisionFailed as exc:
        raise HTTPException(status_code=502, detail="Local vision did not return a usable reading.") from exc
    except pdf_preview.SourceChanged as exc:
        raise HTTPException(status_code=409, detail="The cited PDF changed or is unavailable. Refresh the source.") from exc
    except pdf_preview.PreviewBusy as exc:
        raise HTTPException(status_code=429, detail="Page previews are busy. Retry shortly.") from exc
    except parser_worker.ParserTimeout as exc:
        raise HTTPException(status_code=504, detail="PDF preview timed out.") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Unable to preview this PDF page or region.") from exc


@router.post("/documents/{doc_id}/read-region")
def read_region(request: Request, doc_id: str, body: local_vision.RegionReadRequest):
    """Interpret one explicitly selected crop without storing a chat or source."""
    doc_id = validate_document_id(doc_id)
    with _reader_errors():
        result = local_vision.read_region(request.app.state, doc_id, body)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@router.post("/documents/{doc_id}/page-preview", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def document_page_preview(request: Request, doc_id: str, body: pdf_preview.PagePreviewRequest):
    """Render an authenticated citation using only the library's registered PDF path."""
    doc_id = validate_document_id(doc_id)
    with _reader_errors():
        preview = pdf_preview.preview(request.app.state.sqlite, doc_id, body)
    return Response(preview.png, media_type="image/png", headers={
        "Cache-Control": "no-store",
        "X-Page-Count": str(preview.page_count),
        "X-Region-Highlighted": str(preview.bounds is not None).lower(),
        **({"X-Region-Bounds": ",".join(map(str, preview.bounds))} if preview.bounds else {}),
        "X-Content-Type-Options": "nosniff",
    })


@router.get("/documents/{doc_id}/assets/{asset_id}")
def get_document_asset(request: Request, doc_id: str, asset_id: str):
    doc_id = validate_document_id(doc_id)
    if not document_assets.ASSET_ID_PATTERN.fullmatch(asset_id):
        raise HTTPException(status_code=400, detail="Invalid asset identifier.")
    row = storage.fetchone(
        request.app.state.sqlite,
        """
        SELECT filename, mime_type
        FROM document_assets
        WHERE doc_id = ? AND id = ?
        """,
        (doc_id, asset_id),
    )
    if not row:
        raise HTTPException(status_code=404, detail="Document asset not found.")
    path = document_assets.asset_path(request.app.state.settings.data_dir, doc_id, row["filename"])
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Document asset file is unavailable.")
    return FileResponse(path, media_type=row["mime_type"])


@router.patch("/documents/{doc_id}")
async def patch_document(request: Request, doc_id: str, body: DocumentUpdateRequest):
    doc_id = validate_document_id(doc_id)
    if body.display_name is None or not body.display_name.strip():
        raise HTTPException(status_code=400, detail="display_name is required.")
    storage.execute(
        request.app.state.sqlite,
        "UPDATE documents SET display_name = ? WHERE id = ? AND type = 'file'",
        (body.display_name.strip(), doc_id),
    )
    await request.app.state.event_bus.publish("document", {"id": doc_id, "status": "updated"})
    return get_document(request, doc_id)


@router.post("/documents/{doc_id}/tags")
async def add_tag(request: Request, doc_id: str, body: TagRequest):
    doc_id = validate_document_id(doc_id)
    tag = validate_tag(body.tag)
    if not storage.fetchone(
        request.app.state.sqlite,
        "SELECT id FROM documents WHERE id = ? AND type = 'file'",
        (doc_id,),
    ):
        raise HTTPException(status_code=404, detail="Document not found.")
    storage.execute(
        request.app.state.sqlite,
        "INSERT OR IGNORE INTO document_tags (doc_id, tag) VALUES (?, ?)",
        (doc_id, tag),
    )
    await request.app.state.event_bus.publish(
        "document",
        {"id": doc_id, "status": "tagged", "tag": tag},
    )
    return {"status": "success", "tag": tag}


@router.delete("/documents/{doc_id}/tags/{tag}")
async def delete_tag(request: Request, doc_id: str, tag: str):
    doc_id = validate_document_id(doc_id)
    tag = validate_tag(tag)
    storage.execute(
        request.app.state.sqlite,
        "DELETE FROM document_tags WHERE doc_id = ? AND tag = ?",
        (doc_id, tag),
    )
    await request.app.state.event_bus.publish(
        "document",
        {"id": doc_id, "status": "untagged", "tag": tag},
    )
    return {"status": "success"}


@router.post("/documents/{doc_id}/reindex")
async def reindex_document(request: Request, doc_id: str):
    if getattr(request.app.state, "retrieval_error", None):
        raise HTTPException(status_code=503, detail=request.app.state.retrieval_error)
    doc_id = validate_document_id(doc_id)
    row = storage.fetchone(
        request.app.state.sqlite,
        "SELECT path, extraction_mode FROM documents WHERE id = ? AND type = 'file'",
        (doc_id,),
    )
    if not row:
        raise HTTPException(status_code=404, detail="Document not found.")
    job = await request.app.state.job_manager.enqueue_ingest(
        row["path"],
        kind="reindex",
        target_doc_id=doc_id,
        force_text=row["extraction_mode"] == "text",
    )
    return {
        "job_id": job["id"],
        "status": job["status"],
        "message": "Document queued for reindexing.",
    }


@router.delete("/documents/{doc_id}")
async def delete_document(request: Request, doc_id: str):
    doc_id = validate_document_id(doc_id)
    if not await asyncio.to_thread(ingestion.delete_document, request.app.state, doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    await request.app.state.event_bus.publish("document", {"id": doc_id, "status": "deleted"})
    return {"status": "success"}
