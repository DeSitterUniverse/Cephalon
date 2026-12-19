import asyncio

from fastapi import APIRouter, HTTPException, Request

from .. import chat_store, storage
from ..services import conversation_memory


router = APIRouter()


@router.get("/conversations")
def list_conversations(request: Request, archived: bool = False):
    return {"conversations": storage.list_conversations(request.app.state.sqlite, archived=archived)}


@router.get("/privacy/storage")
def inspect_storage(request: Request):
    db = request.app.state.sqlite
    tables = ("conversations", "messages", "message_sources", "conversation_memory",
              "memory_jobs", "memory_cleanup", "retrieval_queries", "answer_records", "eval_cases")
    return {table: storage.fetchone(db, f"SELECT COUNT(*) FROM {table}")[0] for table in tables}


@router.post("/conversations")
def create_conversation(request: Request):
    return storage.create_conversation(request.app.state.sqlite)


@router.get("/conversations/{conversation_id}")
def get_conversation(
    request: Request,
    conversation_id: str,
    limit: int = 100,
    before: int | None = None,
):
    payload = storage.get_conversation(
        request.app.state.sqlite,
        conversation_id,
        message_limit=limit,
        before=before,
    )
    if not payload:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return payload


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(request: Request, conversation_id: str, body: dict):
    payload = storage.rename_conversation(
        request.app.state.sqlite,
        conversation_id,
        str(body.get("title", "")),
    )
    if not payload:
        raise HTTPException(status_code=400, detail="Conversation title is required.")
    await request.app.state.event_bus.publish(
        "conversation",
        {"id": conversation_id, "status": "renamed"},
    )
    return payload


async def _archive(request: Request, conversation_id: str, archived: bool):
    if not chat_store.set_archived(request.app.state.sqlite, conversation_id, archived):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    status = "archived" if archived else "restored"
    await request.app.state.event_bus.publish("conversation", {"id": conversation_id, "status": status})
    return {"status": status}


@router.post("/conversations/{conversation_id}/archive")
async def archive_conversation(request: Request, conversation_id: str):
    return await _archive(request, conversation_id, True)


@router.post("/conversations/{conversation_id}/restore")
async def restore_conversation(request: Request, conversation_id: str):
    return await _archive(request, conversation_id, False)


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(request: Request, conversation_id: str):
    state = request.app.state
    if not chat_store.delete(state.sqlite, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    state.embedding_cache = None
    state.rerank_cache = None
    await asyncio.to_thread(conversation_memory.cleanup, state)
    await request.app.state.event_bus.publish(
        "conversation",
        {"id": conversation_id, "status": "deleted"},
    )
    return {"status": "success"}
