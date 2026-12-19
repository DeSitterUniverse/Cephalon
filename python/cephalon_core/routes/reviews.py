"""Review selected library documents as a resumable local comparison."""

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..services import collection_review, evidence_matrix


router = APIRouter(prefix="/reviews")


class ReviewRequest(BaseModel):
    document_ids: list[Annotated[str, Field(min_length=1, max_length=512)]] = Field(min_length=1, max_length=2000)
    question: str = Field(default="", max_length=512)


def _call(handler, conn, *args):
    try:
        return handler(conn, *args)
    except collection_review.ReviewNotFound:
        raise HTTPException(404, "Review not found.") from None
    except collection_review.ReviewConflict as exc:
        raise HTTPException(409, str(exc)) from None


@router.get("")
def list_reviews(request: Request):
    return {"reviews": collection_review.list_reviews(request.app.state.sqlite)}


@router.post("")
async def start_review(request: Request, body: ReviewRequest):
    state = request.app.state
    result = await asyncio.to_thread(
        _call, collection_review.create_review, state.sqlite, body.document_ids, body.question,
    )
    state.review_manager.wake()
    return result


@router.get("/{review_id}")
def get_review(request: Request, review_id: str):
    return _call(collection_review.get_review, request.app.state.sqlite, review_id)


@router.post("/{review_id}/cancel")
def cancel_review(request: Request, review_id: str):
    return _call(collection_review.cancel_review, request.app.state.sqlite, review_id)


@router.post("/{review_id}/resume")
async def resume_review(request: Request, review_id: str):
    state = request.app.state
    result = await asyncio.to_thread(_call, collection_review.resume_review, state.sqlite, review_id)
    state.review_manager.wake()
    return result


@router.delete("/{review_id}")
def delete_review(request: Request, review_id: str):
    return _call(collection_review.delete_review, request.app.state.sqlite, review_id)


@router.get("/{review_id}/export")
def export_review(request: Request, review_id: str, format: Literal["markdown", "csv"] = "markdown"):
    review = get_review(request, review_id)
    return {"content": evidence_matrix.export(review, format)}
