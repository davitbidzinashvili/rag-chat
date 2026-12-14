"""Question answering: retrieve relevant chunks, then ask the LLM.

Two endpoints share the same retrieval step:
- POST /chat         -> one JSON response (answer + sources)
- POST /chat/stream  -> Server-Sent Events: `sources` first, then `token`
                        events as the answer is written, then `done`.
"""

import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.config import settings
from app.schemas import ChatRequest, ChatResponse, SourceOut
from app.services.embedder import Embedder, get_embedder
from app.services.llm import LLM, LLMError, LLMNotConfigured, get_llm
from app.services.vector_store import SearchHit, VectorStore, get_vector_store

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)

SNIPPET_CHARS = 200


def _sources(hits: list[SearchHit]) -> list[SourceOut]:
    """Sources come from retrieval, not from the model, so they cannot be invented."""
    return [
        SourceOut(
            filename=h.filename,
            page=h.page,
            snippet=h.text[:SNIPPET_CHARS] + ("…" if len(h.text) > SNIPPET_CHARS else ""),
            score=round(h.score, 4),
        )
        for h in hits
    ]


def _retrieve(
    req: ChatRequest, embedder: Embedder, store: VectorStore
) -> list[SearchHit]:
    query_vector = embedder.embed_query(req.question)
    return store.search(query_vector, settings.top_k, req.document_ids)


def _llm_unavailable(exc: Exception) -> HTTPException:
    if isinstance(exc, LLMNotConfigured):
        return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc))
    return HTTPException(status.HTTP_502_BAD_GATEWAY, f"LLM request failed: {exc}")


def _retrieve_or_raise(
    req: ChatRequest, embedder: Embedder, store: VectorStore
) -> list[SearchHit]:
    """Embedding the question also calls Gemini, so map its errors too."""
    try:
        return _retrieve(req, embedder, store)
    except (LLMNotConfigured, LLMError) as exc:
        raise _llm_unavailable(exc) from exc


@router.post("", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    embedder: Embedder = Depends(get_embedder),
    store: VectorStore = Depends(get_vector_store),
    llm: LLM = Depends(get_llm),
) -> ChatResponse:
    hits = _retrieve_or_raise(req, embedder, store)
    try:
        answer = llm.answer(req.question, hits)
    except (LLMNotConfigured, LLMError) as exc:
        raise _llm_unavailable(exc) from exc
    return ChatResponse(answer=answer, sources=_sources(hits))


def _sse(event: str, data) -> str:
    # one SSE message: "event: name\ndata: <json>\n\n"; JSON keeps newlines safe
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/stream")
def chat_stream(
    req: ChatRequest,
    embedder: Embedder = Depends(get_embedder),
    store: VectorStore = Depends(get_vector_store),
    llm: LLM = Depends(get_llm),
) -> StreamingResponse:
    try:
        llm.ensure_ready()  # fail with a proper 503 BEFORE the stream starts
    except LLMNotConfigured as exc:
        raise _llm_unavailable(exc) from exc
    hits = _retrieve_or_raise(req, embedder, store)

    def events() -> Iterator[str]:
        yield _sse("sources", [s.model_dump() for s in _sources(hits)])
        try:
            for piece in llm.stream_answer(req.question, hits):
                yield _sse("token", piece)
        except LLMError as exc:  # headers are already sent, so report in-band
            yield _sse("error", str(exc))
            return
        except Exception:  # never leave the browser with a silently cut stream
            logger.exception("Streaming answer failed")
            yield _sse("error", "პასუხის გენერირებისას მოულოდნელი შეცდომა მოხდა.")
            return
        yield _sse("done", "")

    return StreamingResponse(events(), media_type="text/event-stream")
