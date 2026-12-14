"""Upload, list and delete documents.

Endpoints are plain `def` (not `async def`): parsing and embedding are
CPU-heavy, and FastAPI runs plain `def` handlers in a thread pool, so one
slow upload does not freeze every other request.
"""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, status

from app.config import settings
from app.schemas import DocumentOut
from app.services.chunker import chunk_pages
from app.services.embedder import Embedder, get_embedder
from app.services.gemini import GeminiError, GeminiNotConfigured
from app.services.parser import UnsupportedFileType, parse_file
from app.services.vector_store import VectorStore, get_vector_store

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile,
    embedder: Embedder = Depends(get_embedder),
    store: VectorStore = Depends(get_vector_store),
) -> DocumentOut:
    """Parse -> chunk -> embed -> store. Returns the new document's id."""
    filename = file.filename or "unnamed"

    # read at most limit+1 bytes: enough to detect "too big" without loading it all
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            413,
            f"File is larger than {settings.max_upload_mb} MB.",
        )

    try:
        pages = parse_file(filename, data)
    except UnsupportedFileType as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:  # corrupt or encrypted PDF, etc.
        raise HTTPException(
            422, f"Could not read the file: {exc}"
        ) from exc

    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(
            422,
            "No text could be extracted. A scanned (image-only) PDF needs OCR, "
            "which is not supported.",
        )

    try:
        vectors = embedder.embed_passages([c.text for c in chunks])
    except GeminiNotConfigured as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except GeminiError as exc:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, f"Embedding request failed: {exc}"
        ) from exc
    document_id = uuid.uuid4().hex
    store.add_chunks(document_id, filename, chunks, vectors)
    return DocumentOut(
        document_id=document_id, filename=filename, chunk_count=len(chunks)
    )


@router.get("", response_model=list[DocumentOut])
def list_documents(store: VectorStore = Depends(get_vector_store)) -> list[DocumentOut]:
    return [
        DocumentOut(
            document_id=d.document_id, filename=d.filename, chunk_count=d.chunk_count
        )
        for d in store.list_documents()
    ]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: str, store: VectorStore = Depends(get_vector_store)
) -> Response:
    if store.delete_document(document_id) == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
