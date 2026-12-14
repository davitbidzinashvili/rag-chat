"""Store chunk vectors in ChromaDB and search them by similarity.

Each stored record is: id + vector + original text + metadata.
Metadata (document_id, filename, page, chunk_index) is what lets us
cite sources and filter a search to specific documents.

The collection uses COSINE distance. Chroma returns distance = 1 - cosine
similarity, so we convert back: score = 1 - distance (higher = more similar).
"""

import re
from dataclasses import dataclass
from functools import lru_cache

from app.config import settings
from app.services.chunker import Chunk

COLLECTION_NAME = "chunks"
_BATCH = 500  # Chroma limits how many records one call may carry


@dataclass(frozen=True)
class SearchHit:
    text: str
    filename: str
    page: int
    document_id: str
    chunk_index: int
    score: float  # cosine similarity, higher is better


@dataclass(frozen=True)
class DocumentInfo:
    document_id: str
    filename: str
    chunk_count: int


def collection_name_for(embedding_model: str, dimensions: int | None = None) -> str:
    """One collection per embedding model.

    Vectors from different models (or sizes) cannot be compared, and Chroma
    rejects a query whose vector length differs from the stored ones. Keeping
    a separate collection per model means switching EMBEDDING_MODEL never
    breaks an existing database: you simply re-upload into the new one.
    """
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embedding_model).strip("-").lower()
    suffix = f"-{dimensions}" if dimensions else ""
    return f"{COLLECTION_NAME}-{slug}{suffix}"[:63].rstrip("-")  # Chroma name rules


class VectorStore:
    def __init__(
        self,
        path: str | None = None,
        client=None,
        collection_name: str = COLLECTION_NAME,
    ):
        """`client` can be injected (e.g. an in-memory client in tests)."""
        if client is None:
            import chromadb  # lazy: heavy import

            client = chromadb.PersistentClient(path=path or settings.chroma_path)
        self._collection = client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> int:
        """Store chunks with their vectors. Returns how many were stored."""
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks ({len(chunks)}) and vectors ({len(vectors)}) must match"
            )
        for start in range(0, len(chunks), _BATCH):
            part = chunks[start : start + _BATCH]
            self._collection.upsert(  # upsert: re-indexing the same id is safe
                ids=[f"{document_id}:{c.index}" for c in part],
                embeddings=vectors[start : start + _BATCH],
                documents=[c.text for c in part],
                metadatas=[
                    {
                        "document_id": document_id,
                        "filename": filename,
                        "page": c.page,
                        "chunk_index": c.index,
                    }
                    for c in part
                ],
            )
        return len(chunks)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        """Return the top_k most similar chunks, best first.

        If document_ids is given, only those documents are searched.
        """
        total = self._collection.count()
        if top_k <= 0 or total == 0:
            return []
        where = {"document_id": {"$in": document_ids}} if document_ids else None
        result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, total),  # never ask for more than exists
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                SearchHit(
                    text=text,
                    filename=meta["filename"],
                    page=meta["page"],
                    document_id=meta["document_id"],
                    chunk_index=meta["chunk_index"],
                    score=1.0 - distance,
                )
            )
        return hits

    def list_documents(self) -> list[DocumentInfo]:
        """One entry per document with its chunk count (fine for an MVP-size store)."""
        metadatas = self._collection.get(include=["metadatas"])["metadatas"]
        docs: dict[str, DocumentInfo] = {}
        for meta in metadatas:
            doc_id = meta["document_id"]
            current = docs.get(doc_id)
            count = (current.chunk_count if current else 0) + 1
            docs[doc_id] = DocumentInfo(doc_id, meta["filename"], count)
        return sorted(docs.values(), key=lambda d: d.filename)

    def delete_document(self, document_id: str) -> int:
        """Remove all chunks of a document. Returns how many were deleted."""
        ids = self._collection.get(where={"document_id": document_id})["ids"]
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Shared instance, created on first use."""
    dims = settings.embedding_dim if settings.embedding_provider == "gemini" else None
    return VectorStore(
        collection_name=collection_name_for(settings.embedding_model, dims)
    )
