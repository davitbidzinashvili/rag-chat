"""Turn text into embedding vectors.

Two interchangeable providers share one small interface
(`embed_passages` for documents, `embed_query` for questions):

- GeminiEmbedder (default): Google's `gemini-embedding-001` through the free
  Gemini API. Multilingual (Georgian works well), nothing to download.
- LocalEmbedder: a sentence-transformers model (e.g. multilingual-e5-base)
  running on your own CPU. Fully offline, but needs torch (~1 GB).

Details that matter for retrieval quality:
- Documents and questions must be embedded by the SAME model, or their
  vectors live in different spaces and similarity is meaningless.
- Both providers distinguish documents from questions: Gemini with
  `task_type` RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY, E5 models with the
  "passage: " / "query: " prefixes they were trained with.
- Vectors are L2-normalized, so cosine similarity equals the dot product.
  (Gemini only normalizes the full 3072-dim vector, so we normalize ourselves.)
"""

import math
from functools import lru_cache
from typing import Protocol

from app.config import settings
from app.services import gemini


class Embedder(Protocol):
    model_name: str

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [float(x) / norm for x in vector]


class GeminiEmbedder:
    BATCH = 100  # the API accepts at most 100 texts per request

    def __init__(
        self,
        model_name: str = "gemini-embedding-001",
        dimensions: int = 768,
        client=None,
        retry_delay: float = 2.0,
    ):
        self.model_name = model_name
        self.dimensions = dimensions
        self.retry_delay = retry_delay
        self._client = client  # can be injected, e.g. a fake client in tests

    def _get_client(self):
        if self._client is None:
            self._client = gemini.get_client()
        return self._client

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        client = self._get_client()
        config = types.EmbedContentConfig(
            task_type=task_type, output_dimensionality=self.dimensions
        )
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            batch = texts[start : start + self.BATCH]
            result = gemini.with_retry(
                lambda: client.models.embed_content(
                    model=self.model_name, contents=batch, config=config
                ),
                base_delay=self.retry_delay,
            )
            vectors.extend(normalize(e.values) for e in result.embeddings)
        if len(vectors) != len(texts):
            raise gemini.GeminiError(
                f"Expected {len(texts)} embeddings, got {len(vectors)}."
            )
        return vectors

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks (used when indexing)."""
        if not texts:
            return []
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question (used when searching)."""
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class LocalEmbedder:
    def __init__(self, model_name: str, model=None, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model  # can be injected, e.g. a fake model in tests
        self._use_e5_prefixes = "e5" in model_name.lower()

    def _get_model(self):
        if self._model is None:
            # imported here so the rest of the app (and most tests) do not
            # need the heavy sentence-transformers / torch install
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in v] for v in vectors]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks (used when indexing)."""
        if not texts:
            return []
        if self._use_e5_prefixes:
            texts = [f"passage: {t}" for t in texts]
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question (used when searching)."""
        if self._use_e5_prefixes:
            text = f"query: {text}"
        return self._encode([text])[0]


def create_embedder() -> Embedder:
    if settings.embedding_provider == "local":
        return LocalEmbedder(settings.embedding_model)
    return GeminiEmbedder(settings.embedding_model, settings.embedding_dim)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Shared instance: the model / client is created once, not on every request."""
    return create_embedder()
