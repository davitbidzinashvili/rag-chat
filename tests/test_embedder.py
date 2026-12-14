import pytest

import math

from app.services.embedder import GeminiEmbedder, LocalEmbedder, normalize
from app.services.vector_store import collection_name_for
from tests.fakes import FakeGeminiClient, api_error


class FakeModel:
    """Stands in for SentenceTransformer: records calls, returns tiny vectors."""

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return [[float(len(t)), 1.0] for t in texts]


def test_e5_passages_get_passage_prefix():
    model = FakeModel()
    LocalEmbedder("intfloat/multilingual-e5-base", model=model).embed_passages(["a", "b"])
    assert model.calls[0][0] == ["passage: a", "passage: b"]


def test_e5_query_gets_query_prefix_and_returns_single_vector():
    model = FakeModel()
    vector = LocalEmbedder("intfloat/multilingual-e5-base", model=model).embed_query("hi")
    assert model.calls[0][0] == ["query: hi"]
    assert vector == [float(len("query: hi")), 1.0]


def test_non_e5_model_gets_no_prefixes():
    model = FakeModel()
    embedder = LocalEmbedder("BAAI/bge-m3", model=model)
    embedder.embed_passages(["a"])
    embedder.embed_query("q")
    assert model.calls[0][0] == ["a"]
    assert model.calls[1][0] == ["q"]


def test_vectors_are_requested_normalized():
    model = FakeModel()
    LocalEmbedder("intfloat/multilingual-e5-base", model=model).embed_query("x")
    assert model.calls[0][1]["normalize_embeddings"] is True


def test_empty_input_does_not_load_the_model():
    # no model injected and no call to sentence-transformers must happen
    assert LocalEmbedder("intfloat/multilingual-e5-base").embed_passages([]) == []


# ---------- Gemini ----------

def _gemini(client):
    return GeminiEmbedder("gemini-embedding-001", dimensions=768, client=client, retry_delay=0)


def test_gemini_uses_document_and_query_task_types():
    client = FakeGeminiClient()
    embedder = _gemini(client)
    embedder.embed_passages(["a cat"])
    embedder.embed_query("cat?")
    docs, query = client.calls("embed")
    assert docs["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert query["config"].task_type == "RETRIEVAL_QUERY"
    assert docs["config"].output_dimensionality == 768
    assert docs["model"] == "gemini-embedding-001"


def test_gemini_batches_requests_of_at_most_100_texts():
    client = FakeGeminiClient()
    vectors = _gemini(client).embed_passages([f"cat {i}" for i in range(250)])
    assert len(vectors) == 250
    assert [len(c["contents"]) for c in client.calls("embed")] == [100, 100, 50]


def test_gemini_vectors_are_normalized():
    client = FakeGeminiClient()
    vector = _gemini(client).embed_query("cat cat dog")
    assert math.isclose(sum(x * x for x in vector), 1.0)


def test_gemini_empty_input_makes_no_call():
    client = FakeGeminiClient()
    assert _gemini(client).embed_passages([]) == []
    assert client.models.calls == []


def test_gemini_rate_limit_is_retried():
    client = FakeGeminiClient(failures=[api_error(429)])
    assert len(_gemini(client).embed_passages(["cat"])) == 1
    assert len(client.calls("embed")) == 2


def test_normalize_handles_zero_vector():
    assert normalize([0.0, 0.0]) == [0.0, 0.0]
    assert normalize([3.0, 4.0]) == [0.6, 0.8]


def test_each_embedding_model_gets_its_own_collection():
    a = collection_name_for("gemini-embedding-001", 768)
    b = collection_name_for("intfloat/multilingual-e5-base")
    assert a == "chunks-gemini-embedding-001-768"
    assert b == "chunks-intfloat-multilingual-e5-base"
    assert len(collection_name_for("x" * 300)) <= 63


@pytest.mark.slow
def test_real_model_ranks_relevant_passage_first():
    """Downloads the real model (~1 GB). Run with: python -m pytest -m slow"""
    pytest.importorskip("sentence_transformers")
    embedder = LocalEmbedder("intfloat/multilingual-e5-base")
    query = embedder.embed_query("როგორ გავაუქმო გამოწერა?")
    relevant, irrelevant = embedder.embed_passages(
        [
            "გამოწერის გაუქმება შესაძლებელია პროფილის პარამეტრებში.",
            "ხაჭაპური გემრიელი ქართული კერძია, რომელიც ყველით მზადდება.",
        ]
    )
    score = lambda v: sum(a * b for a, b in zip(query, v))  # noqa: E731
    assert score(relevant) > score(irrelevant)
