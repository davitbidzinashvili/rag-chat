"""Test doubles shared by several test files.

They mimic just enough of the `google-genai` client
(`client.models.generate_content / generate_content_stream / embed_content`)
and of a sentence-transformers model, so tests run offline, fast and free.
"""

import math

WORDS = ["cat", "dog", "car"]


def keyword_vector(text: str) -> list[float]:
    """A 3-dim 'embedding': how often cat / dog / car appear, normalized."""
    v = [float(text.lower().count(w)) for w in WORDS]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class KeywordModel:
    """Stands in for a SentenceTransformer model."""

    def encode(self, texts, **kwargs):
        return [keyword_vector(t) for t in texts]


def api_error(code: int, message: str = "boom"):
    from google.genai import errors

    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": "X"}})


class Chunk:
    def __init__(self, text):
        self.text = text


class Embedding:
    def __init__(self, values):
        self.values = values


class FakeModels:
    def __init__(self, answer="fake answer [1]", chunks=("fake ", "answer"), failures=()):
        self.answer = answer
        self.chunks = list(chunks)
        self.failures = list(failures)  # exceptions raised by the next calls, in order
        self.calls: list[tuple[str, dict]] = []

    def _maybe_fail(self):
        if self.failures:
            raise self.failures.pop(0)

    def generate_content(self, **kwargs):
        self.calls.append(("generate", kwargs))
        self._maybe_fail()
        return Chunk(self.answer)

    def generate_content_stream(self, **kwargs):
        self.calls.append(("stream", kwargs))
        self._maybe_fail()
        return iter([Chunk(c) for c in self.chunks])

    def embed_content(self, **kwargs):
        self.calls.append(("embed", kwargs))
        self._maybe_fail()
        return type(
            "Result",
            (),
            {"embeddings": [Embedding(keyword_vector(t)) for t in kwargs["contents"]]},
        )()


class FakeGeminiClient:
    def __init__(self, **kwargs):
        self.models = FakeModels(**kwargs)

    def calls(self, kind):
        return [kw for k, kw in self.models.calls if k == kind]
