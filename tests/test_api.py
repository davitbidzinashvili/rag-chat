"""API tests with FastAPI's TestClient.

Every heavy dependency is replaced through `app.dependency_overrides`:
a keyword-counting fake embedding model, a Chroma store in a temp folder and
a fake LLM client. So these tests run offline, fast and for free, while still
exercising the real routing, validation, parsing, chunking and storage code.
"""

import json

import pymupdf
import pytest

pytest.importorskip("chromadb")
from fastapi.testclient import TestClient

from app.config import settings
from app.main import create_app
from app.services.embedder import LocalEmbedder, get_embedder
from app.services.llm import LLM, NO_CONTEXT_ANSWER, get_llm
from app.services.vector_store import VectorStore, get_vector_store
from tests.fakes import FakeGeminiClient, KeywordModel, api_error

@pytest.fixture
def fake_client():
    return FakeGeminiClient()


@pytest.fixture
def client(tmp_path, fake_client):
    app = create_app()
    embedder = LocalEmbedder("fake-model", model=KeywordModel())
    store = VectorStore(path=str(tmp_path / "chroma"))
    llm = LLM(api_key="k", model="test-model", client=fake_client, retry_delay=0)
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_llm] = lambda: llm
    return TestClient(app)


def _upload(client, name, content, mime="text/plain"):
    return client.post("/documents", files={"file": (name, content, mime)})


def _make_pdf(texts):
    doc = pymupdf.open()
    for t in texts:
        doc.new_page().insert_text((72, 72), t)
    data = doc.tobytes()
    doc.close()
    return data


# ---------- system ----------

def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_swagger_docs_are_served(client):
    assert client.get("/docs").status_code == 200
    assert "/documents" in client.get("/openapi.json").json()["paths"]


# ---------- documents ----------

def test_upload_text_file(client):
    r = _upload(client, "pets.txt", "Cats purr. Dogs bark.".encode())
    assert r.status_code == 201
    body = r.json()
    assert body["filename"] == "pets.txt" and body["chunk_count"] >= 1
    assert len(body["document_id"]) == 32


def test_upload_pdf_keeps_page_numbers(client):
    pdf = _make_pdf(["page one about cats", "page two about cars"])
    assert _upload(client, "a.pdf", pdf, "application/pdf").status_code == 201
    r = client.post("/chat", json={"question": "car"})
    assert r.json()["sources"][0]["page"] == 2


def test_list_documents(client):
    _upload(client, "a.txt", b"cat cat")
    _upload(client, "b.txt", b"dog dog")
    names = [d["filename"] for d in client.get("/documents").json()]
    assert names == ["a.txt", "b.txt"]


def test_unsupported_file_type_is_400(client):
    assert _upload(client, "image.png", b"data").status_code == 400


def test_empty_file_is_422(client):
    r = _upload(client, "empty.txt", b"   \n")
    assert r.status_code == 422 and "No text" in r.json()["detail"]


def test_corrupt_pdf_is_422(client):
    assert _upload(client, "bad.pdf", b"not really a pdf").status_code == 422


def test_too_large_file_is_413(client, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    assert _upload(client, "a.txt", b"x").status_code == 413


def test_missing_file_field_is_422(client):
    assert client.post("/documents").status_code == 422


def test_delete_document(client):
    doc_id = _upload(client, "a.txt", b"cat").json()["document_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []


def test_delete_unknown_document_is_404(client):
    assert client.delete("/documents/nope").status_code == 404


# ---------- chat ----------

def test_chat_answers_with_sources_and_sends_context_to_llm(client, fake_client):
    _upload(client, "pets.txt", b"My cat sleeps all day.")
    r = client.post("/chat", json={"question": "what does the cat do?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "fake answer [1]"
    src = body["sources"][0]
    assert (src["filename"], src["page"]) == ("pets.txt", 1)
    assert "cat sleeps" in src["snippet"] and 0 < src["score"] <= 1
    sent = fake_client.calls("generate")[0]["contents"]
    assert "My cat sleeps all day." in sent and "what does the cat do?" in sent


def test_chat_without_documents_skips_llm(client, fake_client):
    r = client.post("/chat", json={"question": "anything"})
    assert r.status_code == 200
    assert r.json() == {"answer": NO_CONTEXT_ANSWER, "sources": []}
    assert fake_client.models.calls == []


def test_chat_can_be_limited_to_documents(client):
    cats = _upload(client, "cats.txt", b"cat cat cat").json()["document_id"]
    _upload(client, "cars.txt", b"car car car")
    r = client.post("/chat", json={"question": "car", "document_ids": [cats]})
    assert {s["filename"] for s in r.json()["sources"]} == {"cats.txt"}


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "   "}, {}, {"question": "x" * 2001}])
def test_chat_rejects_invalid_questions(client, body):
    assert client.post("/chat", json=body).status_code == 422


def test_chat_without_api_key_is_503(client):
    client.app.dependency_overrides[get_llm] = lambda: LLM(api_key="", model="m")
    _upload(client, "a.txt", b"cat")
    r = client.post("/chat", json={"question": "cat"})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]


def test_chat_llm_failure_is_502(client):
    failing = FakeGeminiClient(failures=[api_error(400, "bad request")])
    client.app.dependency_overrides[get_llm] = lambda: LLM("k", "m", client=failing)
    _upload(client, "a.txt", b"cat")
    r = client.post("/chat", json={"question": "cat"})
    assert r.status_code == 502 and "bad request" in r.json()["detail"]


def test_upload_when_embedding_service_fails_is_502(client):
    from app.services.embedder import GeminiEmbedder

    failing = FakeGeminiClient(failures=[api_error(403, "denied")])
    client.app.dependency_overrides[get_embedder] = lambda: GeminiEmbedder(
        client=failing, retry_delay=0
    )
    r = _upload(client, "a.txt", b"cat")
    assert r.status_code == 502 and "API key" in r.json()["detail"]


# ---------- streaming ----------

def _parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_stream_sends_sources_then_tokens_then_done(client):
    _upload(client, "pets.txt", b"cat cat")
    r = client.post("/chat/stream", json={"question": "cat"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.text)
    assert [e for e, _ in events] == ["sources", "token", "token", "done"]
    assert events[0][1][0]["filename"] == "pets.txt"
    assert "".join(d for e, d in events if e == "token") == "fake answer"


def test_stream_without_api_key_is_503_before_streaming(client):
    client.app.dependency_overrides[get_llm] = lambda: LLM(api_key="", model="m")
    r = client.post("/chat/stream", json={"question": "cat"})
    assert r.status_code == 503


def test_stream_reports_llm_errors_in_band(client):
    failing = FakeGeminiClient(failures=[api_error(400, "bad request")])
    client.app.dependency_overrides[get_llm] = lambda: LLM("k", "m", client=failing)
    _upload(client, "pets.txt", b"cat cat")
    events = _parse_sse(client.post("/chat/stream", json={"question": "cat"}).text)
    assert [e for e, _ in events] == ["sources", "error"]
    assert "bad request" in events[1][1]
