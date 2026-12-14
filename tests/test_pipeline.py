"""Integration test: the whole indexing + retrieval chain without any network.

A tiny keyword-counting fake model replaces the real embedding model, so the
test shows that the modules fit together (data shapes, ordering, metadata).
"""

import pytest

pytest.importorskip("chromadb")

from app.services.chunker import chunk_pages
from app.services.embedder import LocalEmbedder
from app.services.parser import parse_file
from app.services.vector_store import VectorStore
from tests.fakes import KeywordModel

def test_index_then_ask(tmp_path):
    text = (
        "Cats sleep a lot. A cat purrs when happy.\n\n"
        "Dogs bark at strangers. A dog loves walks.\n\n"
        "A car needs fuel. Every car has four wheels."
    )
    embedder = LocalEmbedder("fake-model", model=KeywordModel())
    store = VectorStore(path=str(tmp_path / "chroma"))

    # --- indexing ---
    pages = parse_file("pets.txt", text.encode("utf-8"))
    chunks = chunk_pages(pages, chunk_size=50, overlap=0)
    assert len(chunks) >= 3
    vectors = embedder.embed_passages([c.text for c in chunks])
    assert len(vectors) == len(chunks)  # order and count must match
    store.add_chunks("doc1", "pets.txt", chunks, vectors)

    # --- asking ---
    hits = store.search(embedder.embed_query("tell me about my cat"), top_k=2)
    assert "cat" in hits[0].text.lower()
    assert hits[0].filename == "pets.txt" and hits[0].page == 1

    hits = store.search(embedder.embed_query("which car?"), top_k=1)
    assert "car" in hits[0].text.lower()
