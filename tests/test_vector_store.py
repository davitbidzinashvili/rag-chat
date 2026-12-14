import pytest

chromadb = pytest.importorskip("chromadb")

from app.services.chunker import Chunk
from app.services.vector_store import VectorStore


@pytest.fixture
def store(tmp_path):
    # a real on-disk Chroma in a temporary folder, deleted after each test
    return VectorStore(path=str(tmp_path / "chroma"))


def _chunks(*items):
    return [Chunk(text=t, page=p, index=i) for i, (t, p) in enumerate(items)]


# Tiny 3-D "embeddings": each axis stands for a topic, so similarity is obvious.
CAT = [1.0, 0.0, 0.0]
DOG = [0.0, 1.0, 0.0]
CAR = [0.0, 0.0, 1.0]


def _fill(store):
    store.add_chunks(
        "doc1", "animals.pdf", _chunks(("cats purr", 1), ("dogs bark", 2)), [CAT, DOG]
    )
    store.add_chunks("doc2", "cars.pdf", _chunks(("cars drive", 5)), [CAR])


def test_search_returns_most_similar_first_with_metadata(store):
    _fill(store)
    hits = store.search([0.9, 0.1, 0.0], top_k=3)
    assert [h.text for h in hits] == ["cats purr", "dogs bark", "cars drive"]
    best = hits[0]
    assert (best.filename, best.page, best.document_id) == ("animals.pdf", 1, "doc1")
    assert best.score > hits[1].score > hits[2].score


def test_identical_vector_has_score_one(store):
    _fill(store)
    assert store.search(CAT, top_k=1)[0].score == pytest.approx(1.0, abs=1e-4)


def test_top_k_limits_results(store):
    _fill(store)
    assert len(store.search(CAT, top_k=2)) == 2


def test_top_k_larger_than_store_is_fine(store):
    _fill(store)
    assert len(store.search(CAT, top_k=50)) == 3


def test_search_filtered_by_document(store):
    _fill(store)
    hits = store.search(CAT, top_k=5, document_ids=["doc2"])
    assert [h.document_id for h in hits] == ["doc2"]


def test_search_empty_store_returns_nothing(store):
    assert store.search(CAT, top_k=5) == []


def test_list_documents_counts_chunks(store):
    _fill(store)
    docs = {d.document_id: d for d in store.list_documents()}
    assert docs["doc1"].chunk_count == 2 and docs["doc1"].filename == "animals.pdf"
    assert docs["doc2"].chunk_count == 1


def test_delete_document_removes_only_its_chunks(store):
    _fill(store)
    assert store.delete_document("doc1") == 2
    assert [d.document_id for d in store.list_documents()] == ["doc2"]
    assert all(h.document_id == "doc2" for h in store.search(CAT, top_k=5))


def test_delete_unknown_document_returns_zero(store):
    assert store.delete_document("nope") == 0


def test_reindexing_same_document_does_not_duplicate(store):
    _fill(store)
    _fill(store)
    assert {d.document_id: d.chunk_count for d in store.list_documents()} == {
        "doc1": 2,
        "doc2": 1,
    }


def test_mismatched_lengths_are_rejected(store):
    with pytest.raises(ValueError):
        store.add_chunks("d", "f.pdf", _chunks(("a", 1), ("b", 1)), [CAT])


def test_data_survives_reopening_the_store(tmp_path):
    path = str(tmp_path / "chroma")
    first = VectorStore(path=path)
    first.add_chunks("doc1", "a.pdf", _chunks(("cats purr", 1)), [CAT])
    del first
    assert VectorStore(path=path).search(CAT, top_k=1)[0].text == "cats purr"
