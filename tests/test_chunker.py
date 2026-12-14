import pytest

from app.services.chunker import chunk_pages, split_text
from app.services.parser import Page


def _sentences(n: int) -> str:
    return " ".join(f"Sentence {i}." for i in range(n))


def test_short_text_is_one_chunk():
    assert split_text("hello world", chunk_size=100, overlap=10) == ["hello world"]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n\n  ", chunk_size=100, overlap=10) == []


def test_chunks_respect_size_limit():
    chunks = split_text(_sentences(200), chunk_size=100, overlap=30)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = split_text(_sentences(100), chunk_size=100, overlap=30)
    for prev, nxt in zip(chunks, chunks[1:]):
        last_sentence = prev.rsplit(". ", 1)[-1]
        assert last_sentence in nxt


def test_no_text_is_lost_without_overlap():
    text = _sentences(150)
    chunks = split_text(text, chunk_size=100, overlap=0)
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_long_word_is_hard_cut():
    chunks = split_text("a" * 2000, chunk_size=500, overlap=0)
    assert len(chunks) == 4
    assert all(len(c) <= 500 for c in chunks)


def test_splits_on_paragraphs_first():
    text = ("A" * 60) + "\n\n" + ("B" * 60)
    assert split_text(text, chunk_size=100, overlap=0) == ["A" * 60, "B" * 60]


def test_georgian_text():
    text = "ეს არის ქართული ტექსტი. " * 100
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1), (100, 150)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", chunk_size=size, overlap=overlap)


def test_chunk_pages_keeps_page_numbers_and_global_index():
    pages = [Page(1, _sentences(60)), Page(3, _sentences(60))]
    chunks = chunk_pages(pages, chunk_size=100, overlap=20)
    assert {c.page for c in chunks} == {1, 3}
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # all page-1 chunks come before page-3 chunks
    pages_in_order = [c.page for c in chunks]
    assert pages_in_order == sorted(pages_in_order)
