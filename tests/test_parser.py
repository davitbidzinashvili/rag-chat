import pymupdf    
import pytest

from app.services.parser import UnsupportedFileType, parse_file, parse_text


def _make_pdf(texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_text_file_is_single_page():
    pages = parse_file("notes.txt", "გამარჯობა მსოფლიო".encode("utf-8"))
    assert len(pages) == 1
    assert pages[0].number == 1
    assert "გამარჯობა" in pages[0].text


def test_empty_text_file_has_no_pages():
    assert parse_text(b"   \n ") == []


def test_pdf_pages_keep_numbers_and_blank_pages_are_skipped():
    data = _make_pdf(["first page", "", "third page"])
    pages = parse_file("doc.PDF", data)
    assert [p.number for p in pages] == [1, 3]
    assert "first page" in pages[0].text
    assert "third page" in pages[1].text


def test_unsupported_extension():
    with pytest.raises(UnsupportedFileType):
        parse_file("image.png", b"data")
