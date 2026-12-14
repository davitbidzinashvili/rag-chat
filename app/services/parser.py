"""Turn an uploaded file (PDF or plain text) into a list of pages.

The page number is kept on purpose: it is later attached to every chunk
so answers can cite "file.pdf, page 12".
"""

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class UnsupportedFileType(ValueError):
    """Raised when the file extension is not supported."""


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as a reader would see it
    text: str


def parse_file(filename: str, data: bytes) -> list[Page]:
    """Dispatch to the right parser based on the file extension."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(data)
    if suffix in {".txt", ".md"}:
        return parse_text(data)
    raise UnsupportedFileType(
        f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def parse_pdf(data: bytes) -> list[Page]:
    """Extract text page by page. Pages without text (e.g. scans) are skipped."""
    import pymupdf # PyMuPDF; imported lazily so text-only usage does not need it

    pages: list[Page] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(Page(number=number, text=text))
    return pages


def parse_text(data: bytes) -> list[Page]:
    """Plain text has no pages, so the whole file is page 1."""
    text = data.decode("utf-8-sig", errors="replace").strip()
    return [Page(number=1, text=text)] if text else []
