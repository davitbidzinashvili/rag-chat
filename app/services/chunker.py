"""Split page text into overlapping chunks suitable for embedding.

Strategy (a small, dependency-free version of a recursive splitter):
1. Split the text on the biggest natural boundary first (paragraph),
   and only fall back to smaller ones (line, sentence, word, raw cut)
   for pieces that are still too large.
2. Merge the small pieces back together up to `chunk_size` characters.
3. When a new chunk starts, carry over the tail of the previous one
   (the overlap) so an idea cut at a boundary still appears whole
   in at least one chunk.

Chunks never cross page boundaries: this keeps page citations exact.
"""

from dataclasses import dataclass

from app.services.parser import Page

SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int
    index: int  # position of the chunk within the whole document


def _split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """Break text into pieces no longer than chunk_size.

    The separator stays attached to the piece before it, so joining all
    pieces with "" reproduces the original text exactly.
    """
    if len(text) <= chunk_size:
        return [text]
    if not separators:  # no natural boundary left: hard cut
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if len(piece) <= chunk_size:
            pieces.append(piece)
        else:
            pieces.extend(_split(piece, rest, chunk_size))
    return pieces


def _merge(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack pieces into chunks, carrying `overlap` chars forward."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for piece in pieces:
        if current and current_len + len(piece) > chunk_size:
            chunks.append("".join(current))
            # keep only the tail that fits in the overlap budget
            while current and (
                current_len > overlap or current_len + len(piece) > chunk_size
            ):
                current_len -= len(current[0])
                current.pop(0)
        current.append(piece)
        current_len += len(piece)
    if current:
        chunks.append("".join(current))
    return chunks


def split_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Split one text into overlapping chunks of at most `chunk_size` chars."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    pieces = _split(text, SEPARATORS, chunk_size)
    chunks = (c.strip() for c in _merge(pieces, chunk_size, overlap))
    return [c for c in chunks if c]


def chunk_pages(
    pages: list[Page], chunk_size: int = 700, overlap: int = 100
) -> list[Chunk]:
    """Chunk every page and tag each chunk with its page number."""
    result: list[Chunk] = []
    for page in pages:
        for text in split_text(page.text, chunk_size, overlap):
            result.append(Chunk(text=text, page=page.number, index=len(result)))
    return result
