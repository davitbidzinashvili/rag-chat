"""Pydantic models: the shape of every request and response body.

FastAPI uses them three ways: validate incoming JSON (bad input -> automatic
422), filter outgoing JSON (only these fields leave the server), and generate
the Swagger documentation at /docs.
"""

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(
        default=None, description="Search only these documents. Omit to search all."
    )


class SourceOut(BaseModel):
    filename: str
    page: int
    snippet: str
    score: float = Field(description="Cosine similarity, higher is more relevant")


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceOut]


class DocumentOut(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
