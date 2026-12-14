"""Application entry point: creates the FastAPI app and wires the routers.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs   (Swagger UI, generated automatically)
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api import chat, documents

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Chat API",
        description="Upload PDF/TXT documents and ask questions about them. "
        "Answers come from Google Gemini and cite the file and page they came from.",
        version="1.0.0",
    )
    app.include_router(documents.router)
    app.include_router(chat.router)

    @app.get("/health", tags=["system"])
    def health() -> dict:
        return {"status": "ok"}

    # mounted LAST: API routes above take priority, everything else is the web page
    if (STATIC_DIR / "index.html").exists():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


app = create_app()
