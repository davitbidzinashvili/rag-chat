# RAG Chat: talk to your documents

Upload PDF / TXT / MD files and ask questions about them in Georgian or English.
Every answer comes **only from your documents** and cites the **file and page** it used.
It runs on the **free tier of Google Gemini**, for both the chat model and the embeddings.

> **ქართულად:** ატვირთე PDF ან ტექსტური ფაილი და დაუსვი კითხვები. პასუხი მხოლოდ შენი დოკუმენტებიდან მოდის და მითითებულია ფაილი და გვერდი. პროექტი Google Gemini-ის უფასო API-ზე მუშაობს.

![Screenshot](docs/screenshot.png)

## Features

- **Retrieval-augmented answers with citations**: `[1]`, `[2]` in the answer are clickable and highlight the source passage.
- **Multilingual**: Georgian and English documents and questions. The answer is in the language of the question.
- **Streaming**: the answer appears word by word (Server-Sent Events).
- **Search scope**: tick or untick documents to limit which files are searched.
- **Honest "I don't know"**: if the documents do not contain the answer, the model says so instead of guessing.
- **Prompt-injection aware**: document text is treated as data, never as instructions.
- **Free to run**: Gemini free tier, plus an optional fully local embedding mode.
- **81 offline tests**: fake Gemini clients, so the tests and CI need no API key.

## How it works

```
                    INDEXING                                     ANSWERING
 upload ─► parser ─► chunker ─► embedder ─► ChromaDB     question ─► embedder ─► ChromaDB search (top-k)
          (pages)   (~700 chars,  (Gemini                                              │
                     overlap,     RETRIEVAL_DOCUMENT)                                  ▼
                     per page)                                  Gemini LLM ◄── numbered passages + rules
                                                                    │
                                                                    ▼
                                                        answer [1][2] + sources (file, page)
```

| Module | Job |
|---|---|
| `app/services/parser.py` | PDF (PyMuPDF) / TXT / MD → list of pages, real page numbers kept |
| `app/services/chunker.py` | Recursive splitter (paragraph → line → sentence → word) with overlap; chunks never cross pages, so citations stay exact |
| `app/services/embedder.py` | `GeminiEmbedder` (default) or `LocalEmbedder` (sentence-transformers); same interface |
| `app/services/vector_store.py` | ChromaDB with cosine distance, one collection per embedding model |
| `app/services/llm.py` | RAG prompt + Gemini call, normal and streaming |
| `app/services/gemini.py` | Shared Gemini client, retries with backoff on 429/503, readable error messages |
| `app/api/` | FastAPI routes: HTTP concerns only (validation, status codes) |
| `static/index.html` | Single-file UI, vanilla JS, no build step |

## Quick start

You need **Python 3.11+** and a free **Gemini API key** from <https://aistudio.google.com/apikey>.

**Windows (PowerShell)**

```powershell
git clone <this-repo-url>
cd rag-chat
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then open .env and paste your GEMINI_API_KEY
uvicorn app.main:app --reload
```

**macOS / Linux**

```bash
git clone <this-repo-url>
cd rag-chat
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then open .env and paste your GEMINI_API_KEY
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000> for the chat, or <http://127.0.0.1:8000/docs> for the Swagger API docs.

**Docker**

```bash
cp .env.example .env        # add your key
docker compose up --build
```

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Free key from Google AI Studio |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Chat model |
| `EMBEDDING_PROVIDER` | `gemini` | `gemini` (API) or `local` (sentence-transformers on CPU) |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model (for local: `intfloat/multilingual-e5-base`) |
| `EMBEDDING_DIM` | `768` | Gemini vector size: 768 / 1536 / 3072 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `100` | Chunk length and overlap in characters |
| `TOP_K` | `5` | Passages sent to the model per question |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |

**Fully local embeddings (optional):** `pip install -r requirements-local.txt`, then set
`EMBEDDING_PROVIDER=local` and `EMBEDDING_MODEL=intfloat/multilingual-e5-base`.
This installs torch and downloads about 1 GB on first use. Documents uploaded with one embedding model are not visible to another. Each model has its own collection, so re-upload after switching.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/documents` | Upload a file (multipart field `file`) → `{document_id, filename, chunk_count}` |
| `GET` | `/documents` | List uploaded documents |
| `DELETE` | `/documents/{id}` | Delete a document and its chunks |
| `POST` | `/chat` | `{question, document_ids?}` → `{answer, sources[{filename, page, snippet, score}]}` |
| `POST` | `/chat/stream` | Same, as SSE events: `sources`, then `token`…, then `done` (or `error`) |
| `GET` | `/health` | Liveness check |

Errors are explicit: `400` unsupported file, `413` too large, `422` unreadable or no text, `503` API key missing, `502` Gemini call failed (message says why, e.g. rate limit).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

All tests run offline with fake Gemini clients. GitHub Actions runs them on every push.
`python -m pytest -m slow` additionally runs one test with the real local e5 model (needs `requirements-local.txt`).

## Design decisions

- **Own chunker instead of LangChain**: about 60 lines with no heavy dependency, and every line can be explained. The separator stays attached to each piece, so no text is lost.
- **Chunks never cross page boundaries**: page citations are always exact.
- **Document vs. query embeddings**: Gemini `task_type` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) or E5 prefixes (`passage:` / `query:`). This noticeably improves retrieval.
- **Normalized vectors + cosine space**: cosine similarity equals the dot product, and the score shown in sources is easy to read.
- **Sources come from retrieval, not from the model**: the model cannot invent a citation that does not exist. The UI only turns `[n]` into a link when source *n* exists.
- **No retrieval hits means no LLM call**: this saves quota and prevents invented answers.
- **Retries with exponential backoff**: free-tier keys hit 429 / 503 sometimes. The app waits and retries instead of failing.
- **Dependency injection everywhere**: the embedder, store and LLM accept fake clients, and FastAPI `Depends` lets tests swap them.
- **Plain `def` endpoints**: parsing and embedding block, so FastAPI runs them in a thread pool and other requests are not frozen.

## Known limitations

- Scanned (image-only) PDFs have no text layer and need OCR, which is not implemented.
- PDFs that use legacy non-Unicode Georgian fonts (e.g. AcadNusx) extract as unreadable Latin text.
- Single-user: no authentication, and all users share one document store.
- Gemini free tier has rate limits. Very large documents may take a while to embed.
- `list_documents` scans all chunk metadata, which is fine for a demo-sized store.

## Ideas for improvement

Reranking, hybrid (BM25 + vector) search, conversation memory, OCR for scanned PDFs, pgvector for production, a small retrieval evaluation set, authentication and per-user document spaces.
