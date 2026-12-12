from __future__ import annotations

import io
import logging
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import embeddings, llm, reranker
from .agents import ResearchResult, run_research
from .retrieval import CorpusFull, Index, RerankUnavailable
from .sample_data import SAMPLE_DOCS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("researchpilot")


@asynccontextmanager
async def lifespan(_app):
    # Load both ONNX models before the first request instead of during it.
    embeddings.warm_up()
    reranker.warm_up()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="ResearchPilot AI",
    description="Autonomous AI research & decision engine — agentic RAG with citation-grounded synthesis.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# Limits for the public demo, which anyone can reach without signing in.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "200000"))
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "200"))

INDEX = Index()
# Oldest results are dropped past MAX_RESULTS so memory stays bounded.
RESULTS: "OrderedDict[str, ResearchResult]" = OrderedDict()

STATIC_DIR = Path(__file__).parent.parent / "frontend"


class IngestTextRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT_CHARS)
    source: str = Field("user-provided-text", max_length=200)


class ResearchRequest(BaseModel):
    question: str = Field(max_length=1000)
    top_k: int = Field(6, ge=1, le=20)
    # Cross-encoder re-ranking for this request; omit for the server default (off).
    rerank: Optional[bool] = None


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok", "llm_mode": "live" if llm.llm_available() else "offline_extractive", **INDEX.stats()}


@app.post("/ingest/text")
def ingest_text(req: IngestTextRequest):
    if not req.text.strip():
        raise HTTPException(400, "text must not be empty")
    return _add(req.text, req.source)


def _add(text: str, source: str) -> dict:
    try:
        doc = INDEX.add_document(text, source)
    except CorpusFull as e:
        raise HTTPException(409, str(e))
    return {"doc_id": doc.id, "source": doc.source, "quality_score": doc.quality_score, **INDEX.stats()}


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    # Starlette has already spooled the upload to a temp file; reading one
    # byte past the limit rejects an oversized one without loading it into memory.
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
    filename = (file.filename or "upload.txt")[:200]
    text = ""
    if filename.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            raise HTTPException(400, f"Failed to parse PDF: {e}")
    else:
        text = content.decode("utf-8", errors="ignore")

    if not text.strip():
        raise HTTPException(400, "No extractable text found in file")
    # A small PDF can still expand to a lot of text.
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(413, f"File contains more than {MAX_TEXT_CHARS:,} characters of text")

    # Embedding is slow and waits on the ingest lock; keep it off the event loop.
    return await run_in_threadpool(_add, text, filename)


@app.post("/sample")
def load_sample():
    """Ingest the built-in demo corpus. Duplicate chunks are dropped, so it is safe to call repeatedly."""
    for d in SAMPLE_DOCS:
        _add(d["text"], d["source"])
    return INDEX.stats()


@app.get("/corpus/stats")
def corpus_stats():
    return INDEX.stats()


@app.post("/research")
def research(req: ResearchRequest):
    if not req.question.strip():
        raise HTTPException(400, "question must not be empty")
    if INDEX.stats()["documents"] == 0:
        raise HTTPException(400, "No documents ingested yet. POST /ingest/text or /ingest/file first.")
    try:
        result = run_research(INDEX, req.question, top_k=req.top_k, rerank=req.rerank)
    except RerankUnavailable as e:
        raise HTTPException(400, str(e))
    RESULTS[result.id] = result
    while len(RESULTS) > MAX_RESULTS:
        RESULTS.popitem(last=False)
    return asdict(result)


@app.get("/research/{result_id}")
def get_research(result_id: str):
    result = RESULTS.get(result_id)
    if not result:
        raise HTTPException(404, "Result not found")
    return asdict(result)


@app.get("/research")
def list_research():
    return [{"id": r.id, "question": r.question, "created_at": r.created_at} for r in RESULTS.values()]


@app.get("/", response_class=HTMLResponse)
def index_page():
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return html_path.read_text()
    return "<h1>ResearchPilot AI</h1><p>Frontend not built. See /docs for API.</p>"
