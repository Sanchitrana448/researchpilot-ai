"""Limits and failure handling for the public demo.

These tests swap the embedding model for a deterministic hash of the words,
so they check the bookkeeping around retrieval, not retrieval quality, and
run without downloading any model.
"""
import sys
import threading
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import embeddings, llm, main
from app.agents import ResearchResult, run_research
from app.retrieval import CorpusFull, Index


def _fake_vectors(texts):
    out = np.zeros((len(texts), embeddings.DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.lower().split():
            out[row, zlib.crc32(word.encode()) % embeddings.DIM] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(embeddings, "embed_documents", _fake_vectors)
    monkeypatch.setattr(embeddings, "embed_queries", _fake_vectors)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "INDEX", Index())
    monkeypatch.setattr(main, "RESULTS", type(main.RESULTS)())
    return TestClient(main.app)


def _doc(n):
    return f"document {n} " + " ".join(f"term{n}x{i}" for i in range(30))


def test_concurrent_ingest_keeps_vectors_aligned_with_chunks(monkeypatch):
    # Slow embedding widens the window in which two uploads could interleave.
    def slow(texts):
        time.sleep(0.02)
        return _fake_vectors(texts)

    monkeypatch.setattr(embeddings, "embed_documents", slow)
    idx = Index()
    threads = [threading.Thread(target=idx.add_document, args=(_doc(n), f"d{n}.txt")) for n in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(idx.chunks) == 12
    for position, chunk in enumerate(idx.chunks):
        hits = idx._vectors.search(_fake_vectors([chunk.text])[0], 1, 0.0)
        assert hits[0][0] == position


def test_corpus_cap_rejects_document_and_leaves_index_unchanged():
    idx = Index(max_chunks=2)
    idx.add_document(_doc(1), "a.txt")
    idx.add_document(_doc(2), "b.txt")
    with pytest.raises(CorpusFull):
        idx.add_document(_doc(3), "c.txt")
    assert idx.stats()["documents"] == 2 and idx.stats()["chunks"] == 2


def test_failed_embedding_leaves_index_unchanged(monkeypatch):
    idx = Index()
    idx.add_document(_doc(1), "a.txt")

    def broken(texts):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(embeddings, "embed_documents", broken)
    with pytest.raises(RuntimeError):
        idx.add_document(_doc(2), "b.txt")
    assert idx.stats()["documents"] == 1 and idx.stats()["chunks"] == 1


def test_full_corpus_returns_409(client, monkeypatch):
    monkeypatch.setattr(main, "INDEX", Index(max_chunks=1))
    assert client.post("/ingest/text", json={"text": _doc(1)}).status_code == 200
    r = client.post("/ingest/text", json={"text": _doc(2)})
    assert r.status_code == 409
    assert "full" in r.json()["detail"]


def test_oversized_upload_returns_413(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    r = client.post("/ingest/file", files={"file": ("big.txt", b"word " * 50)})
    assert r.status_code == 413
    assert client.get("/corpus/stats").json()["documents"] == 0


def test_text_that_expands_past_the_limit_returns_413(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_TEXT_CHARS", 100)
    r = client.post("/ingest/file", files={"file": ("long.txt", b"word " * 50)})
    assert r.status_code == 413


def test_overlong_text_and_question_are_rejected(client):
    assert client.post("/ingest/text", json={"text": "x" * (main.MAX_TEXT_CHARS + 1)}).status_code == 422
    client.post("/ingest/text", json={"text": _doc(1)})
    assert client.post("/research", json={"question": "q" * 1001}).status_code == 422


@pytest.mark.parametrize("top_k", [0, -1, 21])
def test_out_of_range_top_k_is_rejected(client, top_k):
    client.post("/ingest/text", json={"text": _doc(1)})
    assert client.post("/research", json={"question": "document", "top_k": top_k}).status_code == 422


def test_stored_results_are_capped_oldest_first(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_RESULTS", 2)
    counter = iter(range(100))

    def stub(index, question, top_k, rerank):
        return ResearchResult(
            id=f"r{next(counter)}", question=question, sub_questions=[], evidence=[], contradictions=[],
            uncertainty_notes=[], answer="", citations=[], metrics={},
        )

    monkeypatch.setattr(main, "run_research", stub)
    client.post("/ingest/text", json={"text": _doc(1)})
    for q in ("one", "two", "three"):
        assert client.post("/research", json={"question": q}).status_code == 200
    assert [r["id"] for r in client.get("/research").json()] == ["r1", "r2"]
    assert client.get("/research/r0").status_code == 404


def test_failed_llm_call_is_reported_not_hidden(monkeypatch):
    def down(*args, **kwargs):
        raise ConnectionError("api unreachable")

    monkeypatch.setattr(llm, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(llm, "_call_openai", down)
    idx = Index()
    idx.add_document("unit testing reduces production defects", "study.txt")
    result = run_research(idx, "unit testing reduces production defects", top_k=3)
    assert result.evidence
    assert result.metrics["llm_mode"] == "fallback_extractive"
    assert any("LLM call failed" in n for n in result.uncertainty_notes)
    assert "LLM call failed" in result.answer


def test_working_llm_is_reported_live(monkeypatch):
    monkeypatch.setattr(llm, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(llm, "_call_openai", lambda *a, **k: "sub question one\nsub question two")
    result = run_research(Index(), "Does anything work?", top_k=3)
    assert result.metrics["llm_mode"] == "live"
    assert not any("LLM call failed" in n for n in result.uncertainty_notes)
