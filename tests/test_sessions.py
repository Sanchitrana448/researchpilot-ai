"""Each visitor gets their own corpus; memory stays bounded however many arrive.

Uses a hash of the words as a stand-in for the embedding model, like
test_limits.py, so it runs without downloading anything.
"""
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import embeddings, main, retrieval, sessions
from app.sessions import COOKIE_NAME, SessionStore


def _fake_vectors(texts):
    out = np.zeros((len(texts), embeddings.DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.lower().split():
            out[row, zlib.crc32(word.encode()) % embeddings.DIM] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(embeddings, "embed_documents", _fake_vectors)
    monkeypatch.setattr(embeddings, "embed_queries", _fake_vectors)
    monkeypatch.setattr(main, "SESSIONS", SessionStore())


def _visitor():
    return TestClient(main.app)


def test_visitors_do_not_see_each_others_uploads():
    alice, bob = _visitor(), _visitor()
    alice.post("/ingest/text", json={"text": "alice private notes about orchids", "source": "alice.txt"})
    assert alice.get("/corpus/stats").json()["documents"] == 1
    assert bob.get("/corpus/stats").json()["documents"] == 0
    assert alice.cookies.get(COOKIE_NAME) != bob.cookies.get(COOKIE_NAME)


def test_a_full_corpus_only_blocks_its_own_visitor(monkeypatch):
    monkeypatch.setattr(retrieval, "MAX_CHUNKS", 1)
    alice, bob = _visitor(), _visitor()
    assert alice.post("/ingest/text", json={"text": "first document"}).status_code == 200
    assert alice.post("/ingest/text", json={"text": "second document"}).status_code == 409
    assert bob.post("/ingest/text", json={"text": "bob still has room"}).status_code == 200


def test_results_are_private_to_their_session():
    alice, bob = _visitor(), _visitor()
    alice.post("/ingest/text", json={"text": "unit testing reduces production defects"})
    result = alice.post("/research", json={"question": "unit testing reduces production defects"}).json()
    assert alice.get(f"/research/{result['id']}").status_code == 200
    assert bob.get(f"/research/{result['id']}").status_code == 404
    assert bob.get("/research").json() == []


def test_sample_works_in_every_session():
    for _ in range(2):
        stats = _visitor().post("/sample").json()
        assert stats["documents"] >= 1 and stats["chunks"] >= 1


def test_health_does_not_create_a_session():
    client = _visitor()
    body = client.get("/health").json()
    assert body["active_sessions"] == 0 and COOKIE_NAME not in client.cookies
    assert body["vector_store"].startswith("qdrant")


def test_least_recently_used_session_is_dropped_past_the_cap():
    store = SessionStore(max_sessions=2)
    first, _, _ = store.get_or_create(None)
    second, _, _ = store.get_or_create(None)
    store.get_or_create(first)  # touch: second is now the oldest
    store.get_or_create(None)
    assert len(store) == 2
    assert store.get_or_create(first)[2] is False
    assert store.get_or_create(second)[2] is True


def test_idle_sessions_expire(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(sessions.time, "monotonic", lambda: clock[0])
    store = SessionStore(idle_seconds=60)
    sid, _, _ = store.get_or_create(None)
    clock[0] += 61
    new_id, _, created = store.get_or_create(sid)
    assert created and new_id != sid


@pytest.mark.parametrize("bad", ["", "short", "x" * 65, "../../etc", "has space in it here"])
def test_malformed_or_unknown_cookie_gets_a_fresh_session(bad):
    store = SessionStore()
    sid, _, created = store.get_or_create(bad)
    assert created and sid != bad


def test_sample_is_all_or_nothing_when_the_corpus_is_nearly_full(monkeypatch):
    from app.sample_data import SAMPLE_DOCS

    monkeypatch.setattr(retrieval, "MAX_CHUNKS", 2)
    client = _visitor()
    r = client.post("/sample")
    assert r.status_code == 409 and "room" in r.json()["detail"]
    assert client.get("/corpus/stats").json()["chunks"] == 0
    assert len(SAMPLE_DOCS) > 2


def test_sample_reload_is_allowed_when_it_adds_nothing_new(monkeypatch):
    client = _visitor()
    first = client.post("/sample").json()
    monkeypatch.setattr(retrieval, "MAX_CHUNKS", first["chunks"])  # now exactly full
    assert client.post("/sample").status_code == 200
