"""
One corpus per visitor.

The demo is public, so a single shared index meant every visitor saw every
other visitor's uploads, and once it hit its chunk cap nobody could add
anything until a restart. Each session now gets its own Index and result
history, keyed by an opaque cookie. The embedding model stays shared (it is
cached at module level), so a session costs only its vectors and text.

Memory stays bounded: at most MAX_SESSIONS live at once, the least recently
used is dropped first, and sessions idle for SESSION_IDLE_SECONDS are
dropped on the next request. With the default 500 chunks per session that is
roughly 30 x 1.5 MB on top of the ~360 MB the models take on Render.
"""
from __future__ import annotations

import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from .retrieval import Index

MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "30"))
SESSION_IDLE_SECONDS = int(os.getenv("SESSION_IDLE_SECONDS", "3600"))
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "50"))
COOKIE_NAME = "rp_session"
_VALID_ID = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


@dataclass
class Session:
    index: Index = field(default_factory=Index)
    # Oldest results are dropped past MAX_RESULTS.
    results: "OrderedDict[str, object]" = field(default_factory=OrderedDict)
    last_seen: float = field(default_factory=time.monotonic)

    def add_result(self, result) -> None:
        self.results[result.id] = result
        while len(self.results) > MAX_RESULTS:
            self.results.popitem(last=False)


class SessionStore:
    def __init__(self, max_sessions: int = MAX_SESSIONS, idle_seconds: int = SESSION_IDLE_SECONDS):
        self.max_sessions = max_sessions
        self.idle_seconds = idle_seconds
        self._sessions: "OrderedDict[str, Session]" = OrderedDict()
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str | None) -> tuple[str, Session, bool]:
        """Return (id, session, created). Unknown, expired or malformed ids get a fresh session."""
        now = time.monotonic()
        with self._lock:
            self._drop_idle(now)
            if session_id and _VALID_ID.match(session_id) and session_id in self._sessions:
                session = self._sessions[session_id]
                self._sessions.move_to_end(session_id)
                session.last_seen = now
                return session_id, session, False
            new_id = secrets.token_urlsafe(18)
            session = Session(last_seen=now)
            self._sessions[new_id] = session
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return new_id, session, True

    def _drop_idle(self, now: float) -> None:
        for sid in [s for s, sess in self._sessions.items() if now - sess.last_seen > self.idle_seconds]:
            del self._sessions[sid]

    def __len__(self) -> int:
        return len(self._sessions)
