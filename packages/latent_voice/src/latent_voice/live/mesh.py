"""Lightweight Python bridge to the local adr-mesh SQLite database.

Joins ``~/.agent-mesh/agent-mesh.db`` (or ``MESH_DIR``) as a ``kind="voice"``
node so other agents on the mesh can discover and message Latent Voice, and
Latent Voice / the user can list peers and send messages back.

Zero external dependencies (uses Python stdlib ``sqlite3`` in WAL mode).
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def default_mesh_db_path() -> Path:
    base = os.environ.get("MESH_DIR")
    if base:
        return Path(base) / "agent-mesh.db"
    return Path.home() / ".agent-mesh" / "agent-mesh.db"


class MeshBridge:
    """Participate in the local adr-mesh SQLite message bus."""

    def __init__(
        self,
        *,
        name: str = "latent-voice",
        kind: str = "voice",
        cwd: str | None = None,
        db_path: Path | None = None,
        on_message: Callable[[dict[str, Any]], None] | None = None,
        poll_interval_s: float = 1.5,
        heartbeat_interval_s: float = 30.0,
    ) -> None:
        self.name = name
        self.kind = kind
        self.cwd = cwd or os.getcwd()
        self.db_path = db_path or default_mesh_db_path()
        self.session_id = str(uuid.uuid4())
        self._on_message = on_message
        self._poll_interval_s = poll_interval_s
        self._heartbeat_interval_s = heartbeat_interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False
        self._last_error: str | None = None

    @property
    def connected(self) -> bool:
        return self._connected

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def start(self) -> bool:
        """Register session in the local mesh DB and start heartbeat/inbox thread."""
        if not self.db_path.exists():
            self._last_error = f"mesh db not found: {self.db_path}"
            return False
        try:
            with self._connect() as conn:
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(agent_sessions)").fetchall()}
                if "kind" in cols:
                    conn.execute(
                        """
                        INSERT INTO agent_sessions (session_id, cwd, repo, status, last_heartbeat, kind)
                        VALUES (?, ?, ?, 'active', ?, ?)
                        ON CONFLICT(session_id) DO UPDATE SET
                            status='active', last_heartbeat=excluded.last_heartbeat,
                            repo=excluded.repo, cwd=excluded.cwd, kind=excluded.kind
                        """,
                        (self.session_id, self.cwd, self.name, _iso_now(), self.kind),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO agent_sessions (session_id, cwd, repo, status, last_heartbeat)
                        VALUES (?, ?, ?, 'active', ?)
                        ON CONFLICT(session_id) DO UPDATE SET
                            status='active', last_heartbeat=excluded.last_heartbeat
                        """,
                        (self.session_id, self.cwd, self.name, _iso_now()),
                    )
                conn.commit()
            self._connected = True
            self._last_error = None
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="latent-voice-mesh")
            self._thread.start()
            return True
        except Exception as exc:
            self._last_error = str(exc)
            self._connected = False
            return False

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._connected and self.db_path.exists():
            try:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE agent_sessions SET status = 'stopped' WHERE session_id = ?",
                        (self.session_id,),
                    )
                    conn.commit()
            except Exception:
                pass
        self._connected = False

    def _loop(self) -> None:
        last_hb = time.monotonic()
        while not self._stop.wait(self._poll_interval_s):
            now = time.monotonic()
            if now - last_hb >= self._heartbeat_interval_s:
                self._heartbeat()
                last_hb = now
            self.poll_inbox()

    def _heartbeat(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE agent_sessions SET last_heartbeat = ?, status = 'active' WHERE session_id = ?",
                    (_iso_now(), self.session_id),
                )
                conn.commit()
        except Exception as exc:
            self._last_error = str(exc)

    def list_agents(self, status: str = "active") -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        try:
            with self._connect() as conn:
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(agent_sessions)").fetchall()}
                kind_expr = "kind" if "kind" in cols else "'agent' AS kind"
                if status == "all":
                    rows = conn.execute(
                        f"SELECT session_id, cwd, repo, status, last_heartbeat, {kind_expr} "
                        "FROM agent_sessions WHERE session_id NOT LIKE 'remote:%' ORDER BY last_heartbeat DESC"
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"SELECT session_id, cwd, repo, status, last_heartbeat, {kind_expr} "
                        "FROM agent_sessions WHERE status = ? AND session_id NOT LIKE 'remote:%' "
                        "ORDER BY last_heartbeat DESC",
                        (status,),
                    ).fetchall()
                return [
                    {
                        "session_id": r["session_id"],
                        "repo": r["repo"],
                        "kind": r["kind"],
                        "cwd": r["cwd"],
                        "status": r["status"],
                        "last_heartbeat": r["last_heartbeat"],
                        "is_self": r["session_id"] == self.session_id,
                    }
                    for r in rows
                ]
        except Exception as exc:
            self._last_error = str(exc)
            return []

    def send(
        self,
        *,
        to: str,
        content: str,
        priority: str = "normal",
        original_message_id: int | None = None,
    ) -> dict[str, Any]:
        """Send a mesh message by exact session_id, session_id prefix, or repo name."""
        if not self._connected:
            return {"error": "mesh not connected"}
        text = content.strip()
        if not text:
            return {"error": "empty content"}
        if priority not in ("low", "normal", "high", "urgent"):
            priority = "normal"

        peers = [p for p in self.list_agents("active") if not p["is_self"]]
        target = None
        for p in peers:
            if p["session_id"] == to or p["session_id"].startswith(to):
                target = p
                break
        if target is None:
            by_repo = [p for p in peers if p["repo"].lower() == to.lower()]
            if len(by_repo) == 1:
                target = by_repo[0]
            elif len(by_repo) > 1:
                return {
                    "error": f"multiple active peers for '{to}'; specify session_id prefix",
                    "candidates": [p["session_id"][:8] for p in by_repo],
                }
        if target is None:
            return {"error": f"no active peer matching '{to}'"}

        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO agent_messages (
                        sender_session_id, recipient_session_id, content,
                        original_message_id, priority, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.session_id,
                        target["session_id"],
                        text,
                        original_message_id,
                        priority,
                        _iso_now(),
                    ),
                )
                conn.commit()
                return {
                    "message_id": int(cur.lastrowid),
                    "recipient_session_id": target["session_id"],
                    "recipient_repo": target["repo"],
                }
        except Exception as exc:
            self._last_error = str(exc)
            return {"error": str(exc)}

    def poll_inbox(self) -> list[dict[str, Any]]:
        """Read and mark-read any unread messages addressed to this session."""
        if not self._connected:
            return []
        msgs: list[dict[str, Any]] = []
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT m.message_id, m.sender_session_id, m.content, m.priority,
                           m.created_at, s.repo AS sender_repo
                    FROM agent_messages m
                    LEFT JOIN agent_sessions s ON s.session_id = m.sender_session_id
                    WHERE m.recipient_session_id = ? AND m.read = 0
                    ORDER BY m.message_id ASC
                    LIMIT 10
                    """,
                    (self.session_id,),
                ).fetchall()
                if rows:
                    now = _iso_now()
                    ids = [r["message_id"] for r in rows]
                    conn.executemany(
                        "UPDATE agent_messages SET read = 1, read_at = ? WHERE message_id = ?",
                        [(now, mid) for mid in ids],
                    )
                    conn.commit()
                    for r in rows:
                        msg = {
                            "message_id": int(r["message_id"]),
                            "sender_session_id": r["sender_session_id"],
                            "sender_repo": r["sender_repo"] or "unknown",
                            "content": r["content"],
                            "priority": r["priority"],
                            "created_at": r["created_at"],
                        }
                        msgs.append(msg)
                        if self._on_message is not None:
                            try:
                                self._on_message(msg)
                            except Exception:
                                pass
        except Exception as exc:
            self._last_error = str(exc)
        return msgs

    def get_status(self) -> dict[str, Any]:
        peers = self.list_agents("active") if self._connected else []
        return {
            "connected": self._connected,
            "session_id": self.session_id,
            "name": self.name,
            "kind": self.kind,
            "db_path": str(self.db_path),
            "peer_count": sum(1 for p in peers if not p["is_self"]),
            "peers": peers,
            "last_error": self._last_error,
        }
