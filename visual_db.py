"""SQLite audit store for ZapViz visual events and media jobs."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


ZAP_STATUSES = {"PENDING", "PROCESSING", "STREAMING", "COMPLETE", "FAILED"}
JOB_STATUSES = {"PENDING", "PROCESSING", "COMPLETE", "FAILED", "SKIP"}


def _now() -> float:
    return time.time()


def _json(data: dict[str, Any] | None) -> str:
    return json.dumps(data or {}, ensure_ascii=True, separators=(",", ":"))


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    for key in ("request_json", "result_json", "payload_json"):
        if key in data and data[key]:
            try:
                data[key] = json.loads(data[key])
            except json.JSONDecodeError:
                pass
    return data


class VisualDatabase:
    """Small SQLite wrapper for the Visual Server state."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    def connect(self) -> sqlite3.Connection:
        """Open a database connection with row dictionaries enabled."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Open, commit, and close a database connection."""
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init(self) -> None:
        """Create database tables and indexes."""
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS zap_events (
                    id INTEGER PRIMARY KEY,
                    payment_hash TEXT NOT NULL UNIQUE,
                    sats INTEGER NOT NULL,
                    memo TEXT NOT NULL,
                    sender TEXT,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN ('PENDING','PROCESSING','STREAMING','COMPLETE','FAILED')),
                    reason TEXT,
                    transformed_prompt TEXT,
                    seed_asset_id INTEGER,
                    video_asset_id INTEGER,
                    paid_at REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    updated_by TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS assets (
                    id INTEGER PRIMARY KEY,
                    kind TEXT NOT NULL,
                    source TEXT NOT NULL,
                    path TEXT,
                    url TEXT,
                    prompt TEXT,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS media_jobs (
                    id INTEGER PRIMARY KEY,
                    zap_event_id INTEGER NOT NULL REFERENCES zap_events(id),
                    kind TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN ('PENDING','PROCESSING','COMPLETE','FAILED','SKIP')),
                    request_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    result_asset_id INTEGER REFERENCES assets(id),
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS show_events (
                    id INTEGER PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_zap_events_status_created
                    ON zap_events(status, created_at);
                CREATE INDEX IF NOT EXISTS idx_media_jobs_event_kind
                    ON media_jobs(zap_event_id, kind);
                CREATE INDEX IF NOT EXISTS idx_show_events_created
                    ON show_events(created_at);
                """
            )

    def create_zap_event(
        self,
        *,
        payment_hash: str,
        sats: int,
        memo: str,
        paid_at: float | None = None,
        sender: str | None = None,
        source: str = "lnbits",
        updated_by: str = "api:lnbits",
    ) -> tuple[dict[str, Any], bool]:
        """Insert a zap event idempotently and return (row, created)."""
        created_at = _now()
        with self.connection() as conn:
            before = conn.total_changes
            conn.execute(
                """
                INSERT OR IGNORE INTO zap_events (
                    payment_hash, sats, memo, sender, source, status, reason,
                    paid_at, created_at, updated_at, updated_by
                ) VALUES (?, ?, ?, ?, ?, 'PENDING', 'api:queued', ?, ?, ?, ?)
                """,
                (
                    payment_hash,
                    sats,
                    memo,
                    sender,
                    source,
                    paid_at,
                    created_at,
                    created_at,
                    updated_by,
                ),
            )
            created = conn.total_changes > before
            row = conn.execute(
                "SELECT * FROM zap_events WHERE payment_hash = ?",
                (payment_hash,),
            ).fetchone()
        event = _row_to_dict(row)
        if event is None:
            raise RuntimeError("zap event insert failed")
        return event, created

    def claim_next_zap_event(self) -> dict[str, Any] | None:
        """Claim the oldest pending zap event for a single worker."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM zap_events
                WHERE status = 'PENDING'
                ORDER BY created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            now = _now()
            result = conn.execute(
                """
                UPDATE zap_events
                SET status = 'PROCESSING',
                    reason = 'worker:claimed',
                    updated_at = ?,
                    updated_by = 'worker:visual'
                WHERE id = ? AND status = 'PENDING'
                """,
                (now, row["id"]),
            )
            if result.rowcount != 1:
                return None
            claimed = conn.execute(
                "SELECT * FROM zap_events WHERE id = ?",
                (row["id"],),
            ).fetchone()
        return _row_to_dict(claimed)

    def update_zap_event(
        self,
        event_id: int,
        *,
        status: str,
        reason: str,
        transformed_prompt: str | None = None,
        seed_asset_id: int | None = None,
        video_asset_id: int | None = None,
        updated_by: str = "worker:visual",
    ) -> dict[str, Any]:
        """Update a zap event and return the updated row."""
        if status not in ZAP_STATUSES:
            raise ValueError(f"invalid zap status: {status}")
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE zap_events
                SET status = ?,
                    reason = ?,
                    transformed_prompt = COALESCE(?, transformed_prompt),
                    seed_asset_id = COALESCE(?, seed_asset_id),
                    video_asset_id = COALESCE(?, video_asset_id),
                    updated_at = ?,
                    updated_by = ?
                WHERE id = ?
                """,
                (
                    status,
                    reason,
                    transformed_prompt,
                    seed_asset_id,
                    video_asset_id,
                    _now(),
                    updated_by,
                    event_id,
                ),
            )
            row = conn.execute("SELECT * FROM zap_events WHERE id = ?", (event_id,)).fetchone()
        event = _row_to_dict(row)
        if event is None:
            raise RuntimeError(f"zap event not found: {event_id}")
        return event

    def list_zap_events(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent zap events."""
        limit = max(1, min(100, limit))
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM zap_events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) or {} for row in rows]

    def count_zap_events_by_status(self) -> dict[str, int]:
        """Return zap event counts grouped by status."""
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT status, COUNT(*) AS count
                FROM zap_events
                GROUP BY status
                """
            ).fetchall()
        counts = {status: 0 for status in sorted(ZAP_STATUSES)}
        for row in rows:
            counts[str(row["status"])] = int(row["count"])
        return counts

    def create_asset(
        self,
        *,
        kind: str,
        source: str,
        path: str | None = None,
        url: str | None = None,
        prompt: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        """Record an output asset and return its id."""
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO assets (kind, source, path, url, prompt, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (kind, source, path, url, prompt, _json(meta), _now()),
            )
            return int(cur.lastrowid)

    def create_media_job(
        self,
        *,
        zap_event_id: int,
        kind: str,
        provider: str,
        status: str = "PENDING",
        request: dict[str, Any] | None = None,
    ) -> int:
        """Record a media job and return its id."""
        if status not in JOB_STATUSES:
            raise ValueError(f"invalid media job status: {status}")
        now = _now()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO media_jobs (
                    zap_event_id, kind, provider, status, request_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (zap_event_id, kind, provider, status, _json(request), now, now),
            )
            return int(cur.lastrowid)

    def update_media_job(
        self,
        job_id: int,
        *,
        status: str,
        result: dict[str, Any] | None = None,
        result_asset_id: int | None = None,
        error: str | None = None,
    ) -> None:
        """Update a media job."""
        if status not in JOB_STATUSES:
            raise ValueError(f"invalid media job status: {status}")
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE media_jobs
                SET status = ?,
                    result_json = COALESCE(?, result_json),
                    result_asset_id = COALESCE(?, result_asset_id),
                    error = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    _json(result) if result is not None else None,
                    result_asset_id,
                    error,
                    _now(),
                    job_id,
                ),
            )

    def list_media_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent media jobs."""
        limit = max(1, min(100, limit))
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM media_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) or {} for row in rows]

    def append_show_event(self, event_type: str, payload: dict[str, Any]) -> int:
        """Persist a renderer/show event."""
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO show_events (event_type, payload_json, created_at)
                VALUES (?, ?, ?)
                """,
                (event_type, _json(payload), _now()),
            )
            return int(cur.lastrowid)

    def list_show_events(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent renderer/show events."""
        limit = max(1, min(100, limit))
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM show_events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) or {} for row in rows]
