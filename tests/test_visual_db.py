"""Tests for the ZapViz visual SQLite store."""

from __future__ import annotations

import unittest
from pathlib import Path

from visual_db import VisualDatabase


class VisualDatabaseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = Path.cwd() / ".test_tmp"
        self.tmp_root.mkdir(exist_ok=True)

    def tearDown(self) -> None:
        for path in self.tmp_root.glob("*"):
            if path.is_file():
                path.unlink()

    def db_path(self, name: str) -> Path:
        path = self.tmp_root / name
        candidates = (path, path.with_name(f"{path.name}-shm"), path.with_name(f"{path.name}-wal"))
        for candidate in candidates:
            if candidate.exists():
                candidate.unlink()
        return path

    def test_create_zap_event_is_idempotent(self) -> None:
        db = VisualDatabase(self.db_path("idempotent.sqlite"))
        db.init()

        first, first_created = db.create_zap_event(
            payment_hash="hash-1",
            sats=100,
            memo="neon tiger",
        )
        second, second_created = db.create_zap_event(
            payment_hash="hash-1",
            sats=100,
            memo="neon tiger",
        )

        self.assertTrue(first_created)
        self.assertFalse(second_created)
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(second["status"], "PENDING")

    def test_claim_next_zap_event_marks_processing(self) -> None:
        db = VisualDatabase(self.db_path("claim.sqlite"))
        db.init()
        db.create_zap_event(payment_hash="hash-1", sats=100, memo="neon tiger")

        event = db.claim_next_zap_event()

        self.assertIsNotNone(event)
        self.assertEqual(event["status"], "PROCESSING")
        self.assertIsNone(db.claim_next_zap_event())

    def test_count_zap_events_by_status(self) -> None:
        db = VisualDatabase(self.db_path("counts.sqlite"))
        db.init()
        db.create_zap_event(payment_hash="hash-1", sats=100, memo="neon tiger")
        event, _ = db.create_zap_event(payment_hash="hash-2", sats=200, memo="laser owl")
        db.update_zap_event(event["id"], status="FAILED", reason="test")

        counts = db.count_zap_events_by_status()

        self.assertEqual(counts["PENDING"], 1)
        self.assertEqual(counts["FAILED"], 1)
        self.assertEqual(counts["STREAMING"], 0)


if __name__ == "__main__":
    unittest.main()
