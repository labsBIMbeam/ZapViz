"""Visual event orchestrator for ZapViz."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from renderer_events import RendererHub
from visual_db import VisualDatabase


ProcessZap = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class VisualOrchestrator:
    """Queue processor that turns zap events into live visual updates."""

    def __init__(
        self,
        *,
        db: VisualDatabase,
        renderer: RendererHub,
        process_zap: ProcessZap,
        video_backend: str = "none",
        logger: logging.Logger | None = None,
    ) -> None:
        self.db = db
        self.renderer = renderer
        self.process_zap = process_zap
        self.video_backend = video_backend
        self.logger = logger or logging.getLogger(__name__)

    async def enqueue_zap(
        self,
        *,
        payment_hash: str,
        sats: int,
        memo: str,
        paid_at: float | None,
        sender: str | None,
        source: str,
        updated_by: str,
    ) -> tuple[dict[str, Any], bool]:
        """Persist a zap event and notify renderers."""
        event, created = self.db.create_zap_event(
            payment_hash=payment_hash,
            sats=sats,
            memo=memo,
            paid_at=paid_at,
            sender=sender,
            source=source,
            updated_by=updated_by,
        )
        event_type = "zap_queued" if created else "zap_duplicate"
        self.db.append_show_event(event_type, {"event": event})
        await self.renderer.broadcast(event_type, {"event": event})
        return event, created

    async def run(self) -> None:
        """Run the queue worker forever."""
        self.logger.info("[visual] worker started")
        while True:
            event = self.db.claim_next_zap_event()
            if event is None:
                await asyncio.sleep(0.5)
                continue
            await self._process_event(event)

    async def _process_event(self, event: dict[str, Any]) -> None:
        event_id = int(event["id"])
        stream_job_id = self.db.create_media_job(
            zap_event_id=event_id,
            kind="stream_seed",
            provider="current_stream_server",
            status="PROCESSING",
            request={"memo": event["memo"], "sats": event["sats"]},
        )
        await self._emit("zap_processing", {"event": event, "stream_job_id": stream_job_id})

        try:
            result = await self.process_zap({"prompt": event["memo"], "sats": event["sats"]})
            self.db.update_media_job(stream_job_id, status="COMPLETE", result=result)
            updated = self.db.update_zap_event(
                event_id,
                status="STREAMING",
                reason="stream:active",
                transformed_prompt=result.get("prompt"),
            )
            await self._emit("zap_streaming", {"event": updated, "result": result})
            video_job_id = self._create_video_placeholder(updated, result)
            if video_job_id is not None:
                await self._emit("video_job_queued", {"event": updated, "job_id": video_job_id})
        except Exception as exc:
            error = str(exc)
            self.logger.exception("[visual] failed to process zap event %s", event_id)
            self.db.update_media_job(stream_job_id, status="FAILED", error=error)
            updated = self.db.update_zap_event(event_id, status="FAILED", reason=error[:300])
            await self._emit("zap_failed", {"event": updated, "error": error})

    def _create_video_placeholder(
        self,
        event: dict[str, Any],
        result: dict[str, Any],
    ) -> int | None:
        if self.video_backend == "none":
            return None
        return self.db.create_media_job(
            zap_event_id=int(event["id"]),
            kind="video_clip",
            provider=self.video_backend,
            status="PENDING",
            request={
                "raw_prompt": event["memo"],
                "prompt": result.get("prompt"),
                "seed": result.get("seed"),
            },
        )

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self.db.append_show_event(event_type, payload)
        await self.renderer.broadcast(event_type, payload)
