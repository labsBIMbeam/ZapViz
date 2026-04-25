"""WebSocket event hub for renderer clients."""

from __future__ import annotations

import time
from typing import Any

from fastapi import WebSocket


class RendererHub:
    """Broadcast show events to connected renderer UIs."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a renderer WebSocket."""
        await websocket.accept()
        self._clients.add(websocket)
        await websocket.send_json(
            {
                "type": "renderer_connected",
                "created_at": time.time(),
                "payload": {"clients": self.client_count},
            }
        )

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a renderer WebSocket."""
        self._clients.discard(websocket)

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Broadcast an event and return the sent envelope."""
        envelope = {
            "type": event_type,
            "created_at": time.time(),
            "payload": payload,
        }
        stale: list[WebSocket] = []
        for websocket in list(self._clients):
            try:
                await websocket.send_json(envelope)
            except RuntimeError:
                stale.append(websocket)
        for websocket in stale:
            self.disconnect(websocket)
        return envelope
