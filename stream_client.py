"""Client adapter for the current ZapViz StreamDiffusion HTTP API."""

from __future__ import annotations

import base64
from typing import Any

import httpx


class StreamClient:
    """HTTP adapter for stream backends that expose the ZapViz stream API."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    async def status(self, timeout: float = 3) -> dict[str, Any]:
        """Return stream backend status."""
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{self.base_url}/api/status")
            response.raise_for_status()
            return response.json()

    async def set_prompt(self, prompt: str, timeout: float = 5) -> None:
        """Set the active stream prompt."""
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(f"{self.base_url}/api/prompt", json={"prompt": prompt})
            response.raise_for_status()

    async def set_image(self, image_bytes: bytes, timeout: float = 15) -> None:
        """Set the active stream seed image."""
        image_base64 = base64.b64encode(image_bytes).decode("ascii")
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/image",
                json={"image_base64": image_base64},
            )
            response.raise_for_status()

    async def set_feedback(self, strength: float, timeout: float = 5) -> None:
        """Set stream feedback strength."""
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/feedback",
                json={"strength": strength},
            )
            response.raise_for_status()

    async def set_noise(self, strength: float, timeout: float = 5) -> None:
        """Set stream noise strength."""
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(f"{self.base_url}/api/noise", json={"strength": strength})
            response.raise_for_status()
