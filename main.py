"""ZapViz — Lightning-powered AI art dashboard."""

import asyncio
import base64
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from config import settings
from state import Prompt, app_state

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("zapviz")

# Directory for generated images
IMAGES_DIR = Path(__file__).parent / "static" / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start background queue processor on startup."""
    task = asyncio.create_task(queue_processor())
    log.info(f"ZapViz running on :{settings.port} — StreamDiffusion: {settings.stream_url}")
    yield
    task.cancel()


app = FastAPI(title="ZapViz", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


# --- Auth ---


def check_auth(x_auth: str | None):
    """Verify host authentication header."""
    if not x_auth or x_auth != settings.host_secret:
        raise HTTPException(status_code=403, detail="Unauthorized")


# --- Routes ---


@app.get("/")
async def index():
    """Serve dashboard."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/status")
async def get_status():
    """Return current state, queue, styles, and stats."""
    current = None
    if app_state.current:
        elapsed = time.time() - (app_state.current_start or time.time())
        current = {
            "text": app_state.current.text,
            "sats": app_state.current.sats,
            "elapsed": round(elapsed),
            "duration": settings.display_duration,
        }

    total = app_state.stats_total_sats
    zaps = app_state.stats_total_zaps

    return {
        "state": app_state.state,
        "style": app_state.style,
        "styles": settings.styles,
        "current": current,
        "queue": [{"text": p.text, "sats": p.sats} for p in app_state.queue],
        "stats": {
            "total_sats": total,
            "total_zaps": zaps,
            "avg_sats": round(total / zaps) if zaps > 0 else 0,
        },
    }


@app.get("/api/preview")
async def get_preview():
    """Return latest preview image URL."""
    return {"url": app_state.preview_url}


@app.get("/api/image/{filename}")
async def get_image(filename: str):
    """Serve a generated image."""
    path = IMAGES_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/prompt")
async def submit_prompt(request: Request):
    """Submit a prompt directly (demo mode, no payment required)."""
    data = await request.json()
    text = data.get("prompt", "").strip()

    if not text:
        return JSONResponse({"status": "error", "reason": "empty prompt"}, status_code=400)

    if len(text) > 150:
        text = text[:150]

    prompt = Prompt(
        text=text,
        sats=0,
        payment_hash=f"demo-{int(time.time())}",
        timestamp=time.time(),
    )
    app_state.queue.append(prompt)
    app_state.stats_total_zaps += 1

    log.info(f"Demo prompt: '{text}' — position {len(app_state.queue)}")
    return {"status": "queued", "position": len(app_state.queue)}


@app.post("/api/paid")
async def webhook_paid(request: Request):
    """Handle LNbits payment webhook."""
    data = await request.json()

    memo = data.get("memo", "").strip()
    amount = data.get("amount", 0)
    payment_hash = data.get("payment_hash", "")

    # LNbits sends amount in msats
    sats = amount // 1000 if amount > 1000 else amount

    if sats < settings.min_sats:
        log.warning(f"Payment too small: {sats} sats (min: {settings.min_sats})")
        return JSONResponse(
            {"status": "rejected", "reason": "below minimum"},
            status_code=400,
        )

    if not memo:
        memo = "random art"

    if len(memo) > 150:
        memo = memo[:150]

    prompt = Prompt(
        text=memo,
        sats=sats,
        payment_hash=payment_hash,
        timestamp=time.time(),
    )
    app_state.queue.append(prompt)
    app_state.stats_total_sats += sats
    app_state.stats_total_zaps += 1

    log.info(f"Queued: '{memo}' ({sats} sats) — position {len(app_state.queue)}")
    return {"status": "queued", "position": len(app_state.queue)}


@app.post("/api/skip")
async def skip_current(x_auth: str | None = Header(None)):
    """Skip current prompt (host only)."""
    check_auth(x_auth)
    if app_state.current:
        log.info(f"Skipping: '{app_state.current.text}'")
        app_state.current = None
        app_state.current_start = None
        app_state.state = "idle"
    return {"status": "skipped"}


@app.post("/api/clear")
async def clear_queue(x_auth: str | None = Header(None)):
    """Clear the prompt queue (host only)."""
    check_auth(x_auth)
    count = len(app_state.queue)
    app_state.queue.clear()
    log.info(f"Queue cleared ({count} prompts removed)")
    return {"status": "cleared", "removed": count}


@app.post("/api/style")
async def set_style(request: Request, x_auth: str | None = Header(None)):
    """Set active style preset (host only)."""
    check_auth(x_auth)
    data = await request.json()
    style = data.get("style", "bitcoin")
    if style not in settings.styles:
        raise HTTPException(status_code=400, detail=f"Unknown style: {style}")
    app_state.style = style
    log.info(f"Style: {style}")
    return {"status": "ok", "style": style}


# --- StreamDiffusion Integration ---

# Style prefix templates — prepended to user prompt
STYLE_PREFIXES: dict[str, str] = {
    "bitcoin": "bitcoin orange cyberpunk, ",
    "arc2": "brutalist architecture, concrete, ",
    "neon": "neon lights, glowing, synthwave, ",
    "brutalist": "brutalist concrete structure, raw, ",
}


async def generate_image(prompt_text: str, style: str) -> str | None:
    """Send prompt to StreamDiffusion and save the returned image."""
    prefix = STYLE_PREFIXES.get(style, "")
    full_prompt = prefix + prompt_text

    url = f"{settings.stream_url}/api/predict"
    log.info(f"StreamDiffusion: '{full_prompt}'")

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, json={"prompt": full_prompt})
            if response.status_code != 200:
                log.error(f"StreamDiffusion {response.status_code}: {response.text[:200]}")
                return None

            data = response.json()
            b64 = data.get("base64_image", "")
            if not b64:
                return None

            # Save to disk
            filename = f"{int(time.time() * 1000)}.jpg"
            img_path = IMAGES_DIR / filename
            img_path.write_bytes(base64.b64decode(b64))

            image_url = f"/api/image/{filename}"
            log.info(f"Image saved: {filename}")
            return image_url

    except Exception as e:
        log.error(f"StreamDiffusion error: {e}")
        return None


async def stream_loop(prompt_text: str, style: str):
    """Continuously generate new frames while prompt is active."""
    while app_state.current and app_state.current.text == prompt_text:
        url = await generate_image(prompt_text, style)
        if url:
            app_state.preview_url = url
        await asyncio.sleep(settings.stream_interval)


# --- Background Loop ---


async def queue_processor():
    """Background loop: process queue and manage display timing."""
    stream_task: asyncio.Task | None = None

    while True:
        try:
            # Pick next prompt from queue
            if app_state.state == "idle" and app_state.queue:
                prompt = app_state.queue.pop(0)
                app_state.current = prompt
                app_state.current_start = time.time()
                app_state.state = "generating"

                log.info(f"Processing: '{prompt.text}'")

                # Generate first image
                url = await generate_image(prompt.text, app_state.style)
                if url:
                    app_state.preview_url = url
                app_state.state = "streaming"

                # Start continuous stream loop in background
                stream_task = asyncio.create_task(
                    stream_loop(prompt.text, app_state.style)
                )

            # Expire current prompt after display_duration
            if app_state.current and app_state.current_start:
                elapsed = time.time() - app_state.current_start
                if elapsed >= settings.display_duration:
                    log.info(f"Expired: '{app_state.current.text}'")
                    app_state.current = None
                    app_state.current_start = None
                    app_state.preview_url = None
                    app_state.state = "idle"
                    if stream_task:
                        stream_task.cancel()
                        stream_task = None

        except asyncio.CancelledError:
            if stream_task:
                stream_task.cancel()
            break
        except Exception as e:
            log.error(f"Queue processor error: {e}")

        await asyncio.sleep(1)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=settings.port)
