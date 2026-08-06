"""ZapViz — Lightning-powered AI party visuals."""

import asyncio
import base64
import hmac
import io
import json
import logging
import os
import random
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from codex_llm import run_codex
from config import settings
from generators import generate_seed_image
from renderer_events import RendererHub
from visual_db import VisualDatabase
from visual_orchestrator import VisualOrchestrator

logger = logging.getLogger(__name__)

STREAM_URL = settings.stream_url
OLLAMA_URL = settings.ollama_url
OLLAMA_MODEL = settings.ollama_model
TEST_IMAGES_DIR = Path(__file__).parent / "test_images"
GALLERY_DIR = Path(__file__).parent / "gallery"
GALLERY_DIR.mkdir(exist_ok=True)
LOGO_IMAGE = "default.png"  # 600B logo
VISUAL_DB_PATH = Path(settings.visual_db_path)
if not VISUAL_DB_PATH.is_absolute():
    VISUAL_DB_PATH = Path(__file__).parent / VISUAL_DB_PATH
visual_db = VisualDatabase(VISUAL_DB_PATH)
renderer_hub = RendererHub()
visual_orchestrator: VisualOrchestrator | None = None

sd_prompt_prefix = ""  # Manual style prefix, prepended to ALL SD prompts
prompt_drift_enabled = False
prompt_drift_interval = 30  # seconds

DRIFT_PLACES = [
    "rooftop", "beach", "jungle", "warehouse", "castle", "spaceship",
    "underwater cave", "neon alley", "desert", "ice palace", "volcano",
    "cloud city", "temple", "subway", "forest", "stadium", "cathedral",
    "marketplace", "bridge", "garden", "skyscraper", "cave", "island",
]

DRIFT_VIBES = [
    "wild party", "chill sunset", "neon rave", "dark mystery",
    "golden hour", "electric storm", "cosmic dream", "fire dance",
    "laser show", "midnight magic", "psychedelic trip", "bass drop",
    "euphoria", "tropical heat", "crystal glow", "smoke machine",
]

DRIFT_SYSTEM = """Generate a 4-word party visual prompt. Rules:
1. Exactly 4 words
2. One word MUST be a place/location
3. Party/festival/club vibe
4. Output ONLY the 4 words, nothing else
Example: "neon rooftop bass drop", "underwater rave crystal glow", "jungle temple fire dance"
"""


async def prompt_drift_loop():
    """Generate a 4-word party SD prompt via LLM on interval."""
    while True:
        await asyncio.sleep(prompt_drift_interval)
        if not prompt_drift_enabled:
            continue
        # A guest paid for this prompt — let it own the screen for its display slot
        since_zap = time.time() - last_zap_at
        if since_zap < settings.display_duration:
            logger.info("[drift] skipped, zap on screen for %ds more",
                        int(settings.display_duration - since_zap))
            continue
        try:
            place = random.choice(DRIFT_PLACES)
            vibe = random.choice(DRIFT_VIBES)
            seed_text = f"{place} {vibe}"
            result = None
            if settings.prompt_backend == "fal" and settings.fal_api_key:
                try:
                    async with httpx.AsyncClient(timeout=10) as client:
                        r = await client.post(
                            "https://fal.run/openrouter/router",
                            headers={
                                "Authorization": f"Key {settings.fal_api_key}",
                                "Content-Type": "application/json",
                            },
                            json={
                                "model": settings.fal_llm_model,
                                "system_prompt": DRIFT_SYSTEM,
                                "prompt": seed_text,
                                "temperature": 1.0,
                                "max_tokens": 15,
                            },
                        )
                        result = r.json().get("output", "").strip().strip('"\'').split("\n")[0]
                except Exception:
                    pass
            elif settings.prompt_backend == "ollama":
                try:
                    async with httpx.AsyncClient(timeout=10) as client:
                        r = await client.post(
                            f"{settings.ollama_url}/api/generate",
                            json={
                                "model": settings.ollama_model,
                                "prompt": seed_text,
                                "system": DRIFT_SYSTEM,
                                "stream": False,
                                "options": {"temperature": 1.0, "num_predict": 15},
                            },
                        )
                        result = r.json().get("response", "").strip().strip('"\'').split("\n")[0]
                except Exception:
                    pass
            elif settings.prompt_backend == "groq" and settings.groq_api_key:
                try:
                    async with httpx.AsyncClient(timeout=8) as client:
                        r = await client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                            json={
                                "model": settings.groq_model,
                                "messages": [
                                    {"role": "system", "content": DRIFT_SYSTEM},
                                    {"role": "user", "content": seed_text},
                                ],
                                "temperature": 1.0,
                                "max_tokens": 15,
                            },
                        )
                        result = r.json()["choices"][0]["message"]["content"].strip().strip('"\'')
                except Exception:
                    pass

            if not result or len(result.split()) > 6:
                result = f"{place} {vibe.split()[0]} {random.choice(['glow', 'pulse', 'wave', 'heat'])}"

            short = " ".join(result.split()[:5])
            async with httpx.AsyncClient(timeout=5) as client:
                await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": _apply_prefix(short)})
            logger.info("[drift] prompt → '%s'", short)
        except Exception:
            pass


seen_payments: set[str] = set()


async def _check_new_payments() -> None:
    """Fetch recent payments from list API and process any unseen ones."""
    global total_sats, total_zaps
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"{settings.lnbits_url}/api/v1/payments?limit=5",
                headers={"X-Api-Key": settings.lnbits_api_key},
            )
            for p in r.json():
                ph = p.get("payment_hash", "")
                amount = p.get("amount", 0)
                if amount <= 0 or ph in seen_payments:
                    continue
                seen_payments.add(ph)

                memo = p.get("memo", "").strip()
                extra = p.get("extra", {})
                comment = extra.get("comment", "") if isinstance(extra, dict) else ""

                sats = amount // 1000 if amount > 1000 else amount
                prompt_text = comment or memo or "surprise me"
                if len(prompt_text) > 150:
                    prompt_text = prompt_text[:150]
                if sats < settings.min_sats:
                    continue

                total_sats += sats
                total_zaps += 1
                payments.insert(0, {
                    "sats": sats,
                    "prompt": prompt_text,
                    "timestamp": int(time.time()),
                    "payment_hash": ph[:16],
                })
                if len(payments) > 50:
                    payments.pop()

                logger.info("[lnbits] Zap! %d sats — '%s'", sats, prompt_text)
                await zap({"prompt": prompt_text, "sats": sats})
    except Exception as e:
        logger.warning("[lnbits] Payment check failed: %s", e)


async def lnbits_poll_loop():
    """Poll LNbits every 10s for new payments. Simple and reliable."""
    if not settings.lnbits_poll_enabled:
        logger.info("[lnbits] Legacy polling disabled")
        return
    if not settings.lnbits_url or not settings.lnbits_api_key:
        logger.info("[lnbits] No LNbits config, polling disabled")
        return

    # Mark existing payments as seen
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"{settings.lnbits_url}/api/v1/payments?limit=20",
                headers={"X-Api-Key": settings.lnbits_api_key},
            )
            for p in r.json():  # mark all existing as seen
                seen_payments.add(p.get("payment_hash", ""))
        logger.info("[lnbits] Loaded %d existing payments", len(seen_payments))
    except Exception:
        pass

    logger.info("[lnbits] Polling %s every 10s", settings.lnbits_url)
    while True:
        await asyncio.sleep(10)
        await _check_new_payments()


@asynccontextmanager
async def lifespan(app):
    global visual_orchestrator
    visual_db.init()
    visual_orchestrator = VisualOrchestrator(
        db=visual_db,
        renderer=renderer_hub,
        process_zap=zap,
        video_backend=settings.video_backend,
        logger=logger,
    )
    visual_task = asyncio.create_task(visual_orchestrator.run())
    # Auto-start StreamDiffusion container if not running.
    if settings.auto_start_sd:
        asyncio.create_task(_auto_start_sd())
    t1 = asyncio.create_task(lnbits_poll_loop())
    t2 = asyncio.create_task(prompt_drift_loop())
    yield
    for task in (visual_task, t1, t2):
        task.cancel()


async def _auto_start_sd():
    """Start the StreamDiffusion Docker container on app boot if it's not running."""
    try:
        code, state = await _wsl_docker(
            f"inspect -f '{{{{.State.Status}}}}' {DOCKER_CONTAINER}"
        )
        if code == 0 and state == "running":
            logger.info("SD container already running")
            return
        if code == 0:
            # Container exists but stopped — start it
            logger.info("Starting stopped SD container...")
            code, out = await _wsl_docker(f"start {DOCKER_CONTAINER}", timeout=60)
            if code == 0:
                logger.info("SD container started")
            else:
                logger.error("Failed to start SD container: %s", out)
        else:
            # Container doesn't exist — create with default model
            logger.info("SD container not found, creating with default model...")
            code, out = await _wsl_docker(_docker_run_cmd(), timeout=120)
            if code == 0:
                logger.info("SD container created and started")
            else:
                logger.error("Failed to create SD container: %s", out)
    except Exception as e:
        logger.error("Auto-start SD failed: %s", e)


app = FastAPI(title="ZapViz", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/test_images", StaticFiles(directory=str(TEST_IMAGES_DIR)), name="test_images")
app.mount("/gallery", StaticFiles(directory=str(GALLERY_DIR)), name="gallery")

# ─── Gallery state ───
gallery: list[dict] = []  # [{filename, prompt, raw_prompt, sats, timestamp}]
logo_interval = 1260  # seconds (21 min) — matches fullscreen JS LOGO_INTERVAL
logo_duration = 60    # seconds — matches fullscreen JS LOGO_DURATION
last_logo_time = time.time()
logo_active = False
active_gallery_filename: str | None = None

PROMPT_STYLE_FILE = Path(__file__).parent / "prompt_style.txt"
content_filter_enabled = False

PROMPT_BASE = """You are a visual prompt engineer for real-time AI art streaming. Your job:
1. Take the user's raw input and transform it into a vivid scene description
2. Keep it between 15-25 words — focused and clear
3. Always include: subject, composition, lighting, color palette, mood
4. Output ONLY the transformed prompt, nothing else. No explanation, no thinking.
5. Never include text/words/letters/numbers in the scene — only visual elements

Examples:
Input: "bitcoin to the moon" → Output: "golden bitcoin rocket soaring through cosmic nebula, bold orange fire trail, dramatic lighting, digital comic art style"
Input: "my cat" → Output: "majestic cat portrait with vivid amber eyes, smooth fur rendering, warm studio lighting, comic book art style"
Input: "party" → Output: "people dancing under neon lights, electric blue and magenta, dark club background, cinematic comic style"
Input: "nature" → Output: "ancient forest with golden sunbeams through canopy, lush green, misty atmosphere, concept art style"
"""


DEFAULT_STYLE = """Aim for realistic comic art (think graphic novels, concept art):
- Realistic proportions and lighting, but with clean smooth rendering
- Bold vivid colors, strong contrast, clear subjects
- Simple clean backgrounds — avoid busy clutter
- NO fine textures, NO tiny details, NO photographic grain
- Think: movie concept art, high-quality comic book panels, anime film stills"""


def _load_style_rules() -> str:
    """Load editable style rules from text file."""
    try:
        text = PROMPT_STYLE_FILE.read_text(encoding="utf-8").strip()
        return text if text else DEFAULT_STYLE
    except FileNotFoundError:
        return DEFAULT_STYLE


def _get_prompt_system() -> str:
    """Build full system prompt: base + editable style rules + optional filter."""
    parts = [PROMPT_BASE.strip()]
    style = _load_style_rules()
    if style:
        parts.append(f"\nSTYLE RULES:\n{style}")
    if content_filter_enabled:
        parts.append("\nIMPORTANT: Filter out anything inappropriate, harmful, violent, or sexual — replace with something creative and safe.")
    return "\n".join(parts)


async def transform_prompt_fal(raw_prompt: str) -> str | None:
    """Use fal.ai OpenRouter for prompt enhancement. Zero local VRAM."""
    if not settings.fal_api_key:
        return None
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                "https://fal.run/openrouter/router",
                headers={
                    "Authorization": f"Key {settings.fal_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.fal_llm_model,
                    "system_prompt": _get_prompt_system(),
                    "prompt": raw_prompt,
                    "temperature": 0.8,
                    "max_tokens": 80,
                },
            )
            if r.status_code != 200:
                logger.warning("fal.ai LLM returned %s: %s", r.status_code, r.text[:200])
                return None
            result = r.json().get("output", "").strip()
            result = result.strip('"\'').split("\n")[0].strip()
            if result:
                return result
    except Exception as e:
        logger.warning("fal.ai prompt enhancement failed: %s", e)
    return None


async def transform_prompt_ollama(raw_prompt: str) -> str | None:
    """Use Ollama to transform raw user prompt into a visual SD prompt."""
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": raw_prompt,
                    "system": _get_prompt_system(),
                    "stream": False,
                    "options": {"temperature": 0.8, "num_predict": 60},
                },
            )
            result = r.json().get("response", "").strip()
            result = result.strip('"\'').split("\n")[0].strip()
            if result:
                return result
    except Exception as e:
        logger.warning("Ollama prompt enhancement failed: %s", e)
    return None


async def transform_prompt_groq(raw_prompt: str) -> str | None:
    """Use Groq API for fast prompt enhancement with a large model."""
    if not settings.groq_api_key:
        return None
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.groq_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.groq_model,
                    "messages": [
                        {"role": "system", "content": _get_prompt_system()},
                        {"role": "user", "content": raw_prompt},
                    ],
                    "temperature": 0.8,
                    "max_tokens": 80,
                },
            )
            if r.status_code != 200:
                logger.warning("Groq returned %s: %s", r.status_code, r.text[:200])
                return None
            result = r.json()["choices"][0]["message"]["content"].strip()
            result = result.strip('"\'').split("\n")[0].strip()
            if result:
                return result
    except Exception as e:
        logger.warning("Groq prompt enhancement failed: %s", e)
    return None


async def transform_prompt_codex(raw_prompt: str) -> str | None:
    """Use Codex CLI (subscription-covered, no API key) for prompt enhancement."""
    result = await run_codex(
        f"{_get_prompt_system()}\n\nUser prompt: {raw_prompt}",
        codex_cmd=settings.codex_cmd,
        model=settings.codex_model,
        timeout=45,
    )
    if result:
        return result.strip("\"'").split("\n")[0].strip() or None
    return None


async def transform_prompt(raw_prompt: str) -> str:
    """Transform raw prompt using the configured backend. Falls back gracefully."""
    result = None

    if settings.prompt_backend == "fal":
        result = await transform_prompt_fal(raw_prompt)
    elif settings.prompt_backend == "ollama":
        result = await transform_prompt_ollama(raw_prompt)
    elif settings.prompt_backend == "groq":
        result = await transform_prompt_groq(raw_prompt)
    elif settings.prompt_backend == "codex":
        result = await transform_prompt_codex(raw_prompt)
        if result is None:
            result = await transform_prompt_ollama(raw_prompt)
    elif settings.prompt_backend == "none":
        pass

    if result:
        return result

    # Fallback: use raw prompt with a safe suffix
    return f"{raw_prompt}, vivid saturated colors, dramatic lighting, cinematic, masterpiece"


async def save_to_gallery(prompt: str, raw_prompt: str, sats: int = 0):
    """Capture current frame and save to gallery."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{STREAM_URL}/frame")
            if r.status_code == 200:
                ts = int(time.time() * 1000)
                filename = f"{ts}.jpg"
                (GALLERY_DIR / filename).write_bytes(r.content)
                entry = {
                    "filename": filename,
                    "prompt": prompt,
                    "raw_prompt": raw_prompt,
                    "sats": sats,
                    "timestamp": ts,
                }
                gallery.append(entry)
                return entry
    except Exception:
        logger.debug("save_to_gallery failed", exc_info=True)
    return None


def _save_with_metadata(path: Path, img_bytes: bytes, **meta: str | int) -> None:
    """Save image with prompt/metadata embedded in EXIF UserComment and PNG tEXt."""
    from PIL import Image as PILImage
    from PIL.ExifTags import Base as ExifBase

    img = PILImage.open(io.BytesIO(img_bytes))
    exif = img.getexif()
    # Pack all metadata as JSON into EXIF UserComment (tag 0x9286)
    import json
    comment = json.dumps({k: v for k, v in meta.items() if v}, ensure_ascii=False)
    exif[ExifBase.UserComment] = comment
    # Also set ImageDescription for tools that read that
    exif[ExifBase.ImageDescription] = meta.get("prompt", "")
    img.save(path, format="JPEG", quality=92, exif=exif.tobytes())


def _read_metadata(path: Path) -> dict:
    """Read prompt metadata from JPEG EXIF UserComment."""
    import json
    from PIL import Image as PILImage

    try:
        img = PILImage.open(path)
        exif = img.getexif()
        comment = exif.get(0x9286, "")
        if comment and comment.startswith("{"):
            return json.loads(comment)
    except Exception:
        logger.debug("Failed to read metadata from %s", path, exc_info=True)
    return {}


def _simplify_prompt(prompt: str) -> str:
    """Shorten a rich prompt to ~5-8 words for StreamDiffusion. Keep subject + mood."""
    # Drop common filler phrases
    remove = [
        "comic book art style", "comic art style", "cinematic comic style",
        "concept art style", "digital comic art style", "masterpiece",
        "dramatic lighting", "dramatic shadows", "bold", "vivid",
        "detailed", "clean", "smooth", "realistic", "epic",
    ]
    short = prompt
    for r in remove:
        short = short.replace(r, "")
    # Collapse commas and whitespace
    parts = [p.strip() for p in short.split(",") if p.strip()]
    # Take first 3 meaningful parts
    result = ", ".join(parts[:3])
    return result if result else prompt


# Load existing gallery images on startup (read prompt from EXIF metadata)
for f in sorted(GALLERY_DIR.glob("*.jpg")):
    try:
        ts = int("".join(c for c in f.stem if c.isdigit()) or "0")
    except ValueError:
        ts = 0
    meta = _read_metadata(f)
    gallery.append({
        "filename": f.name,
        "prompt": meta.get("prompt", ""),
        "raw_prompt": meta.get("raw_prompt", ""),
        "sats": meta.get("sats", 0),
        "timestamp": ts,
    })

# active_gallery_filename is set by zap/replay, not on startup


# ─── Payments state ───
payments: list[dict] = []  # [{sats, prompt, timestamp, payment_hash}]
total_sats = 0
total_zaps = 0
last_prompt_is_zap = False  # True when prompt change came from a zap, False for replay
last_zap_at = 0.0  # guests paid for their prompt — drift must not talk over it


def _set_active_gallery(filename: str | None) -> None:
    """Track which gallery image is currently the active build in the UI."""
    global active_gallery_filename
    active_gallery_filename = filename


def _get_active_gallery_entry() -> dict | None:
    """Return the active gallery entry, if any."""
    if not active_gallery_filename:
        return None
    return next((g for g in gallery if g["filename"] == active_gallery_filename), None)


# ─── API ───

@app.get("/api/qr")
async def get_qr():
    """Generate QR code for the LNURLp payment link."""
    import qrcode

    lnurl = settings.lnbits_lnurlp or ""
    if not lnurl:
        return {"error": "no LNURL configured"}
    qr = qrcode.make(lnurl, box_size=6, border=2)
    buf = io.BytesIO()
    qr.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


def _apply_prefix(prompt: str) -> str:
    """Prepend the manual SD style prefix to any prompt."""
    if sd_prompt_prefix:
        return f"{sd_prompt_prefix}, {prompt}"
    return prompt


@app.post("/api/sd_prefix")
async def set_sd_prefix(data: dict):
    """Set a manual style prefix for all SD prompts."""
    global sd_prompt_prefix
    sd_prompt_prefix = data.get("prefix", "").strip()
    logger.info("[prefix] SD prompt prefix: '%s'", sd_prompt_prefix)
    return {"status": "ok", "prefix": sd_prompt_prefix}


@app.get("/api/sd_prefix")
async def get_sd_prefix():
    return {"prefix": sd_prompt_prefix}


@app.get("/api/prompt_style")
async def get_prompt_style():
    """Get the current prompt style rules."""
    return {"style": _load_style_rules(), "filter": content_filter_enabled}


@app.post("/api/prompt_style")
async def set_prompt_style(data: dict):
    """Save prompt style rules to file and optionally toggle content filter."""
    global content_filter_enabled
    style = data.get("style", "").strip()
    if style:
        PROMPT_STYLE_FILE.write_text(style, encoding="utf-8")
        logger.info("[style] Updated prompt_style.txt (%d chars)", len(style))
    if "filter" in data:
        content_filter_enabled = bool(data["filter"])
        logger.info("[style] Content filter: %s", content_filter_enabled)
    return {"status": "ok", "filter": content_filter_enabled}


@app.post("/api/paid")
async def webhook_paid(request: Request):
    """Handle LNbits payment webhook. Memo = prompt, amount in msats."""
    global total_sats, total_zaps
    data = await request.json()
    memo = data.get("memo", "").strip()
    amount = data.get("amount", 0)
    payment_hash = data.get("payment_hash", "")

    sats = amount // 1000 if amount > 1000 else amount
    if sats < settings.min_sats:
        logger.warning("[lnbits] Payment too small: %d sats (min %d)", sats, settings.min_sats)
        return {"status": "rejected", "reason": f"below minimum ({settings.min_sats} sats)"}

    if not memo:
        memo = "surprise me"
    if len(memo) > 150:
        memo = memo[:150]

    # Record payment
    total_sats += sats
    total_zaps += 1
    payments.insert(0, {
        "sats": sats,
        "prompt": memo,
        "timestamp": int(time.time()),
        "payment_hash": payment_hash[:16],
    })
    if len(payments) > 50:
        payments.pop()

    logger.info("[lnbits] Zap! %d sats — '%s'", sats, memo)

    # Trigger the zap pipeline
    result = await zap({"prompt": memo, "sats": sats})
    return result


@app.get("/api/payments")
async def get_payments():
    """Payment feed for UI."""
    return {"payments": payments[:20], "total_sats": total_sats, "total_zaps": total_zaps}


def _require_visual_api_auth(authorization: str | None, x_auth: str | None) -> None:
    """Authorize direct Visual API calls from LNbits or trusted operators."""
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_auth:
        token = x_auth.strip()
    if not hmac.compare_digest(token, settings.visual_api_secret):
        raise HTTPException(status_code=403, detail="Unauthorized")


def _coerce_sats(value: object) -> int:
    """Parse sats from API payloads."""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="invalid sats") from exc


@app.post("/api/zaps", status_code=202)
async def create_visual_zap(
    request: Request,
    authorization: str | None = Header(None),
    x_auth: str | None = Header(None),
):
    """Direct API for the LNbits extension: enqueue a paid zap event."""
    _require_visual_api_auth(authorization, x_auth)
    if visual_orchestrator is None:
        raise HTTPException(status_code=503, detail="visual worker not ready")

    data = await request.json()
    payment_hash = str(data.get("payment_hash", "")).strip()
    memo = str(data.get("memo") or data.get("prompt") or "").strip()
    sats = _coerce_sats(data.get("sats", data.get("amount", 0)))
    paid_at = data.get("paid_at")
    sender = data.get("sender")

    if not payment_hash:
        raise HTTPException(status_code=400, detail="payment_hash required")
    if not memo:
        raise HTTPException(status_code=400, detail="memo or prompt required")
    if sats < settings.min_sats:
        raise HTTPException(
            status_code=400,
            detail=f"below minimum ({settings.min_sats} sats)",
        )
    if len(memo) > 150:
        memo = memo[:150]

    event, created = await visual_orchestrator.enqueue_zap(
        payment_hash=payment_hash,
        sats=sats,
        memo=memo,
        paid_at=float(paid_at) if paid_at else time.time(),
        sender=str(sender).strip() if sender else None,
        source="lnbits_extension",
        updated_by="api:lnbits_extension",
    )
    return {
        "status": "queued" if created else "duplicate",
        "event": event,
        "renderer_clients": renderer_hub.client_count,
    }


@app.get("/api/zaps")
async def list_visual_zaps(
    limit: int = 20,
    authorization: str | None = Header(None),
    x_auth: str | None = Header(None),
):
    """List recent persisted zap events."""
    _require_visual_api_auth(authorization, x_auth)
    return {"events": visual_db.list_zap_events(limit)}


@app.get("/api/media_jobs")
async def list_media_jobs(
    limit: int = 20,
    authorization: str | None = Header(None),
    x_auth: str | None = Header(None),
):
    """List recent media jobs."""
    _require_visual_api_auth(authorization, x_auth)
    return {"jobs": visual_db.list_media_jobs(limit)}


@app.get("/api/show/state")
async def show_state():
    """Return renderer-facing show state."""
    return {
        "stream_url": STREAM_URL,
        "video_backend": settings.video_backend,
        "renderer_clients": renderer_hub.client_count,
        "recent_zaps": visual_db.list_zap_events(10),
        "recent_jobs": visual_db.list_media_jobs(10),
        "recent_events": visual_db.list_show_events(10),
    }


@app.get("/api/health")
async def visual_health():
    """Healthcheck for LNbits and operators."""
    stream = await _stream_status(consume_zap_flag=False)
    queue = visual_db.count_zap_events_by_status()
    return {
        "status": "ok",
        "stream_url": STREAM_URL,
        "stream_ready": bool(stream.get("ready")),
        "stream": stream,
        "queue": queue,
        "renderer_clients": renderer_hub.client_count,
        "video_backend": settings.video_backend,
    }


@app.websocket("/ws/show")
async def show_events(websocket: WebSocket):
    """Renderer event stream for live show overlays and future video drops."""
    await renderer_hub.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        renderer_hub.disconnect(websocket)


@app.post("/api/zap")
async def zap(data: dict):
    """Main entry: receive a prompt (from LNbits webhook or UI), transform it, send to stream."""
    global last_prompt_is_zap, last_zap_at
    raw_prompt = data.get("prompt", "").strip()
    sats = data.get("sats", 0)
    if not raw_prompt:
        return {"status": "error", "reason": "no prompt"}
    last_prompt_is_zap = True
    last_zap_at = time.time()

    # Transform with LLM
    prompt = await transform_prompt(raw_prompt)
    logger.info("[zap] '%s' → '%s' (%d sats)", raw_prompt, prompt, sats)

    # Generate seed image via API (or fall back to black base)
    seed_bytes = await generate_seed_image(
        prompt=prompt,
        backend=settings.seed_backend,
        fal_api_key=settings.fal_api_key,
        together_api_key=settings.together_api_key,
        fal_model=settings.fal_model,
        codex_cmd=settings.codex_cmd,
        codex_model=settings.codex_model,
        ollama_url=settings.ollama_url,
        ollama_model=settings.ollama_model,
    )

    seed_source = "api"
    if seed_bytes is None:
        # Fallback: use black base
        img_path = TEST_IMAGES_DIR / "black.png"
        if img_path.exists():
            seed_bytes = img_path.read_bytes()
            seed_source = "black"

    # Save seed image to gallery with prompt metadata
    if seed_bytes and seed_source == "api":
        ts = int(time.time() * 1000)
        filename = f"seed_{ts}.jpg"
        _save_with_metadata(
            GALLERY_DIR / filename, seed_bytes,
            prompt=prompt, raw_prompt=raw_prompt, sats=sats,
        )
        gallery.append({
            "filename": filename,
            "prompt": prompt,
            "raw_prompt": raw_prompt,
            "sats": sats,
            "timestamp": ts,
            "type": "seed",
        })
        _set_active_gallery(filename)

    # Send seed image + prompt to StreamDiffusion
    # Step 1: Load image from API (already done above)
    # Step 2: Send to StreamDiffusion, wait 1s for it to arrive
    # Step 3: Lock-in at feedback=0.1 noise=0 for 2 seconds
    # Step 4: Ramp to feedback=0.6 noise=0.015
    async with httpx.AsyncClient(timeout=15) as client:
        if seed_bytes:
            b64 = base64.b64encode(seed_bytes).decode()
            await client.post(f"{STREAM_URL}/api/image", json={"image_base64": b64})
        short_prompt = _simplify_prompt(prompt)
        await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": _apply_prefix(short_prompt)})
        logger.info("[zap] stream prompt: '%s'", short_prompt)

    async def staged_feedback():
        # Wait 1s for image to arrive in StreamDiffusion
        await asyncio.sleep(1)
        async with httpx.AsyncClient(timeout=5) as client:
            # Lock-in: keep new image fixed for 81 seconds
            await client.post(f"{STREAM_URL}/api/feedback", json={"strength": 0.35})
            await client.post(f"{STREAM_URL}/api/noise", json={"strength": 0.0})
        logger.info("[zap] lock-in at 0.35 for 81s")
        await asyncio.sleep(81)
        async with httpx.AsyncClient(timeout=5) as client:
            # Evolve: let it drift after lock-in
            await client.post(f"{STREAM_URL}/api/feedback", json={"strength": 0.6})
            await client.post(f"{STREAM_URL}/api/noise", json={"strength": 0.015})
        logger.info("[zap] ramped to feedback=0.6 noise=0.015")

    asyncio.create_task(staged_feedback())
    logger.info("[zap] seed=%s, image sent", seed_source)

    return {
        "status": "ok",
        "raw_prompt": raw_prompt,
        "prompt": prompt,
        "sats": sats,
        "seed": seed_source,
    }


@app.post("/api/feed")
async def feed(data: dict):
    """Direct parameter control."""
    async with httpx.AsyncClient(timeout=15) as client:
        if data.get("feedback") is not None:
            await client.post(f"{STREAM_URL}/api/feedback", json={"strength": float(data["feedback"])})
        if data.get("noise") is not None:
            await client.post(f"{STREAM_URL}/api/noise", json={"strength": float(data["noise"])})
        if data.get("guidance") is not None:
            await client.post(f"{STREAM_URL}/api/guidance", json={"scale": float(data["guidance"])})
        if data.get("delta") is not None:
            await client.post(f"{STREAM_URL}/api/delta", json={"delta": float(data["delta"])})
    return {"status": "ok"}


@app.post("/api/prompt")
async def set_stream_prompt(data: dict):
    """Proxy raw prompt updates to the active stream backend."""
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(f"{STREAM_URL}/api/prompt", json=data)
        response.raise_for_status()
        return response.json()


@app.post("/api/negative")
async def set_stream_negative(data: dict):
    """Proxy negative prompt updates to the active stream backend."""
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(f"{STREAM_URL}/api/negative", json=data)
        response.raise_for_status()
        return response.json()


@app.post("/api/replay")
async def replay(data: dict):
    """Replay a gallery image: set it as base + its prompt with staged feedback."""
    global last_prompt_is_zap
    last_prompt_is_zap = False
    filename = data.get("filename")
    entry = next((g for g in gallery if g["filename"] == filename), None)
    if not entry:
        return {"status": "error", "reason": "not found"}
    _set_active_gallery(filename)
    async with httpx.AsyncClient(timeout=15) as client:
        img_path = GALLERY_DIR / filename
        if img_path.exists():
            # Lock-in: low feedback so image dominates
            await client.post(f"{STREAM_URL}/api/feedback", json={"strength": 0.35})
            await client.post(f"{STREAM_URL}/api/noise", json={"strength": 0.0})
            b64 = base64.b64encode(img_path.read_bytes()).decode()
            await client.post(f"{STREAM_URL}/api/image", json={"image_base64": b64})
        prompt = _apply_prefix(entry["prompt"]) if entry["prompt"] else ""
        if prompt:
            await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": prompt})

    # Ramp feedback after lock-in
    async def ramp():
        await asyncio.sleep(2)
        async with httpx.AsyncClient(timeout=5) as client:
            await client.post(f"{STREAM_URL}/api/feedback", json={"strength": 0.6})
            await client.post(f"{STREAM_URL}/api/noise", json={"strength": 0.015})

    asyncio.create_task(ramp())
    return {"status": "ok", "prompt": entry.get("prompt", "")}


@app.post("/api/save_frame")
async def save_frame():
    """Capture current frame to gallery."""
    status = await _stream_status(consume_zap_flag=False)
    prompt = status.get("prompt", "")
    entry = await save_to_gallery(prompt, prompt)
    return {"status": "ok", "entry": entry}


@app.post("/api/logo")
async def show_logo():
    """Show 600B logo."""
    _set_active_gallery(None)
    async with httpx.AsyncClient(timeout=15) as client:
        img_path = TEST_IMAGES_DIR / LOGO_IMAGE
        if img_path.exists():
            b64 = base64.b64encode(img_path.read_bytes()).decode()
            await client.post(f"{STREAM_URL}/api/image", json={"image_base64": b64})
            await client.post(f"{STREAM_URL}/api/reset")
        await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": "bitcoin 600 billion, orange coin, sound money, digital gold, epic"})
    return {"status": "ok"}


@app.get("/api/gallery")
async def get_gallery():
    return {"gallery": gallery}


@app.get("/api/active_build")
async def get_active_build():
    """Return the currently active gallery build for the control board preview."""
    entry = _get_active_gallery_entry()
    if not entry:
        return {"entry": None}
    return {
        "entry": entry,
        "image_url": f"/gallery/{entry['filename']}",
    }


@app.post("/api/gallery/upload")
async def gallery_upload(file: UploadFile):
    """Upload an image to the gallery."""
    content = await file.read()
    ts = int(time.time() * 1000)
    ext = Path(file.filename).suffix.lower() or ".jpg"
    filename = f"upload_{ts}{ext}"
    (GALLERY_DIR / filename).write_bytes(content)
    entry = {
        "filename": filename,
        "prompt": "",
        "raw_prompt": "",
        "sats": 0,
        "timestamp": ts,
        "type": "upload",
    }
    gallery.append(entry)
    logger.info("[gallery] Uploaded %s (%d bytes)", filename, len(content))
    return {"status": "ok", "filename": filename}


THUMB_DIR = Path(__file__).parent / "gallery" / ".thumbs"
THUMB_DIR.mkdir(exist_ok=True)


@app.get("/api/thumb/{filename}")
async def gallery_thumb(filename: str):
    """Serve a low-res thumbnail (120px). Generated on first request, cached."""
    if "/" in filename or "\\" in filename:
        return Response(status_code=404)
    thumb_path = THUMB_DIR / filename
    if not thumb_path.exists():
        src = GALLERY_DIR / filename
        if not src.exists():
            return Response(status_code=404)
        from PIL import Image as PILImage
        img = PILImage.open(src)
        img.thumbnail((120, 120))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=60)
        thumb_path.write_bytes(buf.getvalue())
    return Response(content=thumb_path.read_bytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/gallery/delete")
async def gallery_delete(data: dict):
    """Delete a gallery image."""
    filename = data.get("filename", "")
    if not filename or "/" in filename or "\\" in filename:
        return {"status": "error", "reason": "invalid filename"}
    path = GALLERY_DIR / filename
    if path.exists():
        path.unlink()
        thumb = THUMB_DIR / filename
        if thumb.exists():
            thumb.unlink()
        gallery[:] = [g for g in gallery if g["filename"] != filename]
        if active_gallery_filename == filename:
            _set_active_gallery(gallery[-1]["filename"] if gallery else None)
        return {"status": "ok"}
    return {"status": "error", "reason": "not found"}


@app.post("/api/drift")
async def set_drift(data: dict):
    """Enable/disable auto prompt rotation."""
    global prompt_drift_enabled, prompt_drift_interval
    prompt_drift_enabled = bool(data.get("enabled", False))
    if "interval" in data:
        prompt_drift_interval = max(10, int(data["interval"]))
    logger.info("[drift] %s (every %ds)", "enabled" if prompt_drift_enabled else "disabled", prompt_drift_interval)
    # Trigger first prompt immediately
    if prompt_drift_enabled:
        place = random.choice(DRIFT_PLACES)
        vibe = random.choice(DRIFT_VIBES)
        short = f"{place} {vibe.split()[0]}"
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": _apply_prefix(short)})
            logger.info("[drift] first prompt → '%s'", short)
        except Exception:
            pass
    return {"status": "ok", "drift": prompt_drift_enabled}


async def _stream_status(*, consume_zap_flag: bool) -> dict:
    global last_prompt_is_zap
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            data = (await client.get(f"{STREAM_URL}/api/status")).json()
            data["is_zap"] = last_prompt_is_zap
            if consume_zap_flag and last_prompt_is_zap:
                last_prompt_is_zap = False  # consume flag so it only fires once
            return data
    except Exception:
        return {"ready": False, "error": "stream server unreachable"}


@app.get("/api/stream_status")
async def stream_status():
    return await _stream_status(consume_zap_flag=True)


@app.get("/stream")
async def proxy_stream():
    """Proxy MJPEG stream from StreamDiffusion — avoids cross-origin issues."""
    async def relay():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("GET", f"{STREAM_URL}/stream") as resp:
                async for chunk in resp.aiter_bytes(4096):
                    yield chunk
    return StreamingResponse(relay(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/frame")
async def proxy_frame():
    """Proxy single frame from StreamDiffusion."""
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.get(f"{STREAM_URL}/frame")
        return Response(content=resp.content, media_type="image/jpeg")


# ─── Docker control (StreamDiffusion container via WSL) ───

DOCKER_CONTAINER = "streamdiff"
DOCKER_IMAGE = "streamdiffusion:latest"
DOCKER_HF_CACHE = settings.docker_hf_cache
DOCKER_STREAM_SERVER = settings.docker_stream_server
DOCKER_ENGINES_CACHE = settings.docker_engines_cache

# SD 1.5 model presets — all fit in 12GB VRAM with TensorRT
# Model presets — reference: github.com/cumulo-autumn/StreamDiffusion
MODEL_PRESETS = {
    "kohaku": {
        "label": "KohakuV2 + LCM (recommended)",
        "MODEL": "KBlueLeaf/kohaku-v2.1",
        # Keep 3 steps: the batch-3 TensorRT engine is prebuilt. New engine builds
        # (any other step count) abort on the current driver/WSL combo — 2-step
        # needs a fixed build environment first.
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
    "dreamshaper": {
        "label": "DreamShaper 8 (stylized)",
        "MODEL": "Lykon/dreamshaper-8",
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
    "realistic5": {
        "label": "Realistic Vision 5.1",
        "MODEL": "SG161222/Realistic_Vision_V5.1_noVAE",
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
    "realistic6": {
        "label": "Realistic Vision 6.0",
        "MODEL": "SG161222/Realistic_Vision_V6.0_B1_noVAE",
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
    "sdturbo": {
        "label": "SD Turbo (fastest)",
        "MODEL": "stabilityai/sd-turbo",
        "LORA": "none",
        "STEPS": "32",
        "CFG_TYPE": "none",
    },
    "revanimated": {
        "label": "ReV Animated (vibrant)",
        "MODEL": "stablediffusionapi/rev-animated",
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
    "absolutereality": {
        "label": "Absolute Reality 1.8",
        "MODEL": "digiplay/AbsoluteReality_v1.8.1",
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
    "anything5": {
        "label": "Anything V5 (anime)",
        "MODEL": "stablediffusionapi/anything-v5",
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
    "deliberate": {
        "label": "Deliberate V2 (creative)",
        "MODEL": "XpucT/Deliberate",
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
    "counterfeit": {
        "label": "Counterfeit V3 (anime+)",
        "MODEL": "gsdf/Counterfeit-V3.0",
        "STEPS": "22,32,45",
        "CFG_TYPE": "none",
    },
}


async def _wsl_docker(cmd: str, timeout: float = 30) -> tuple[int, str]:
    """Run a docker command inside WSL and return (returncode, output)."""
    proc = await asyncio.create_subprocess_exec(
        "wsl", "-d", "Ubuntu", "--", "bash", "-c", f"docker {cmd}",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return proc.returncode, stdout.decode().strip()
    except asyncio.TimeoutError:
        proc.kill()
        return -1, "timeout"


@app.get("/api/docker/status")
async def docker_status():
    """Check if StreamDiffusion container is running."""
    code, out = await _wsl_docker(f"inspect -f '{{{{.State.Status}}}}' {DOCKER_CONTAINER}")
    if code == 0:
        return {"status": out, "container": DOCKER_CONTAINER}
    return {"status": "not_found", "container": DOCKER_CONTAINER}


@app.get("/api/docker/containers")
async def docker_containers():
    """List all Docker containers with status."""
    code, out = await _wsl_docker(
        "ps -a --format '{{.Names}}|{{.Status}}|{{.Image}}'", timeout=10
    )
    if code != 0:
        return {"containers": []}
    containers = []
    for line in out.strip().split("\n"):
        if not line or "|" not in line:
            continue
        parts = line.split("|", 2)
        containers.append({
            "name": parts[0],
            "status": parts[1],
            "image": parts[2] if len(parts) > 2 else "",
        })
    return {"containers": containers}


@app.post("/api/docker/kill")
async def docker_kill(data: dict):
    """Stop and remove a specific container by name."""
    name = data.get("name", "").strip()
    if not name:
        return {"status": "error", "reason": "no name"}
    await _wsl_docker(f"stop {name}", timeout=30)
    await _wsl_docker(f"rm {name}", timeout=10)
    logger.info("Docker container '%s' killed and removed", name)
    return {"status": "removed", "name": name}


def _docker_run_cmd(preset_name: str = "kohaku") -> str:
    """Build the docker run command for a given model preset."""
    preset = MODEL_PRESETS.get(preset_name, MODEL_PRESETS["kohaku"])
    model = preset["MODEL"]
    lora = preset.get("LORA", "latent-consistency/lcm-lora-sdv1-5")
    steps = preset.get("STEPS", "22,32,45")
    cfg_type = preset.get("CFG_TYPE", "none")
    lora_flag = f"-e LORA={lora} " if lora != "none" else ""
    env_flags = (
        f"-e HF_HOME=/cache "
        # Offline-first: models are pre-cached; a hub check on flaky WSL/VPN DNS
        # makes the wrapper exit() and kills the boot (root cause of party crashes)
        f"-e HF_HUB_OFFLINE=1 "
        f"-e TRANSFORMERS_OFFLINE=1 "
        f"-e ACCEL=tensorrt "
        f"-e STEPS={steps} "
        f"-e CFG_TYPE={cfg_type} "
        f"-e MODEL={model} "
        f"-e FEEDBACK=0.85 "
        f"-e DELTA=0.5 "
        f"-e NOISE=0.015 "
        f"-e GUIDANCE=1.2 "
        f"-e VAE=madebyollin/taesd "
        f"-e TARGET_FPS={settings.target_fps} "
        # torch spreads small per-frame ops over every core and OpenMP threads
        # busy-wait between them: measured 640-1250% CPU for 5-9 fps. Capping the
        # pool and making the wait passive gave 145% CPU and 8-11 fps, because on
        # a laptop that wasted CPU heat comes straight out of the GPU's budget.
        f"-e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OMP_WAIT_POLICY=PASSIVE "
        f"{lora_flag}"
    )
    return (
        # unless-stopped, not on-failure: uvicorn exits 0 on SIGTERM, which
        # on-failure treats as success and never restarts — that is what left
        # the party screen black. Explicit `docker stop` is still respected.
        f"run -d --name {DOCKER_CONTAINER} --gpus all --restart unless-stopped -p 7860:7860 "
        f"{env_flags} "
        f"-v {DOCKER_HF_CACHE}:/cache "
        f"-v {DOCKER_ENGINES_CACHE}:/streamdiffusion/engines "
        f"-v {DOCKER_STREAM_SERVER}:/streamdiffusion/stream_server.py "
        f"-w /streamdiffusion "
        f"{DOCKER_IMAGE} "
        f"bash -c \"pip install 'numpy<2' 'cuda-python<12.4' fastapi uvicorn -q && python -u stream_server.py\""
    )


@app.post("/api/docker/start")
async def docker_start():
    """Start the StreamDiffusion container, creating it if needed."""
    # Check current state
    code, state = await _wsl_docker(f"inspect -f '{{{{.State.Status}}}}' {DOCKER_CONTAINER}")
    if code == 0 and state == "running":
        return {"status": "already_running"}

    # Container exists but stopped — start it
    if code == 0:
        code, out = await _wsl_docker(f"start {DOCKER_CONTAINER}", timeout=60)
        if code == 0:
            logger.info("Docker container '%s' started", DOCKER_CONTAINER)
            return {"status": "started"}
        return {"status": "error", "detail": out}

    # Container doesn't exist — create it with default model
    logger.info("Container not found, creating with default model...")
    code, out = await _wsl_docker(_docker_run_cmd(), timeout=120)
    if code == 0:
        logger.info("Docker container '%s' created and started", DOCKER_CONTAINER)
        return {"status": "created"}
    return {"status": "error", "detail": out}


@app.post("/api/docker/stop")
async def docker_stop():
    """Stop the StreamDiffusion container."""
    code, out = await _wsl_docker(f"stop {DOCKER_CONTAINER}", timeout=30)
    if code == 0:
        logger.info("Docker container '%s' stopped", DOCKER_CONTAINER)
        return {"status": "stopped"}
    return {"status": "error", "detail": out}


@app.post("/api/docker/restart")
async def docker_restart():
    """Restart the StreamDiffusion container."""
    code, out = await _wsl_docker(f"restart {DOCKER_CONTAINER}", timeout=60)
    if code == 0:
        logger.info("Docker container '%s' restarted", DOCKER_CONTAINER)
        return {"status": "restarted"}
    return {"status": "error", "detail": out}


async def _built_engine_owners() -> set[str]:
    """HF owner dirs that have a compiled TensorRT engine in the mounted engines cache.

    Engine builds abort on the current driver, so a model without a prebuilt engine
    cannot be switched to — it would crash-loop the container on every boot.
    """
    proc = await asyncio.create_subprocess_exec(
        "wsl", "-d", "Ubuntu", "--", "bash", "-c",
        f"find {DOCKER_ENGINES_CACHE} -name '*.engine' -printf '%P\\n' 2>/dev/null",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=8)
    except TimeoutError:
        proc.kill()
        return set()
    # paths look like: Owner/Name--lcm_lora-True--.../unet.engine
    return {line.split("/")[0] + "/" + line.split("/")[1].split("--")[0]
            for line in stdout.decode().strip().split("\n")
            if line.count("/") >= 2}


@app.get("/api/models")
async def list_models():
    """List available model presets with download and engine-build status."""
    # Check which models are already downloaded in HF cache (read from disk, not container)
    downloaded = set()
    proc = await asyncio.create_subprocess_exec(
        "wsl", "-d", "Ubuntu", "--", "bash", "-c", f"ls {DOCKER_HF_CACHE}/hub/ 2>/dev/null",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
        out = stdout.decode().strip()
        for line in out.split("\n"):
            if line.startswith("models--"):
                # models--Owner--Name → Owner/Name
                hf_id = line[len("models--"):].replace("--", "/", 1)
                downloaded.add(hf_id)
    except (asyncio.TimeoutError, Exception):
        pass
    engines = await _built_engine_owners()
    models = {}
    for k, v in MODEL_PRESETS.items():
        has_engine = v["MODEL"] in engines
        models[k] = {
            "label": v["label"],
            "downloaded": v["MODEL"] in downloaded,
            "engine": has_engine,
            "ready": v["MODEL"] in downloaded and has_engine,
        }
    return {"models": models}


@app.get("/api/current_model")
async def current_model():
    """Get the currently running model from Docker env."""
    code, out = await _wsl_docker(
        f"inspect -f '{{{{range .Config.Env}}}}{{{{println .}}}}{{{{end}}}}' {DOCKER_CONTAINER}"
    )
    if code == 0:
        for line in out.split("\n"):
            if line.startswith("MODEL="):
                model_id = line.split("=", 1)[1]
                # Find matching preset label
                for preset in MODEL_PRESETS.values():
                    if preset["MODEL"] == model_id:
                        return {"model": model_id, "label": preset["label"]}
                return {"model": model_id, "label": model_id.split("/")[-1]}
    return {"model": "unknown", "label": "unknown"}


@app.post("/api/docker/switch_model")
async def switch_model(data: dict):
    """Recreate Docker container with a different model. Takes ~2-5 min for TensorRT build."""
    preset_name = data.get("model", "")
    if preset_name not in MODEL_PRESETS:
        return {"status": "error", "reason": f"unknown model, use: {list(MODEL_PRESETS.keys())}"}

    preset = MODEL_PRESETS[preset_name]
    model = preset["MODEL"]

    # Without a prebuilt engine the container crash-loops instead of building one,
    # taking the party screen down with it. Refuse unless explicitly forced.
    if not data.get("force"):
        engines = await _built_engine_owners()
        if engines and model not in engines:
            logger.warning("Refusing switch to %s: no compiled TensorRT engine", model)
            return {
                "status": "error",
                "reason": f"{preset['label']} has no compiled TensorRT engine — "
                "switching would crash-loop the stream. Engine builds are broken on "
                "this driver; use a model marked ready.",
            }

    logger.info("Switching model to %s (%s)", preset_name, model)

    # Stop and remove old container
    await _wsl_docker(f"stop {DOCKER_CONTAINER}", timeout=30)
    await _wsl_docker(f"rm {DOCKER_CONTAINER}", timeout=10)

    # Recreate with new model
    code, out = await _wsl_docker(_docker_run_cmd(preset_name), timeout=120)
    if code == 0:
        logger.info("Container recreated with model %s", model)
        return {"status": "switching", "model": preset_name, "label": preset["label"]}
    return {"status": "error", "detail": out}


@app.post("/api/reload")
async def reload_server():
    """Restart the Python server process to apply code changes."""
    import subprocess
    logger.info("[reload] Restarting server...")

    async def _restart():
        await asyncio.sleep(0.5)  # Let response flush
        subprocess.Popen([sys.executable] + sys.argv, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        os._exit(0)

    asyncio.create_task(_restart())
    return {"status": "restarting"}


@app.post("/api/upload")
async def upload_image(file: UploadFile):
    content = await file.read()
    safe_name = Path(file.filename).name
    (TEST_IMAGES_DIR / safe_name).write_bytes(content)
    return {"status": "ok", "filename": safe_name}


@app.get("/api/images")
async def list_images():
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    images = sorted(f.name for f in TEST_IMAGES_DIR.iterdir() if f.suffix.lower() in exts)
    return {"images": images}


@app.get("/", response_class=HTMLResponse)
async def index():
    return CONTROL_HTML


@app.get("/deck", response_class=HTMLResponse)
async def deck_page():
    """Resolume-style performance deck (clip grid over the existing APIs)."""
    return (Path(__file__).parent / "static" / "deck.html").read_text(encoding="utf-8")


@app.get("/fullscreen", response_class=HTMLResponse)
async def fullscreen_page():
    return FULLSCREEN_HTML


GALLERY_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>ZapViz Gallery</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0a0a0a;color:#e0e0e0;font-family:system-ui,sans-serif;padding:12px}
:root{--o:#f7931a;--t:#e0e0e0;--d:#888}
h1{font-size:1.2rem;color:var(--o);margin-bottom:12px;font-weight:500}
.bar{display:flex;gap:8px;align-items:center;margin-bottom:12px;flex-wrap:wrap}
.bar a{color:var(--o);text-decoration:none;font-size:.8rem}
.bar button,.bar label{font-size:.7rem;padding:4px 10px;border:1px solid #333;border-radius:4px;background:#1a1a1a;color:var(--t);cursor:pointer}
.bar button:hover{opacity:.8}
.bar .bd{background:#600;color:#fff}
#upload{display:none}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:8px}
.card{background:#111;border:1px solid #222;border-radius:6px;overflow:hidden;cursor:pointer;position:relative;transition:border-color .2s}
.card:hover{border-color:var(--o)}
.card.selected{border-color:#f00;opacity:0.6}
.card img{width:100%;aspect-ratio:1;object-fit:cover;display:block}
.card .info{padding:6px;font-size:.6rem}
.card .info .prompt{color:var(--t);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.card .info .meta{color:var(--d);margin-top:2px}
.card .info .sats{color:var(--o)}
.preview{position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.9);z-index:100;display:none;align-items:center;justify-content:center;flex-direction:column;gap:12px;cursor:pointer}
.preview.show{display:flex}
.preview img{max-width:90vw;max-height:75vh;border-radius:8px}
.preview .det{color:var(--t);font-size:.8rem;text-align:center;max-width:80vw}
.preview .det .sats{color:var(--o);font-weight:bold}
.preview .acts{display:flex;gap:8px}
.preview .acts button{padding:6px 16px;border:1px solid #333;border-radius:4px;background:#1a1a1a;color:var(--t);cursor:pointer;font-size:.75rem}
.preview .acts button:hover{opacity:.8}
.preview .acts .bd{background:#600;color:#fff}
.preview .acts .replay{background:var(--o);color:#000}
</style></head><body>
<div class="bar">
  <h1>ZapViz Gallery</h1>
  <a href="/">← Control</a>
  <button onclick="document.getElementById('upload').click()">Upload</button>
  <input type="file" id="upload" accept="image/*" multiple onchange="uploadFiles(this.files)">
  <button class="bd" onclick="deleteSelected()">Delete Selected</button>
  <label style="font-size:.65rem;color:var(--d);display:flex;align-items:center;gap:3px;margin-left:auto">
    <input type="checkbox" id="gal-auto" onchange="toggleGalAuto()" style="accent-color:var(--o)"> Auto-rotate every
    <input type="number" id="gal-sec" value="30" min="5" max="300" step="5" style="width:50px;background:#1a1a1a;border:1px solid #333;color:var(--o);border-radius:3px;padding:1px;font-size:.65rem;text-align:center">s
  </label>
  <span id="status" style="font-size:.65rem;color:var(--d)"></span>
</div>
<div class="grid" id="grid"></div>
<div class="preview" id="preview" onclick="closePreview()">
  <img id="pv-img" src="">
  <div class="det">
    <div id="pv-prompt"></div>
    <div><span class="sats" id="pv-sats"></span> <span id="pv-time"></span></div>
  </div>
  <div class="acts" onclick="event.stopPropagation()">
    <button class="replay" onclick="replayPreview()">Replay</button>
    <button class="bd" onclick="deletePreview()">Delete</button>
  </div>
</div>
<script>
let items=[],selected=new Set(),previewItem=null;

async function load(){
  const r=await fetch('/api/gallery');const d=await r.json();
  items=d.gallery||[];
  const g=document.getElementById('grid');g.innerHTML='';
  items.slice().reverse().forEach(e=>{
    const c=document.createElement('div');c.className='card';c.dataset.fn=e.filename;
    if(selected.has(e.filename))c.classList.add('selected');
    const img=document.createElement('img');img.src='/gallery/'+e.filename;img.loading='lazy';
    const info=document.createElement('div');info.className='info';
    const pr=document.createElement('div');pr.className='prompt';pr.textContent=e.prompt||e.raw_prompt||'(no prompt)';
    const meta=document.createElement('div');meta.className='meta';
    const ago=e.timestamp?Math.round((Date.now()-e.timestamp)/60000):0;
    meta.innerHTML=(e.sats?'<span class="sats">'+e.sats+' sats</span> · ':'')+
      (ago<1?'just now':ago<60?ago+'m ago':Math.round(ago/60)+'h ago');
    info.appendChild(pr);info.appendChild(meta);
    c.appendChild(img);c.appendChild(info);
    c.onclick=(ev)=>{
      if(ev.shiftKey){toggleSelect(e.filename,c);return}
      openPreview(e)};
    g.appendChild(c)});
  document.getElementById('status').textContent=items.length+' images';
}

function toggleSelect(fn,card){
  if(selected.has(fn)){selected.delete(fn);card.classList.remove('selected')}
  else{selected.add(fn);card.classList.add('selected')}
}

function openPreview(e){
  previewItem=e;
  document.getElementById('pv-img').src='/gallery/'+e.filename;
  document.getElementById('pv-prompt').textContent=e.prompt||e.raw_prompt||'(no prompt)';
  document.getElementById('pv-sats').textContent=e.sats?e.sats+' sats':'';
  const ago=e.timestamp?Math.round((Date.now()-e.timestamp)/60000):0;
  document.getElementById('pv-time').textContent=ago<1?'just now':ago<60?ago+'m ago':Math.round(ago/60)+'h ago';
  document.getElementById('preview').classList.add('show');
}
function closePreview(){document.getElementById('preview').classList.remove('show');previewItem=null}

async function replayPreview(){
  if(!previewItem)return;
  await fetch('/api/replay',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({filename:previewItem.filename})});
  document.getElementById('status').textContent='Replaying: '+(previewItem.prompt||previewItem.filename);
}

async function deletePreview(){
  if(!previewItem||!confirm('Delete this image?'))return;
  await fetch('/api/gallery/delete',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({filename:previewItem.filename})});
  closePreview();load();
}

async function deleteSelected(){
  if(!selected.size||!confirm('Delete '+selected.size+' images?'))return;
  for(const fn of selected){
    await fetch('/api/gallery/delete',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({filename:fn})})}
  selected.clear();load();
}

async function uploadFiles(files){
  for(const f of files){
    const fd=new FormData();fd.append('file',f);
    await fetch('/api/gallery/upload',{method:'POST',body:fd})}
  load();document.getElementById('upload').value='';
  document.getElementById('status').textContent='Uploaded '+files.length+' file(s)';
}

load();

let galAutoTimer=null;
function toggleGalAuto(){
  if(document.getElementById('gal-auto').checked){runGalAuto()}
  else{clearTimeout(galAutoTimer);galAutoTimer=null}
}
async function runGalAuto(){
  if(!document.getElementById('gal-auto').checked)return;
  if(items.length){
    const e=items[Math.floor(Math.random()*items.length)];
    await fetch('/api/replay',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({filename:e.filename})});
    document.getElementById('status').textContent='Auto: '+(e.prompt||e.filename)}
  const sec=parseInt(document.getElementById('gal-sec').value)||30;
  galAutoTimer=setTimeout(runGalAuto,sec*1000);
}
</script></body></html>"""


@app.get("/gallery-view", response_class=HTMLResponse)
async def gallery_page():
    return GALLERY_HTML


@app.get("/beamer", response_class=HTMLResponse)
async def beamer_page():
    """Fullscreen for beamer — auto-fullscreen, resolution from query params."""
    return FULLSCREEN_HTML


# ─── CONTROL PAGE ───

CONTROL_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZapViz Control</title>
<style>
:root{
  --o:#f7931a;
  --o2:#ffbf59;
  --bg:#07090d;
  --bg2:#111721;
  --card:rgba(17,22,29,0.88);
  --card-hi:rgba(22,28,36,0.96);
  --line:#232c37;
  --t:#edf2f7;
  --d:#7f8b99;
  --shadow:0 18px 46px rgba(0,0,0,0.28);
}
*{margin:0;padding:0;box-sizing:border-box}
body{
  background:
    radial-gradient(circle at top left, rgba(247,147,26,0.18), transparent 28%),
    radial-gradient(circle at top right, rgba(45,163,255,0.10), transparent 24%),
    linear-gradient(180deg, var(--bg2), var(--bg));
  color:var(--t);
  font-family:Bahnschrift, "Trebuchet MS", "Segoe UI", sans-serif;
}
nav{
  position:sticky;top:0;z-index:20;display:flex;gap:16px;padding:10px 18px;
  border-bottom:1px solid var(--line);align-items:center;
  background:rgba(7,9,13,0.82);backdrop-filter:blur(18px)
}
nav a{color:var(--o);text-decoration:none;font-weight:700;font-size:0.9rem;letter-spacing:.02em}
nav .spacer{flex:1}
nav .live{
  font-size:.72rem;color:var(--d);font-family:Consolas,monospace;
  border:1px solid var(--line);border-radius:999px;padding:4px 10px;
  background:rgba(17,22,29,0.78)
}
.L{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px;max-width:1400px;margin:0 auto}
@media(max-width:900px){.L{grid-template-columns:1fr}}
.c{
  background:linear-gradient(180deg,var(--card-hi),var(--card));
  border:1px solid var(--line);border-radius:14px;padding:12px;margin-bottom:10px;
  box-shadow:var(--shadow)
}
.c h2{color:var(--o);font-size:0.65rem;margin-bottom:8px;text-transform:uppercase;letter-spacing:1.3px}
.preview{position:relative;background:#000;border-radius:8px;overflow:hidden}
.preview canvas{width:100%;display:block}
.b{position:absolute;padding:3px 8px;border-radius:4px;font-size:0.75rem;font-weight:bold;z-index:2}
#fps{top:6px;right:6px;background:rgba(0,0,0,.7);color:var(--o)}
#st{top:6px;left:6px}
.on{background:rgba(0,150,0,.8);color:#fff}.off{background:rgba(150,0,0,.8);color:#fff}
.r{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
.sr{display:flex;align-items:center;gap:4px;margin-bottom:4px}
.sr label{min-width:55px;font-size:.7rem;color:var(--d)}
.sr input[type=range]{flex:1;accent-color:var(--o);height:4px}
.sr .v{width:42px;text-align:center;font-size:.7rem;color:var(--o);font-family:monospace;background:#1a1a1a;border:1px solid #333;border-radius:3px;padding:1px 2px}
.sr .v:focus{border-color:var(--o);outline:none}
.rng-row{display:flex;align-items:center;gap:4px;margin-bottom:4px;font-size:.65rem;color:var(--d);flex-wrap:wrap}
.rng-row label{display:flex;align-items:center;gap:3px;min-width:50px}
.rng-row input[type=range]{height:3px;accent-color:#666}
.rng-row input[type=number]{width:60px;background:#1a1a1a;border:1px solid #333;color:var(--o);border-radius:3px;padding:2px 3px;font-size:.65rem;font-family:monospace;text-align:center}
.rng-row input[type=number]:focus{border-color:var(--o);outline:none}
.rng-row input[type=checkbox]{accent-color:var(--o);margin:0}
.rng-row span{font-size:.6rem;color:var(--d);font-family:monospace}
.gal-item{position:relative;display:inline-block}
.gal-item img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;cursor:pointer;border:1px solid #222;display:block}
.gal-item img:hover{border-color:var(--o)}
.gal-item img.active{border:2px solid var(--o);box-shadow:0 0 8px rgba(247,147,26,0.5)}
.gal-x{position:absolute;top:1px;right:1px;width:14px;height:14px;background:rgba(100,0,0,.8);color:#fff;border:none;border-radius:50%;font-size:8px;cursor:pointer;display:none;line-height:14px;text-align:center;padding:0}
.gal-item:hover .gal-x{display:block}
input[type=text]{
  width:100%;padding:8px 10px;background:#111722;border:1px solid var(--line);color:#fff;
  border-radius:8px;font-size:.85rem
}
input[type=text]:focus{border-color:var(--o);outline:none;box-shadow:0 0 0 3px rgba(247,147,26,0.12)}
button{
  padding:7px 14px;background:linear-gradient(135deg,var(--o2),var(--o));color:#000;border:none;
  border-radius:8px;font-weight:800;cursor:pointer;font-size:.78rem;letter-spacing:.01em;
  transition:transform .14s ease,opacity .14s ease,box-shadow .14s ease;box-shadow:0 10px 24px rgba(247,147,26,0.18)
}
button:hover{opacity:.95;transform:translateY(-1px)}
.bs,.ba{
  background:#151c25;color:var(--t);border:1px solid var(--line);box-shadow:none
}
.ba.on{background:linear-gradient(135deg,var(--o2),var(--o));color:#000;border-color:rgba(247,147,26,0.55)}
.bd{background:#641111;color:#fff;box-shadow:none}
.p{max-height:calc(100vh - 50px);overflow-y:auto}
pre#raw{font-size:.6rem;color:var(--d);white-space:pre-wrap;max-height:50px;overflow:auto}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(50px,1fr));gap:3px;max-height:100px;overflow-y:auto}
.gal img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;cursor:pointer;border:1px solid #222}
.gal img:hover{border-color:var(--o)}
#zap-result{font-size:.7rem;color:var(--o);margin-top:4px;min-height:14px;font-style:italic}
#cur-prompt{font-size:.6rem;color:var(--d);margin-top:3px;word-break:break-all}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.pay-item{display:flex;gap:8px;padding:3px 0;border-bottom:1px solid #1a1a1a}
.pay-item .sats{color:var(--o);font-weight:bold;min-width:50px}
.pay-item .memo{color:var(--t);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pay-item .time{color:var(--d);font-size:.6rem}
.pay-item .replay{background:none;border:1px solid var(--o);color:var(--o);font-size:.55rem;padding:1px 6px;border-radius:3px;cursor:pointer;white-space:nowrap}
.pay-item .replay:hover{background:var(--o);color:#000}
#waveform{width:100%;height:40px;background:#111;border-radius:4px;margin-top:4px}
.mixer{display:flex;flex-direction:column;gap:1px;margin-top:4px}
.mx-hdr{display:flex;align-items:center;gap:6px;margin-bottom:4px}
.mx-hdr button{font-size:.6rem;padding:2px 8px}
.mx-ch{display:flex;flex-direction:column;gap:1px;padding:3px 0;border-bottom:1px solid #1a1a1a}
.mx-top{display:flex;align-items:center;gap:4px;height:20px}
.mx-rng{display:flex;align-items:center;gap:3px;height:16px;padding-left:56px}
.mx-rng span{font-size:.5rem;color:#555;min-width:16px}
.mx-rng input[type=range]{flex:1;height:2px;accent-color:#666;cursor:pointer}
.mx-tog{width:52px;padding:2px 0;font-size:.6rem;font-weight:700;text-align:center;border:1px solid #333;border-radius:3px;background:#1a1a1a;color:#666;cursor:pointer;transition:all .15s;flex-shrink:0}
.mx-tog.on{background:var(--o);color:#000;border-color:var(--o)}
.mx-tog:hover{border-color:var(--o)}
.mx-sl{flex:1;height:3px;accent-color:var(--o);cursor:pointer}
.mx-v{min-width:24px;font-size:.55rem;color:var(--d);font-family:monospace;text-align:right}
.mx-auto{font-size:.5rem;padding:1px 6px;border:1px solid #555;border-radius:3px;background:#111;color:#555;cursor:pointer}
.mx-auto.on{border-color:#0f0;color:#0f0;background:#0a1a0a;text-shadow:0 0 6px rgba(0,255,0,.4)}
.cw{display:flex;flex-wrap:wrap;gap:3px;padding:3px 0 2px 0}
.cw-dot{width:18px;height:18px;border-radius:50%;cursor:pointer;border:2px solid transparent;transition:all .15s;opacity:0.3;flex-shrink:0}
.cw-dot.on{opacity:1;border-color:#fff;box-shadow:0 0 8px currentColor}
.mode-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.mode-btn{
  min-height:68px;padding:10px 12px;border:1px solid var(--line);border-radius:12px;
  background:linear-gradient(180deg,rgba(20,25,32,0.96),rgba(15,19,25,0.92));
  color:var(--t);text-align:left;box-shadow:none
}
.mode-btn span{display:block;font-size:.82rem;font-weight:800}
.mode-btn small{display:block;margin-top:4px;color:var(--d);font-size:.63rem;line-height:1.35}
.mode-btn:hover{border-color:rgba(247,147,26,0.45);box-shadow:0 0 0 1px rgba(247,147,26,0.15) inset}
.audio-readout{
  display:flex;gap:8px;flex-wrap:wrap;margin-top:6px;font-size:.6rem;color:var(--d);
  font-family:Consolas,monospace
}
.audio-readout span{
  padding:3px 7px;border-radius:999px;border:1px solid var(--line);background:#111722
}
</style></head><body>
<nav>
  <a href="/">ZapViz</a>
  <a href="/gallery-view">Gallery</a>
  <a href="/fullscreen" target="_blank">Fullscreen</a>
  <div class="spacer"></div>
  <span class="live" id="nav-model" style="color:var(--o)">--</span>
  <span class="live" id="nav-fps">-- FPS</span>
  <span class="live" id="nav-docker">--</span>
</nav>
<div class="L">
  <!-- LEFT: AI Generation + Controls -->
  <div class="p">
    <div class="c"><h2>Zap Prompt</h2>
      <input type="text" id="pr" placeholder="describe anything... AI transforms it">
      <input type="text" id="theme" placeholder="style theme (e.g. party, cyberpunk, bitcoin)" style="margin-top:4px">
      <div class="r"><button onclick="zap()">Zap!</button><button class="bs" onclick="saveFrame()">Save</button></div>
      <div id="zap-result"></div>
    </div>
    <div class="c"><h2>Prompt Style Rules</h2>
      <textarea id="style-rules" rows="6" style="width:100%;background:#111;border:1px solid #333;color:var(--t);font-size:.65rem;font-family:monospace;padding:4px;border-radius:4px;resize:vertical" placeholder="LLM system prompt for transforming zap memos into SD prompts..."></textarea>
      <div class="r" style="margin-top:4px">
        <button class="bs" onclick="saveStyle()">Save</button>
        <button class="bs" onclick="loadStyle()">Reload</button>
        <label style="font-size:.65rem;color:var(--d);display:flex;align-items:center;gap:4px;margin-left:8px">
          <input type="checkbox" id="content-filter" onchange="saveStyle()" style="accent-color:var(--o)"> Content filter
        </label>
      </div>
    </div>
    <div class="c" style="padding:0;overflow:hidden;position:relative">
      <img id="live-preview" src="/frame" style="width:100%;max-height:200px;object-fit:contain;display:block;background:#111;cursor:pointer" onclick="pvClick()" title="click = back to live">
      <div id="live-prompt" style="position:absolute;bottom:0;left:0;right:0;padding:6px 8px;background:linear-gradient(transparent,rgba(0,0,0,0.85));font-size:.65rem;color:var(--t);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">--</div>
      <div style="position:absolute;top:6px;left:6px;display:flex;gap:4px;align-items:center">
        <button onclick="pvPrev()" style="background:rgba(0,0,0,0.6);border:1px solid #555;color:var(--t);border-radius:3px;padding:1px 8px;font-size:.7rem;cursor:pointer">◀</button>
        <button onclick="pvNext()" style="background:rgba(0,0,0,0.6);border:1px solid #555;color:var(--t);border-radius:3px;padding:1px 8px;font-size:.7rem;cursor:pointer">▶</button>
        <button onclick="pvLive()" style="background:rgba(0,0,0,0.6);border:1px solid #555;color:var(--t);border-radius:3px;padding:1px 8px;font-size:.65rem;cursor:pointer">Active</button>
        <button onclick="pvReplay()" style="background:rgba(0,0,0,0.6);border:1px solid var(--o);color:var(--o);border-radius:3px;padding:1px 8px;font-size:.65rem;cursor:pointer">Replay</button>
        <button onclick="pvDelete()" style="background:rgba(0,0,0,0.6);border:1px solid #600;color:#f66;border-radius:3px;padding:1px 6px;font-size:.6rem;cursor:pointer">✕</button>
      </div>
      <div style="position:absolute;top:6px;right:6px;display:flex;gap:4px;align-items:center">
        <label style="font-size:.6rem;color:var(--d);display:flex;align-items:center;gap:3px;background:rgba(0,0,0,0.6);padding:2px 6px;border-radius:3px">
          <input type="checkbox" id="drift-on2" onchange="toggleDrift2()" style="accent-color:var(--o)"> Drift
          <input type="number" id="drift-sec2" value="30" min="10" max="300" step="10" style="width:40px;background:#1a1a1a;border:1px solid #333;color:var(--o);border-radius:3px;padding:0 2px;font-size:.6rem;text-align:center">s
        </label>
      </div>
      <span id="pv-counter" style="position:absolute;bottom:6px;right:8px;font-size:.55rem;color:var(--d)"></span>
    </div>
    <div class="c"><h2>SD Style Prefix</h2>
      <input type="text" id="sdpfx" placeholder="e.g. oil painting, neon cyberpunk, watercolor (prepended to ALL SD prompts)">
      <div class="r"><button class="bs" onclick="setPrefix()">Set</button><button class="bs" onclick="document.getElementById('sdpfx').value='';setPrefix()">Clear</button>
        <button class="bs" onclick="logo600prompt()" style="border-color:var(--o)" title="Send logo as seed image to SD">600B Prompt</button>
        <button class="bs" onclick="logo600overlay()" title="Blend logo over screen as overlay effect">600B Overlay</button></div>
    </div>
    <div class="two-col">
      <div class="c"><h2>SD Prompt</h2>
        <input type="text" id="sdpr" placeholder="override SD prompt">
        <div class="r"><button class="bs" onclick="sdOverride()">Set</button></div>
      </div>
      <div class="c"><h2>Negative</h2>
        <input type="text" id="neg" value="blurry, low quality, deformed, text, letters">
        <div class="r"><button class="bs" onclick="setNeg()">Set</button></div>
      </div>
    </div>
    <div class="c"><h2>StreamDiffusion</h2>
      <div class="sr"><label>Feedback</label><input type="range" id="fb" min="0" max="100" value="60" oninput="lv()"><input class="v" id="fb-v" value="0.60" onchange="fromVal('fb',100)"></div>
      <div class="rng-row">
        <label><input type="checkbox" id="fb-rnd" onchange="toggleRnd('fb')"> Auto</label>
        <span>Min</span><input type="range" id="fb-min" min="0" max="100" value="10" style="flex:1;accent-color:#666" oninput="document.getElementById('fb-min-v').textContent=(this.value/100).toFixed(2)"><span id="fb-min-v" style="min-width:28px">0.10</span>
        <span>Max</span><input type="range" id="fb-max" min="0" max="100" value="70" style="flex:1;accent-color:#666" oninput="document.getElementById('fb-max-v').textContent=(this.value/100).toFixed(2)"><span id="fb-max-v" style="min-width:28px">0.70</span>
        <input type="number" id="fb-sec" value="30" step="5" min="5" max="300" style="width:60px" title="seconds">s
      </div>
      <div class="sr"><label>Noise</label><input type="range" id="ns" min="0" max="100" value="15" oninput="lv()"><input class="v" id="ns-v" value="0.015" onchange="fromVal('ns',1000)"></div>
      <div class="sr"><label>Guidance</label><input type="range" id="gs" min="50" max="200" value="120" oninput="lv()"><input class="v" id="gs-v" value="1.20" onchange="fromVal('gs',100)"></div>
      <div class="sr"><label>Delta</label><input type="range" id="dt" min="0" max="200" value="50" oninput="lv()"><input class="v" id="dt-v" value="0.50" onchange="fromVal('dt',100)"></div>
    </div>
    <div class="c"><h2>Quick Modes</h2>
      <div class="mode-grid">
        <button class="mode-btn" onclick="applyPreset('speed')"><span>Speed</span><small>Weniger Drift, weniger FX, maximale Reaktionsreserve.</small></button>
        <button class="mode-btn" onclick="applyPreset('balanced')"><span>Balanced</span><small>Solider Default zwischen Stabilitaet, Details und Bewegung.</small></button>
        <button class="mode-btn" onclick="applyPreset('music')"><span>Music Video</span><small>Mehr Beat-Reaktion, mehr Farbe, Autopilot fuer Live-Sets.</small></button>
        <button class="mode-btn" onclick="applyPreset('lock')"><span>Seed Lock</span><small>Haelt das Seed laenger sauber, ideal fuer Logos und starke Motive.</small></button>
      </div>
    </div>
    <div class="c"><h2>Prompt Drift</h2>
      <div class="r">
        <label style="font-size:.7rem;color:var(--d);display:flex;align-items:center;gap:4px">
          <input type="checkbox" id="drift-on" onchange="toggleDrift()" style="accent-color:var(--o)"> Auto-rotate SD prompt every
          <input type="number" id="drift-sec" value="30" min="10" max="300" step="10" style="width:60px;background:#1a1a1a;border:1px solid #333;color:var(--o);border-radius:3px;padding:1px;font-size:.65rem;text-align:center">s
        </label>
      </div>
    </div>
    <div class="c"><h2>System</h2>
      <div style="display:grid;grid-template-columns:auto 1fr;gap:2px 12px;font-size:.7rem">
        <span style="color:var(--d)">Docker</span><span id="sys-docker" style="color:#a00">--</span>
        <span style="color:var(--d)">Model</span><span id="sys-model" style="color:var(--o)">--</span>
        <span style="color:var(--d)">FPS</span><span id="sys-fps" style="color:var(--o)">--</span>
        <span style="color:var(--d)">SD Prompt</span><span id="sys-prompt" style="color:var(--t);word-break:break-all;font-size:.6rem">--</span>
        <span style="color:var(--d)">Feedback</span><span id="sys-fb" style="color:var(--o)">--</span>
        <span style="color:var(--d)">Noise</span><span id="sys-ns" style="color:var(--o)">--</span>
      </div>
      <div class="r" style="margin-top:6px">
        <button onclick="dockerCmd('start')">Start</button>
        <button class="bs" onclick="dockerCmd('restart')">Restart</button>
        <button class="bd" onclick="dockerCmd('stop')">Stop</button>
        <button class="bs" onclick="reloadServer()" style="margin-left:8px;border-color:#f90" title="Restart Python server to apply code changes">Reload Python</button>
      </div>
      <div id="docker-list" style="margin-top:6px;font-size:.6rem"></div>
      <div class="r" style="margin-top:6px;align-items:center">
        <select id="model-select" style="flex:1;background:#1a1a1a;border:1px solid #333;color:var(--t);border-radius:4px;padding:3px 6px;font-size:.7rem">
          <option value="">-- select model --</option>
        </select>
        <button class="bs" onclick="switchSelectedModel()" style="margin-left:4px">Switch</button>
      </div>
      <div id="model-status" style="font-size:.65rem;color:var(--d);margin-top:4px"></div>
    </div>
    <div class="c"><h2>Pay to Zap</h2>
      <div style="display:flex;gap:10px;align-items:center">
        <img id="qr" src="/api/qr" style="width:100px;height:100px;border-radius:6px;background:#fff;padding:4px">
        <div style="font-size:.7rem;color:var(--d)">
          <div>Scan with Lightning wallet</div>
          <div>Send sats + prompt as memo</div>
          <div style="display:flex;align-items:center;gap:4px;margin-top:4px">
            <span style="color:var(--o)">Min:</span>
            <input type="number" id="min-sats" value="21" min="1" max="100000" style="width:60px;background:#1a1a1a;border:1px solid #333;color:var(--o);border-radius:3px;padding:1px 4px;font-size:.7rem;text-align:center">
            <span style="color:var(--o)">sats</span>
          </div>
        </div>
      </div>
    </div>
  </div>
  <!-- RIGHT: Payments + Audio + Effects + Output -->
  <div class="p">
    <div class="c"><h2>Incoming Zaps <span id="zap-stats" style="float:right;color:var(--o);font-size:.65rem;text-transform:none;letter-spacing:0">0 sats / 0 zaps</span></h2>
      <div id="pay-feed" style="max-height:120px;overflow-y:auto;font-size:.7rem"></div>
    </div>
    <div class="c"><h2>Audio + Effects</h2>
      <div class="r"><button class="ba" id="audio-btn" onclick="toggleAudio()">Enable Audio</button></div>
      <canvas id="waveform" width="340" height="60"></canvas>
      <canvas id="spectrum" width="340" height="40" style="margin-top:2px"></canvas>
      <div class="audio-readout">
        <span id="aud-bass">BASS 0.00</span>
        <span id="aud-mid">MID 0.00</span>
        <span id="aud-high">HIGH 0.00</span>
        <span id="aud-beat">BEAT 0.00</span>
      </div>
      <div class="mixer">
        <div class="mx-hdr">
          <button class="mx-auto" id="auto-mode" onclick="togAuto()">AUTO</button>
          <span style="font-size:.55rem;color:var(--d);flex:1">Audio-reactive min/max drift</span>
        </div>
        <div class="mx-ch" id="mxc-pulse"><div class="mx-top"><button class="mx-tog on" id="mt-pulse" onclick="togFx(this,'pulse')">Pulse</button><input type="range" class="mx-sl" id="mp-pulse" min="0" max="100" value="50" oninput="saveFx()"><span class="mx-v" id="mv-pulse">50</span></div>
          <div class="mx-rng"><span>min</span><input type="range" id="mn-pulse" min="0" max="100" value="10" oninput="saveFx()"><span>max</span><input type="range" id="mx-pulse" min="0" max="100" value="80" oninput="saveFx()"></div></div>
        <div class="mx-ch" id="mxc-flash"><div class="mx-top"><button class="mx-tog on" id="mt-flash" onclick="togFx(this,'flash')">Flash</button><input type="range" class="mx-sl" id="mp-flash" min="0" max="100" value="30" oninput="saveFx()"><span class="mx-v" id="mv-flash">30</span></div>
          <div class="mx-rng"><span>min</span><input type="range" id="mn-flash" min="0" max="100" value="5" oninput="saveFx()"><span>max</span><input type="range" id="mx-flash" min="0" max="100" value="60" oninput="saveFx()"></div></div>
        <div class="mx-ch" id="mxc-hue"><div class="mx-top"><button class="mx-tog" id="mt-hue" onclick="togFx(this,'hue')">Hue</button><span style="font-size:.5rem;color:#555;margin-left:2px">click colors</span>
            <button class="mx-auto" style="margin-left:auto;font-size:.45rem" onclick="toggleAllColors()">All</button>
            <button class="mx-auto" style="font-size:.45rem" onclick="clearAllColors()">None</button></div>
          <div class="cw" id="color-wheel"></div>
          <div class="mx-rng"><span>speed</span><input type="range" id="hue-speed" min="1" max="20" value="5" oninput="saveFx()" style="flex:1;accent-color:var(--o)"><span class="mx-v" id="hue-speed-v">5</span></div>
          <div class="mx-rng"><span>bass</span><input type="range" id="hue-bass" min="0" max="100" value="0" oninput="saveFx()" style="flex:1;accent-color:var(--o)" title="Hue reacts to bass — 0=off, 100=full"><span class="mx-v" id="hue-bass-v">0</span></div></div>
        <div class="mx-ch" id="mxc-shake"><div class="mx-top"><button class="mx-tog" id="mt-shake" onclick="togFx(this,'shake')">Shake</button><input type="range" class="mx-sl" id="mp-shake" min="0" max="100" value="50" oninput="saveFx()"><span class="mx-v" id="mv-shake">50</span></div>
          <div class="mx-rng"><span>min</span><input type="range" id="mn-shake" min="0" max="100" value="0" oninput="saveFx()"><span>max</span><input type="range" id="mx-shake" min="0" max="100" value="80" oninput="saveFx()"></div></div>
        <div class="mx-ch" id="mxc-bloom"><div class="mx-top"><button class="mx-tog on" id="mt-bloom" onclick="togFx(this,'bloom')">Bloom</button><input type="range" class="mx-sl" id="mp-bloom" min="0" max="100" value="50" oninput="saveFx()"><span class="mx-v" id="mv-bloom">50</span></div>
          <div class="mx-rng"><span>min</span><input type="range" id="mn-bloom" min="0" max="100" value="20" oninput="saveFx()"><span>max</span><input type="range" id="mx-bloom" min="0" max="100" value="80" oninput="saveFx()"></div></div>
        <div class="mx-ch" id="mxc-wave"><div class="mx-top"><button class="mx-tog on" id="mt-wave" onclick="togFx(this,'wave')">Wave</button><input type="range" class="mx-sl" id="mp-wave" min="0" max="100" value="60" oninput="saveFx()"><span class="mx-v" id="mv-wave">60</span></div>
          <div class="mx-rng"><span>min</span><input type="range" id="mn-wave" min="0" max="100" value="20" oninput="saveFx()"><span>max</span><input type="range" id="mx-wave" min="0" max="100" value="90" oninput="saveFx()"></div></div>
        <div class="mx-ch" id="mxc-vignette"><div class="mx-top"><button class="mx-tog on" id="mt-vignette" onclick="togFx(this,'vignette')">Vign</button><input type="range" class="mx-sl" id="mp-vignette" min="0" max="100" value="70" oninput="saveFx()"><span class="mx-v" id="mv-vignette">70</span></div>
          <div class="mx-rng"><span>min</span><input type="range" id="mn-vignette" min="0" max="100" value="30" oninput="saveFx()"><span>max</span><input type="range" id="mx-vignette" min="0" max="100" value="100" oninput="saveFx()"></div></div>
        <div class="mx-ch" id="mxc-strobe"><div class="mx-top"><button class="mx-tog" id="mt-strobe" onclick="togFx(this,'strobe')">Strobe</button><input type="range" class="mx-sl" id="mp-strobe" min="0" max="100" value="40" oninput="saveFx()"><span class="mx-v" id="mv-strobe">40</span></div>
          <div class="mx-rng"><span>min</span><input type="range" id="mn-strobe" min="0" max="100" value="10" oninput="saveFx()"><span>max</span><input type="range" id="mx-strobe" min="0" max="100" value="60" oninput="saveFx()"></div></div>
        <div class="mx-ch"><div class="mx-top"><button class="mx-tog" id="mt-mirror" onclick="togFx(this,'mirror')">Mirror</button><span style="font-size:.55rem;color:#555;flex:1;padding-left:4px">toggle only</span></div></div>
        <div class="mx-ch" id="mxc-invert"><div class="mx-top"><button class="mx-tog" id="mt-invert" onclick="togFx(this,'invert')">Invert</button><input type="range" class="mx-sl" id="mp-invert" min="0" max="100" value="50" oninput="saveFx()"><span class="mx-v" id="mv-invert">50</span></div>
          <div class="mx-rng"><span>min</span><input type="range" id="mn-invert" min="0" max="100" value="30" oninput="saveFx()"><span>max</span><input type="range" id="mx-invert" min="0" max="100" value="70" oninput="saveFx()"></div></div>
      </div>
      <div style="display:flex;flex-direction:column;gap:3px;margin-top:6px">
        <div class="sr"><label>Master</label><input type="range" id="fxmix" min="0" max="100" value="46" oninput="document.getElementById('fxmix-v').value=this.value+'%';saveFx()"><input class="v" id="fxmix-v" value="46%" style="width:60px" readonly></div>
        <div class="sr"><label>AP Speed</label><input type="range" id="ap-speed" min="5" max="60" value="25" oninput="document.getElementById('ap-speed-v').value=this.value+'s';saveFx()"><input class="v" id="ap-speed-v" value="25s" style="width:60px" readonly></div>
      </div>
    </div>
    <div id="cur-prompt"></div>
    <div class="c"><h2>Beamer Output</h2>
      <div class="r">
        <button class="bs" onclick="openBeamer(1920,1080)">1080p</button>
        <button class="bs" onclick="openBeamer(1280,720)">720p</button>
        <button class="bs" onclick="openBeamer(1920,1200)">1920x1200</button>
      </div>
      <div class="rng-row" style="margin-top:4px">
        <span>Custom:</span>
        <input type="number" id="bm-w" value="1920" style="width:50px">x<input type="number" id="bm-h" value="1080" style="width:50px">
        <button class="bs" onclick="openBeamer(gv('bm-w'),gv('bm-h'))" style="font-size:.65rem;padding:3px 8px">Open</button>
      </div>
    </div>
  </div>
</div>
<script>
const DS='';
let _t=null;
const wfCv=document.getElementById('waveform'),wfCtx=wfCv.getContext('2d');
const spCv=document.getElementById('spectrum'),spCtx=spCv.getContext('2d');

// ─── Audio ───
let audioCtx=null,analyser=null,audioOn=false,audioStream=null;
let freqData=null,timeData=null;
let bass=0,mid=0,treble=0,beat=false,lastBass=0,beatStrength=0,bassFloor=0;

function toggleAudio(){
  const btn=document.getElementById('audio-btn');
  if(audioOn){audioOn=false;btn.classList.remove('on');btn.textContent='Enable Audio';
    if(audioStream)audioStream.getTracks().forEach(t=>t.stop());
    if(audioCtx)audioCtx.close();audioCtx=null;analyser=null;
    ['aud-bass','aud-mid','aud-high','aud-beat'].forEach(id=>{const el=document.getElementById(id);if(el)el.textContent=el.textContent.split(' ')[0]+' 0.00'});
    return}
  navigator.mediaDevices.getUserMedia({audio:true}).then(stream=>{
    audioStream=stream;audioCtx=new AudioContext();analyser=audioCtx.createAnalyser();
    analyser.fftSize=512;analyser.smoothingTimeConstant=0.85;
    audioCtx.createMediaStreamSource(stream).connect(analyser);
    freqData=new Uint8Array(analyser.frequencyBinCount);
    timeData=new Uint8Array(analyser.fftSize);
    audioOn=true;btn.classList.add('on');btn.textContent='Audio ON';
  }).catch(()=>{})
}

function updateAudio(){
  if(!audioOn||!analyser)return;
  analyser.getByteFrequencyData(freqData);
  analyser.getByteTimeDomainData(timeData);
  const avg=(a,s,e)=>{let v=0;for(let i=s;i<e;i++)v+=a[i];return v/((e-s)*255)};
  const bassRaw=avg(freqData,0,8),midRaw=avg(freqData,8,40),trebleRaw=avg(freqData,40,80);
  bassFloor=bassFloor*0.92+bassRaw*0.08;
  const transient=Math.max(0,bassRaw-bassFloor);
  beatStrength=Math.max(transient*2.4,Math.max(0,bassRaw-lastBass)*1.6,beatStrength*0.88);
  bass=bass*0.72+bassRaw*0.28;
  mid=mid*0.72+midRaw*0.28;
  treble=treble*0.72+trebleRaw*0.28;
  beat=beatStrength>0.18;
  lastBass=bassRaw;
  // Draw waveform
  wfCtx.fillStyle='#111';wfCtx.fillRect(0,0,340,40);
  wfCtx.strokeStyle='rgba(247,147,26,0.6)';wfCtx.lineWidth=1;wfCtx.beginPath();
  for(let i=0;i<timeData.length;i++){const x=i/timeData.length*340,y=(timeData[i]/255)*40;
    i===0?wfCtx.moveTo(x,y):wfCtx.lineTo(x,y)}
  wfCtx.stroke();
  // Bass bar
  wfCtx.fillStyle=beat?'#f7931a':'rgba(247,147,26,0.3)';
  wfCtx.fillRect(0,58,Math.min(1,bass+beatStrength*0.25)*340,2);
  // Spectrum
  if(freqData){
    spCtx.fillStyle='#111';spCtx.fillRect(0,0,340,40);
    const bars=64,bw=340/bars;
    for(let i=0;i<bars;i++){
      const v=freqData[i]/255;const h=v*38;
      spCtx.fillStyle=`hsl(${30+i/bars*120},80%,${30+v*40}%)`;
      spCtx.fillRect(i*bw,40-h,bw-1,h)}
  }
  document.getElementById('aud-bass').textContent='BASS '+bass.toFixed(2);
  document.getElementById('aud-mid').textContent='MID '+mid.toFixed(2);
  document.getElementById('aud-high').textContent='HIGH '+treble.toFixed(2);
  document.getElementById('aud-beat').textContent='BEAT '+Math.min(1,beatStrength).toFixed(2);
}

// ─── FX state (shared with fullscreen via localStorage) ───
const FX_VERSION='cinema-v1';
if(localStorage.getItem('zapviz_fx_version')!==FX_VERSION){
  ['zapviz_fx','zapviz_fxp','zapviz_fxmin','zapviz_fxmax','zapviz_fxmix','zapviz_auto',
   'zapviz_hues','zapviz_huespeed','zapviz_huebass'].forEach(k=>localStorage.removeItem(k));
  localStorage.setItem('zapviz_fx_version',FX_VERSION);
}
const fx={pulse:true,flash:true,hue:false,shake:false,bloom:true,wave:false,vignette:true,strobe:false,mirror:false,invert:false};
const fxp={pulse:28,flash:14,hue:0,shake:18,bloom:46,wave:24,vignette:68,strobe:18,invert:20};
const fxMin={pulse:4,flash:0,hue:0,shake:0,bloom:28,wave:0,vignette:42,strobe:0,invert:0};
const fxMax={pulse:42,flash:30,hue:360,shake:34,bloom:72,wave:44,vignette:86,strobe:24,invert:28};
let autoMode=false;
const fxKeys=['pulse','flash','hue','shake','bloom','wave','vignette','strobe','invert'];

// Color wheel: 16 hues, toggle on/off
const HUE_COUNT=16;
const activeHues=new Array(HUE_COUNT).fill(false);
function buildColorWheel(){
  const cw=document.getElementById('color-wheel');cw.innerHTML='';
  for(let i=0;i<HUE_COUNT;i++){
    const h=Math.round(i*360/HUE_COUNT);
    const dot=document.createElement('div');dot.className='cw-dot';
    dot.style.background='hsl('+h+',80%,50%)';dot.style.color='hsl('+h+',80%,50%)';
    dot.dataset.idx=i;
    if(activeHues[i])dot.classList.add('on');
    dot.onclick=()=>{activeHues[i]=!activeHues[i];dot.classList.toggle('on');saveFx()};
    cw.appendChild(dot);
  }
}
function toggleAllColors(){const any=activeHues.some(v=>v);activeHues.fill(!any);refreshDots();saveFx()}
function clearAllColors(){activeHues.fill(false);refreshDots();saveFx()}
function refreshDots(){document.querySelectorAll('.cw-dot').forEach((d,i)=>{d.classList.toggle('on',activeHues[i])})}
function togFx(btn,name){fx[name]=!fx[name];btn.classList.toggle('on');saveFx()}
function togAuto(){autoMode=!autoMode;document.getElementById('auto-mode').classList.toggle('on');saveFx()}
function saveFx(){
  fxKeys.forEach(k=>{
    const sl=document.getElementById('mp-'+k);if(sl){fxp[k]=parseInt(sl.value);const vEl=document.getElementById('mv-'+k);if(vEl)vEl.textContent=sl.value}
    const mn=document.getElementById('mn-'+k);if(mn)fxMin[k]=parseInt(mn.value);
    const mx=document.getElementById('mx-'+k);if(mx)fxMax[k]=parseInt(mx.value);
  });
  localStorage.setItem('zapviz_fx',JSON.stringify(fx));
  localStorage.setItem('zapviz_fxp',JSON.stringify(fxp));
  localStorage.setItem('zapviz_fxmin',JSON.stringify(fxMin));
  localStorage.setItem('zapviz_fxmax',JSON.stringify(fxMax));
  localStorage.setItem('zapviz_fxmix',document.getElementById('fxmix').value);
  localStorage.setItem('zapviz_auto',autoMode?'1':'0');
  localStorage.setItem('zapviz_apspeed',document.getElementById('ap-speed').value);
  localStorage.setItem('zapviz_hues',JSON.stringify(activeHues));
  const hSpd=document.getElementById('hue-speed');
  if(hSpd){localStorage.setItem('zapviz_huespeed',hSpd.value);const v=document.getElementById('hue-speed-v');if(v)v.textContent=hSpd.value}
  const hBass=document.getElementById('hue-bass');
  if(hBass){localStorage.setItem('zapviz_huebass',hBass.value);const v=document.getElementById('hue-bass-v');if(v)v.textContent=hBass.value}
}
// Restore saved state on load
try{const sf=JSON.parse(localStorage.getItem('zapviz_fx'));if(sf)Object.assign(fx,sf)}catch{}
try{const sp=JSON.parse(localStorage.getItem('zapviz_fxp'));if(sp)Object.assign(fxp,sp)}catch{}
try{const sn=JSON.parse(localStorage.getItem('zapviz_fxmin'));if(sn)Object.assign(fxMin,sn)}catch{}
try{const sx=JSON.parse(localStorage.getItem('zapviz_fxmax'));if(sx)Object.assign(fxMax,sx)}catch{}
autoMode=localStorage.getItem('zapviz_auto')==='1';
if(autoMode)document.getElementById('auto-mode').classList.add('on');
Object.keys(fx).forEach(k=>{const btn=document.getElementById('mt-'+k);if(btn){if(fx[k])btn.classList.add('on');else btn.classList.remove('on')}});
fxKeys.forEach(k=>{
  const sl=document.getElementById('mp-'+k);if(sl){sl.value=fxp[k];const vEl=document.getElementById('mv-'+k);if(vEl)vEl.textContent=fxp[k]}
  const mn=document.getElementById('mn-'+k);if(mn)mn.value=fxMin[k];
  const mx=document.getElementById('mx-'+k);if(mx)mx.value=fxMax[k];
});
{const m=localStorage.getItem('zapviz_fxmix');if(m){document.getElementById('fxmix').value=m;document.getElementById('fxmix-v').value=m+'%'}}
{const s=localStorage.getItem('zapviz_apspeed');if(s){document.getElementById('ap-speed').value=s;document.getElementById('ap-speed-v').value=s+'s'}}
try{const sh=JSON.parse(localStorage.getItem('zapviz_hues'));if(sh&&sh.length===HUE_COUNT)sh.forEach((v,i)=>{activeHues[i]=v})}catch{}
{const hs=localStorage.getItem('zapviz_huespeed');if(hs){document.getElementById('hue-speed').value=hs;document.getElementById('hue-speed-v').textContent=hs}}
{const hb=localStorage.getItem('zapviz_huebass');if(hb){document.getElementById('hue-bass').value=hb;document.getElementById('hue-bass-v').textContent=hb}}
buildColorWheel();
syncFxUi();

// Audio viz loop (lightweight, no canvas frame rendering)
function vizLoop(){updateAudio();requestAnimationFrame(vizLoop)}
vizLoop();

// ─── Controls ───
function gv(id){return document.getElementById(id).value}
function setVal(id,raw,scale,digits){
  document.getElementById(id).value=Math.round(raw*scale);
  document.getElementById(id+'-v').value=raw.toFixed(digits);
}
function syncFxUi(){
  Object.keys(fx).forEach(k=>{
    const btn=document.getElementById('mt-'+k);
    if(btn)btn.classList.toggle('on',!!fx[k]);
  });
  fxKeys.forEach(k=>{
    const sl=document.getElementById('mp-'+k);
    if(sl){sl.value=fxp[k];const v=document.getElementById('mv-'+k);if(v)v.textContent=fxp[k]}
    const mn=document.getElementById('mn-'+k);if(mn)mn.value=fxMin[k];
    const mx=document.getElementById('mx-'+k);if(mx)mx.value=fxMax[k];
  });
  document.getElementById('auto-mode').classList.toggle('on',autoMode);
  document.getElementById('fxmix-v').value=document.getElementById('fxmix').value+'%';
}

function applyPreset(name){
  const presets={
    speed:{
      label:'Speed',
      feed:{feedback:0.48,noise:0.006,guidance:1.00,delta:0.35},
      fxmix:28,auto:false,
      toggles:{pulse:true,flash:false,hue:false,shake:false,bloom:true,wave:false,vignette:true,strobe:false,mirror:false,invert:false},
      power:{pulse:20,flash:8,hue:0,shake:8,bloom:36,wave:10,vignette:62,strobe:8,invert:8},
      min:{pulse:3,flash:0,shake:0,bloom:22,wave:0,vignette:44,strobe:0,invert:0},
      max:{pulse:28,flash:16,shake:12,bloom:52,wave:18,vignette:76,strobe:8,invert:10},
      hues:[false,false,false,true,true,true,false,false,false,false,false,false,false,false,false,false]
    },
    balanced:{
      label:'Balanced',
      feed:{feedback:0.60,noise:0.015,guidance:1.20,delta:0.50},
      fxmix:46,auto:false,
      toggles:{pulse:true,flash:true,hue:false,shake:false,bloom:true,wave:false,vignette:true,strobe:false,mirror:false,invert:false},
      power:{pulse:28,flash:14,hue:0,shake:18,bloom:46,wave:24,vignette:68,strobe:18,invert:20},
      min:{pulse:4,flash:0,shake:0,bloom:28,wave:0,vignette:42,strobe:0,invert:0},
      max:{pulse:42,flash:30,shake:34,bloom:72,wave:44,vignette:86,strobe:24,invert:28},
      hues:[false,false,true,true,true,false,false,false,false,false,false,false,false,false,false,false]
    },
    music:{
      label:'Music Video',
      feed:{feedback:0.63,noise:0.02,guidance:1.10,delta:0.55},
      fxmix:64,auto:true,
      toggles:{pulse:true,flash:true,hue:true,shake:false,bloom:true,wave:true,vignette:true,strobe:false,mirror:false,invert:false},
      power:{pulse:42,flash:24,hue:0,shake:20,bloom:56,wave:44,vignette:62,strobe:20,invert:18},
      min:{pulse:16,flash:4,shake:0,bloom:34,wave:18,vignette:34,strobe:0,invert:0},
      max:{pulse:62,flash:42,shake:28,bloom:82,wave:64,vignette:82,strobe:26,invert:24},
      hues:new Array(16).fill(true)
    },
    lock:{
      label:'Seed Lock',
      feed:{feedback:0.35,noise:0.0,guidance:1.00,delta:0.40},
      fxmix:24,auto:false,
      toggles:{pulse:true,flash:false,hue:false,shake:false,bloom:false,wave:false,vignette:true,strobe:false,mirror:false,invert:false},
      power:{pulse:16,flash:6,hue:0,shake:6,bloom:24,wave:8,vignette:76,strobe:8,invert:8},
      min:{pulse:2,flash:0,shake:0,bloom:12,wave:0,vignette:58,strobe:0,invert:0},
      max:{pulse:24,flash:12,shake:10,bloom:36,wave:10,vignette:92,strobe:8,invert:10},
      hues:new Array(16).fill(false)
    }
  };
  const preset=presets[name];
  if(!preset)return;
  setVal('fb',preset.feed.feedback,100,2);
  setVal('ns',preset.feed.noise,1000,3);
  setVal('gs',preset.feed.guidance,100,2);
  setVal('dt',preset.feed.delta,100,2);
  document.getElementById('fxmix').value=preset.fxmix;
  Object.assign(fx,preset.toggles);
  Object.assign(fxp,preset.power);
  Object.assign(fxMin,preset.min||{});
  Object.assign(fxMax,preset.max||{});
  activeHues.splice(0,activeHues.length,...preset.hues);
  autoMode=!!preset.auto;
  refreshDots();
  syncFxUi();
  saveFx();
  lv();
  document.getElementById('zap-result').textContent='Preset: '+preset.label;
}

async function zap(){
  const p=gv('pr'),theme=gv('theme');if(!p)return;
  const fullPrompt=theme?p+', '+theme+' style':p;
  document.getElementById('zap-result').textContent='transforming...';
  const r=await fetch('/api/zap',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:fullPrompt})});
  const d=await r.json();
  document.getElementById('zap-result').textContent=(d.seed==='api'?'[FLUX] ':'')+( d.prompt||d.reason||'error');
  document.getElementById('pr').value='';
}

function lv(){
  const fb=gv('fb')/100,ns=gv('ns')/1000,gs=gv('gs')/100,dt=gv('dt')/100;
  document.getElementById('fb-v').value=fb.toFixed(2);
  document.getElementById('ns-v').value=ns.toFixed(3);
  document.getElementById('gs-v').value=gs.toFixed(2);
  document.getElementById('dt-v').value=dt.toFixed(2);
  clearTimeout(_t);_t=setTimeout(()=>{
    fetch('/api/feed',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({feedback:fb,noise:ns,guidance:gs,delta:dt})}).catch(console.error)},500)
}

// Edit value field → update slider
function fromVal(id,scale){
  const v=parseFloat(document.getElementById(id+'-v').value)||0;
  document.getElementById(id).value=Math.round(v*scale);lv()
}

// ─── Randomize timer ───
let rndTimers={};
function toggleRnd(id){
  const on=document.getElementById(id+'-rnd').checked;
  if(on){
    runRnd(id);
  } else {
    clearTimeout(rndTimers[id]);delete rndTimers[id];
  }
}
function runRnd(id){
  if(!document.getElementById(id+'-rnd').checked)return;
  const mn=document.getElementById(id+'-min').value/100;
  const mx=document.getElementById(id+'-max').value/100;
  const sec=parseInt(document.getElementById(id+'-sec').value)||30;
  const v=mn+Math.random()*(mx-mn);
  const scale=id==='ns'?1000:100;
  document.getElementById(id).value=Math.round(v*scale);lv();
  rndTimers[id]=setTimeout(()=>runRnd(id),sec*1000);
}

async function setNeg(){
  const n=gv('neg');
  await fetch(DS+'/api/negative',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:n})});
  document.getElementById('zap-result').textContent='Negative set';
}

async function setPrefix(){
  const p=gv('sdpfx');
  await fetch('/api/sd_prefix',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prefix:p})});
  document.getElementById('zap-result').textContent=p?'Prefix: '+p:'Prefix cleared';
}

async function loadStyle(){
  try{const r=await fetch('/api/prompt_style');const d=await r.json();
    document.getElementById('style-rules').value=d.style||'';
    document.getElementById('content-filter').checked=!!d.filter}catch{}}
async function saveStyle(){
  const style=document.getElementById('style-rules').value;
  const filter=document.getElementById('content-filter').checked;
  try{await fetch('/api/prompt_style',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({style,filter})});
    document.getElementById('zap-result').textContent='Style rules saved'+(filter?' (filter ON)':'')}catch{}}
loadStyle();

async function logo600prompt(){
  document.getElementById('zap-result').textContent='Sending 600B logo as seed...';
  try{await fetch('/api/logo',{method:'POST'});
    document.getElementById('zap-result').textContent='600B logo sent as prompt image'}
  catch(e){document.getElementById('zap-result').textContent='error: '+e.message}
}
function logo600overlay(){
  localStorage.setItem('zapviz_logo','overlay');
  document.getElementById('zap-result').textContent='600B overlay triggered (60s)';
}

async function sdOverride(){
  const p=gv('sdpr');if(!p)return;
  await fetch(DS+'/api/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:p})});
  document.getElementById('zap-result').textContent='SD: '+p;
}

async function saveFrame(){await fetch('/api/save_frame',{method:'POST'});
  document.getElementById('zap-result').textContent='Frame saved to gallery';pvLoadGallery()}

// ─── Preview gallery browsing ───
let _pvGallery=[],_pvIdx=-1,_pvFile='';
window._pvBrowsing=false;
let _activeBuildFilename='';

async function pvLoadGallery(){
  try{const r=await fetch('/api/gallery');const d=await r.json();
    _pvGallery=(d.gallery||[]).slice().reverse();
    // Every zap appends to the gallery, which shifts every index. Re-anchor on the
    // filename so the viewer keeps showing the picture the user is looking at.
    if(window._pvBrowsing&&_pvFile){
      const i=_pvGallery.findIndex(e=>e.filename===_pvFile);
      if(i>=0){_pvIdx=i;document.getElementById('pv-counter').textContent=(i+1)+'/'+_pvGallery.length}
    }
  }catch{}}
pvLoadGallery();setInterval(pvLoadGallery,10000);

function setPreviewFromEntry(entry,label){
  const img=document.getElementById('live-preview');
  const promptEl=document.getElementById('live-prompt');
  const counterEl=document.getElementById('pv-counter');
  if(entry&&entry.filename){
    img.src='/gallery/'+entry.filename;
    promptEl.textContent=entry.prompt||entry.raw_prompt||entry.filename;
    counterEl.textContent=label||'active';
    _activeBuildFilename=entry.filename;
  } else {
    img.src='/test_images/black.png';
    promptEl.textContent='No active gallery build';
    counterEl.textContent='idle';
    _activeBuildFilename='';
  }
}

async function pollActiveBuild(){
  if(window._pvBrowsing)return;
  try{
    const r=await fetch('/api/active_build');
    const d=await r.json();
    const entry=d.entry||null;
    if(entry&&entry.filename===_activeBuildFilename)return;
    setPreviewFromEntry(entry,'active');
  }catch{}
}

function pvShowIdx(){
  if(!_pvGallery.length)return;
  if(_pvIdx<0)_pvIdx=_pvGallery.length-1;
  if(_pvIdx>=_pvGallery.length)_pvIdx=0;
  const e=_pvGallery[_pvIdx];
  _pvFile=e.filename;
  setPreviewFromEntry(e,(_pvIdx+1)+'/'+_pvGallery.length);
  window._pvBrowsing=true;
}
// Step through the cached list. Reloading first made every click race a gallery
// fetch, so arrows landed on whatever the list looked like after the reload.
function pvNext(){if(_pvGallery.length){_pvIdx++;pvShowIdx()}}
function pvPrev(){if(_pvGallery.length){_pvIdx--;pvShowIdx()}}
function pvLive(){
  window._pvBrowsing=false;_pvIdx=-1;_pvFile='';
  const lp=document.getElementById('live-preview');
  if(lp)lp.src=DS+'/frame?t='+Date.now();  // restore now, not on the next 3s poll
  document.getElementById('pv-counter').textContent='live';
}
// Clicking the picture used to advance the gallery, so inspecting a frame moved
// it. Now it just returns to the live view when browsing.
function pvClick(){if(window._pvBrowsing)pvLive()}
async function pvReplay(){
  if(!window._pvBrowsing||!_pvGallery[_pvIdx])return;
  const e=_pvGallery[_pvIdx];
  await fetch('/api/replay',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({filename:e.filename})});
  document.getElementById('zap-result').textContent='Replay: '+(e.prompt||e.filename);
  pvLive();
}
async function pvDelete(){
  if(!window._pvBrowsing||!_pvGallery[_pvIdx])return;
  const e=_pvGallery[_pvIdx];
  if(!confirm('Delete '+e.filename+'?'))return;
  await fetch('/api/gallery/delete',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({filename:e.filename})});
  _pvFile='';  // the anchor is gone; let the index decide which frame shows next
  await pvLoadGallery();
  if(_pvIdx>=_pvGallery.length)_pvIdx=_pvGallery.length-1;
  if(_pvGallery.length)pvShowIdx();else pvLive();
}

async function poll(){try{
  const r=await fetch('/api/stream_status');const d=await r.json();
  if(d.ready){
    const fpsText=(d.fps||0)+' FPS';
    document.getElementById('nav-fps').textContent=fpsText;
    document.getElementById('nav-fps').style.color='#0a0';
    // Live slider sync
    document.getElementById('fb').value=Math.round((d.feedback||0.6)*100);
    document.getElementById('ns').value=Math.round((d.noise||0.015)*1000);
    document.getElementById('gs').value=Math.round((d.guidance_scale||1.2)*100);
    document.getElementById('dt').value=Math.round((d.delta||0.5)*100);
    document.getElementById('fb-v').value=(d.feedback||0.6).toFixed(2);
    document.getElementById('ns-v').value=(d.noise||0.015).toFixed(3);
    document.getElementById('gs-v').value=(d.guidance_scale||1.2).toFixed(2);
    document.getElementById('dt-v').value=(d.delta||0.5).toFixed(2);
    document.getElementById('cur-prompt').textContent=d.prompt||'';
    // System panel
    document.getElementById('sys-fps').textContent=fpsText;
    document.getElementById('sys-prompt').textContent=d.prompt||'--';
    document.getElementById('sys-fb').textContent=(d.feedback||0).toFixed(2);
    document.getElementById('sys-ns').textContent=(d.noise||0).toFixed(3);
    // Live preview: show stream frame unless user is browsing gallery
    if(!window._pvBrowsing){
      const lp=document.getElementById('live-preview');
      if(lp)lp.src=DS+'/frame?t='+Date.now();
      const lpTxt=document.getElementById('live-prompt');
      if(lpTxt)lpTxt.textContent=d.prompt||'--';
      document.getElementById('pv-counter').textContent='live';
    }
  } else {
    document.getElementById('nav-fps').textContent='OFFLINE';
    document.getElementById('nav-fps').style.color='#a00';
    document.getElementById('sys-fps').textContent='OFFLINE';
  }
}catch{document.getElementById('nav-fps').textContent='ERR'}}

document.getElementById('pr').addEventListener('keydown',e=>{if(e.key==='Enter')zap()});
document.getElementById('theme').addEventListener('keydown',e=>{if(e.key==='Enter')zap()});
document.getElementById('sdpr').addEventListener('keydown',e=>{if(e.key==='Enter')sdOverride()});
document.getElementById('neg').addEventListener('keydown',e=>{if(e.key==='Enter')setNeg()});

// ─── Docker + System ───
async function reloadServer(){
  if(!confirm('Reload Python server? UI will reconnect in ~3s.'))return;
  try{await fetch('/api/reload',{method:'POST'})}catch{}
  document.getElementById('model-status').textContent='Server restarting...';
  document.getElementById('model-status').style.color='var(--o)';
  // Poll until server is back
  const check=setInterval(async()=>{
    try{const r=await fetch('/api/stream_status');if(r.ok){
      clearInterval(check);location.reload()}}catch{}
  },2000);
}
async function dockerCmd(action){
  document.getElementById('sys-docker').textContent=action+'ing...';
  try{const r=await fetch('/api/docker/'+action,{method:'POST'});const d=await r.json();
    pollDocker()}
  catch(e){document.getElementById('sys-docker').textContent='error'}
}
async function killContainer(name){
  if(!confirm('Kill and remove container "'+name+'"?'))return;
  try{await fetch('/api/docker/kill',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name})});pollDocker()}catch{}
}
async function pollDocker(){
  try{const r=await fetch('/api/docker/status');const d=await r.json();
    const s=d.status;
    document.getElementById('sys-docker').textContent=s;
    document.getElementById('sys-docker').style.color=s==='running'?'#0a0':'#a00';
    document.getElementById('nav-docker').textContent=s==='running'?'Docker OK':'Docker OFF';
    document.getElementById('nav-docker').style.color=s==='running'?'#0a0':'#a00'}catch{}
  // Container list
  try{const r=await fetch('/api/docker/containers');const d=await r.json();
    const el=document.getElementById('docker-list');
    if(!d.containers||!d.containers.length){el.innerHTML='<span style="color:#555">No containers</span>';return}
    el.innerHTML='';d.containers.forEach(c=>{
      const up=c.status.toLowerCase().startsWith('up');
      const row=document.createElement('div');row.style.cssText='display:flex;align-items:center;gap:6px;padding:2px 0';
      row.innerHTML='<span style="color:'+(up?'#0a0':'#a00')+'">●</span>'+
        '<span style="flex:1;color:var(--t)">'+c.name+'</span>'+
        '<span style="color:#555;font-size:.55rem">'+c.status+'</span>';
      const kb=document.createElement('button');kb.className='bd';kb.textContent='Kill';
      kb.style.cssText='font-size:.5rem;padding:0 4px;line-height:1.4';
      kb.onclick=()=>killContainer(c.name);
      row.appendChild(kb);el.appendChild(row)})}catch{}}
async function pollModel(){
  try{const r=await fetch('/api/current_model');const d=await r.json();
    document.getElementById('nav-model').textContent=d.label||'--';
    document.getElementById('sys-model').textContent=d.label||'--'}catch{}}

// ─── Prompt Drift Toggle ───
function toggleDrift(){
  const on=document.getElementById('drift-on').checked;
  const sec=parseInt(document.getElementById('drift-sec').value)||60;
  // Sync the other drift UI
  const d2=document.getElementById('drift-on2');if(d2)d2.checked=on;
  const s2=document.getElementById('drift-sec2');if(s2)s2.value=sec;
  fetch('/api/drift',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({enabled:on,interval:sec})}).catch(()=>{});
}
function toggleDrift2(){
  const on=document.getElementById('drift-on2').checked;
  const sec=parseInt(document.getElementById('drift-sec2').value)||60;
  // Sync the other drift UI
  const d1=document.getElementById('drift-on');if(d1)d1.checked=on;
  const s1=document.getElementById('drift-sec');if(s1)s1.value=sec;
  fetch('/api/drift',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({enabled:on,interval:sec})}).catch(()=>{});
}

async function loadModels(){
  try{const r=await fetch('/api/models');const d=await r.json();
    const cur=await fetch('/api/current_model').then(r=>r.json()).catch(()=>({}));
    const sel=document.getElementById('model-select');
    sel.innerHTML='<option value="">-- select model --</option>';
    Object.entries(d.models).forEach(([k,info])=>{
      const label=typeof info==='string'?info:info.label;
      const ok=typeof info==='object'?info.downloaded:true;
      const opt=document.createElement('option');opt.value=k;
      opt.textContent=label+(ok?'':' [not downloaded]');
      if(cur.label===label){opt.selected=true;opt.textContent='● '+label}
      if(!ok)opt.style.color='#666';
      sel.appendChild(opt)})}catch{}}

function switchSelectedModel(){
  const sel=document.getElementById('model-select');
  const name=sel.value;if(!name)return;
  const el=document.getElementById('model-status');
  el.textContent='Switching... (TensorRT ~2-5 min)';el.style.color='var(--o)';
  fetch('/api/docker/switch_model',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model:name})}).then(r=>r.json()).then(d=>{
    el.textContent=d.status==='switching'?'Building: '+d.label:d.reason||d.detail||d.status;
    if(d.label)document.getElementById('nav-model').textContent=d.label+' (building...)'
  }).catch(e=>{el.textContent='error: '+e.message});
}

function openBeamer(w,h){
  const win=window.open('/fullscreen?w='+w+'&h='+h,'ZapViz_Beamer','width='+w+',height='+h+',menubar=no,toolbar=no,location=no,status=no');
  if(win)setTimeout(()=>{try{win.document.documentElement.requestFullscreen()}catch{}},1000);
}

async function replayPayment(prompt,sats){
  try{const r=await fetch('/api/zap',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt,sats})});
    const d=await r.json();document.getElementById('zap-result').textContent=d.status==='ok'?'Replayed: '+prompt:'Replay failed'}catch(e){document.getElementById('zap-result').textContent='Replay error'}}

let knownZaps=0;
async function pollPayments(){
  try{const r=await fetch('/api/payments');const d=await r.json();
    document.getElementById('zap-stats').textContent=d.total_sats+' sats / '+d.total_zaps+' zaps';
    const feed=document.getElementById('pay-feed');feed.innerHTML='';
    d.payments.forEach(p=>{
      const div=document.createElement('div');div.className='pay-item';
      const ago=Math.round((Date.now()/1000-p.timestamp)/60);
      const s=document.createElement('span');s.className='sats';s.textContent=p.sats+' sats';
      const m=document.createElement('span');m.className='memo';m.textContent=p.prompt;
      const t=document.createElement('span');t.className='time';t.textContent=ago<1?'now':ago+'m ago';
      const btn=document.createElement('button');btn.className='replay';btn.textContent='\u25B6';
      btn.onclick=()=>replayPayment(p.prompt,p.sats);
      div.appendChild(s);div.appendChild(m);div.appendChild(t);div.appendChild(btn);
      feed.appendChild(div)});
    // Notify fullscreen of new zaps via localStorage
    if(d.total_zaps>knownZaps&&knownZaps>0){
      const newest=d.payments[0];
      localStorage.setItem('zapviz_lastzap',JSON.stringify({count:d.total_zaps,sats:newest.sats,memo:newest.prompt}))
    }
    knownZaps=d.total_zaps}catch{}}

// Load prefix on startup
fetch('/api/sd_prefix').then(r=>r.json()).then(d=>{if(d.prefix)document.getElementById('sdpfx').value=d.prefix}).catch(()=>{});

setInterval(poll,3000);poll();
setInterval(pollPayments,10000);pollPayments();
setInterval(pollDocker,30000);pollDocker();
setInterval(pollModel,60000);pollModel();loadModels();
</script></body></html>"""


# ─── FULLSCREEN ───

FULLSCREEN_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZapViz Fullscreen</title>
<style>
*{margin:0;padding:0}body{background:#000;overflow:hidden;cursor:none}
body:hover{cursor:default}

/* Center image — smooth transitions on ALL properties */
#main{position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);
  height:94vh;width:auto;max-width:94vw;object-fit:contain;z-index:1;
  filter:contrast(1.04) saturate(1.08) brightness(1.02);
  transition:filter 0.18s ease-out,transform 0.14s ease-out,left 0.1s ease-out,top 0.1s ease-out;
  will-change:transform,filter,left,top}

#grade{position:fixed;inset:0;z-index:2;pointer-events:none;opacity:.28;
  background:
    radial-gradient(circle at 50% 48%,transparent 0 38%,rgba(0,0,0,.25) 73%,rgba(0,0,0,.65) 100%),
    radial-gradient(circle at 22% 20%,rgba(247,147,26,.23),transparent 34%),
    radial-gradient(circle at 78% 72%,rgba(0,152,255,.12),transparent 30%),
    linear-gradient(180deg,rgba(255,190,90,.08),rgba(0,0,0,.06));
  mix-blend-mode:soft-light;transition:opacity .25s ease-out}
#grain{position:fixed;inset:-20%;z-index:5;pointer-events:none;opacity:.045;
  background-image:
    radial-gradient(circle at 20% 30%,rgba(255,255,255,.45) 0 1px,transparent 1.4px),
    radial-gradient(circle at 80% 70%,rgba(255,255,255,.25) 0 1px,transparent 1.3px);
  background-size:7px 7px,11px 11px;mix-blend-mode:overlay;
  animation:grainMove .7s steps(2,end) infinite}
@keyframes grainMove{0%{transform:translate3d(0,0,0)}50%{transform:translate3d(-2%,1%,0)}100%{transform:translate3d(1%,-2%,0)}}

/* Vignette overlay */
#vignette{position:fixed;top:0;left:0;width:100%;height:100%;z-index:2;pointer-events:none;
  background:radial-gradient(ellipse at center,transparent 40%,rgba(0,0,0,0.7) 100%)}

/* Beat flash overlay */
#flash{position:fixed;top:0;left:0;width:100%;height:100%;z-index:3;pointer-events:none;
  background:rgba(247,147,26,0);transition:background 0.08s ease-out}

/* Waveform canvas — center screen, 2/3 height */
#wave{position:fixed;top:16.5%;left:0;width:100%;height:67vh;z-index:4;pointer-events:none}

#hud{position:fixed;top:0;left:0;right:0;padding:10px 16px;display:flex;justify-content:space-between;
  opacity:0;transition:opacity .3s;pointer-events:none;z-index:10}
body:hover #hud{opacity:1}
#hud span{color:rgba(247,147,26,.5);font-family:monospace;font-size:.8rem}
#prompt-display{position:fixed;bottom:10vh;left:50%;transform:translateX(-50%);color:rgba(247,147,26,.4);
  font-family:'Segoe UI',sans-serif;font-size:1rem;letter-spacing:1px;opacity:0;transition:opacity 1s;
  text-shadow:0 0 10px rgba(0,0,0,.8);pointer-events:none;z-index:5;text-align:center;max-width:80vw}
#prompt-display.show{opacity:1}
</style></head><body>
<!-- Main center image: direct MJPEG, full speed -->
<img id="main" src="">
<!-- Overlays -->
<div id="grade"></div>
<div id="vignette"></div>
<div id="flash"></div>
<canvas id="wave" width="1920" height="720"></canvas>
<div id="grain"></div>
<img id="logo600" src="/test_images/default.png" style="position:fixed;bottom:18px;left:18px;width:112px;height:112px;z-index:6;opacity:0.24;border-radius:50%;transition:all 1s;filter:drop-shadow(0 0 18px rgba(0,0,0,.75))">
<div id="logo-overlay" style="position:fixed;top:0;left:0;width:100%;height:100%;z-index:15;pointer-events:none;display:none;align-items:center;justify-content:center">
  <img src="/test_images/default.png" style="width:45vh;height:45vh;animation:logoPulse 2s ease-in-out infinite;filter:drop-shadow(0 0 40px rgba(247,147,26,0.6))">
</div>
<style>#logo-overlay{display:none}#logo-overlay.show{display:flex}
@keyframes logoPulse{0%,100%{transform:scale(1);opacity:0.7}50%{transform:scale(1.08);opacity:0.95}}</style>
<!-- Zap overlay: lightning bolt + text -->
<div id="zap-overlay" style="position:fixed;top:0;left:0;width:100%;height:100%;z-index:15;pointer-events:none;display:none;align-items:center;justify-content:center;flex-direction:column">
  <svg id="zap-bolt" viewBox="0 0 200 800" style="position:absolute;top:-5%;left:50%;transform:translateX(-50%);width:30vw;height:110vh;z-index:0;opacity:0">
    <path d="M100,0 L85,280 L130,300 L60,550 L120,560 L40,800" fill="none" stroke="#f7931a" stroke-width="4" stroke-linecap="round"
      style="filter:drop-shadow(0 0 20px #f7931a) drop-shadow(0 0 60px rgba(247,147,26,0.5))"
      stroke-dasharray="2000" stroke-dashoffset="2000"/>
    <path d="M100,0 L85,280 L130,300 L60,550 L120,560 L40,800" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"
      stroke-dasharray="2000" stroke-dashoffset="2000" style="filter:drop-shadow(0 0 8px #fff)"/>
  </svg>
  <div id="zap-text" style="font-family:'Segoe UI',sans-serif;font-size:12vh;font-weight:900;color:#f7931a;letter-spacing:8px;z-index:1;opacity:0;
    text-shadow:0 0 40px rgba(247,147,26,0.8),0 0 80px rgba(247,147,26,0.4),0 0 120px rgba(247,147,26,0.2)">ZAP</div>
  <div id="zap-sats" style="font-family:monospace;font-size:4vh;color:#fff;z-index:1;opacity:0;margin-top:1vh;
    text-shadow:0 0 20px rgba(247,147,26,0.6)"></div>
  <div id="zap-memo" style="font-family:'Segoe UI',sans-serif;font-size:2.2vh;color:rgba(255,255,255,0.7);z-index:1;opacity:0;margin-top:2vh;
    text-shadow:0 0 15px rgba(0,0,0,0.9);max-width:70vw;text-align:center;letter-spacing:1px"></div>
</div>
<style>
@keyframes boltStrike{0%{stroke-dashoffset:2000}100%{stroke-dashoffset:0}}
@keyframes boltGlow{0%{opacity:1;filter:drop-shadow(0 0 30px #f7931a) drop-shadow(0 0 80px rgba(247,147,26,0.6))}
  50%{opacity:0.6;filter:drop-shadow(0 0 15px #f7931a)}100%{opacity:0}}
@keyframes textSlam{0%{transform:scale(3);opacity:0}60%{transform:scale(0.9);opacity:1}80%{transform:scale(1.05)}100%{transform:scale(1);opacity:1}}
@keyframes textGlow{0%,100%{text-shadow:0 0 40px rgba(247,147,26,0.8),0 0 80px rgba(247,147,26,0.4)}
  50%{text-shadow:0 0 60px rgba(247,147,26,1),0 0 120px rgba(247,147,26,0.6),0 0 200px rgba(247,147,26,0.3)}}
@keyframes satsPop{0%{transform:scale(0);opacity:0}70%{transform:scale(1.2)}100%{transform:scale(1);opacity:1}}
@keyframes memoType{from{width:0}to{width:100%}}
@keyframes fadeUp{0%{opacity:1;transform:translateY(0)}100%{opacity:0;transform:translateY(-20px)}}
@keyframes imgPunch{0%{transform:translate(-50%,-50%) scale(1)}15%{transform:translate(-50%,-50%) scale(1.08)}30%{transform:translate(-50%,-50%) scale(0.97)}50%{transform:translate(-50%,-50%) scale(1.02)}100%{transform:translate(-50%,-50%) scale(1)}}
</style>
<div id="qr-box" style="position:fixed;bottom:18px;right:18px;z-index:6;text-align:center;opacity:0.58;transition:opacity .3s,transform .3s;filter:drop-shadow(0 0 18px rgba(0,0,0,.75))">
  <div style="color:#f7931a;font-size:.72rem;font-weight:900;font-family:'Segoe UI',sans-serif;letter-spacing:2px;text-shadow:0 0 10px rgba(0,0,0,.8);margin-bottom:4px">SCAN TO PROMPT</div>
  <img src="/api/qr" style="width:126px;height:126px;border-radius:8px;background:#fff;padding:5px;display:block;margin:0 auto">
  <div style="color:#f7931a;font-size:.78rem;font-weight:bold;font-family:monospace;margin-top:4px;text-shadow:0 0 10px rgba(0,0,0,.8)">21 SATS</div>
  <div style="color:rgba(255,255,255,.45);font-size:.52rem;font-family:'Segoe UI',sans-serif;margin-top:2px;text-shadow:0 0 8px rgba(0,0,0,.8)">PROMPT IN DESCRIPTION</div>
</div>
<style>#qr-box:hover{opacity:.92}@media(max-width:700px){#qr-box{transform:scale(.78);transform-origin:bottom right}#logo600{width:88px!important;height:88px!important;opacity:.2!important}}</style>
<div id="hud"><span id="info">-- FPS | Click for audio | F=fullscreen</span></div>
<div id="prompt-display"></div>
<script>
const DS='';
const main=document.getElementById('main');
const grade=document.getElementById('grade'),grain=document.getElementById('grain');
const flash=document.getElementById('flash');
const waveCv=document.getElementById('wave'),wCtx=waveCv.getContext('2d');
let currentPrompt='';
let bgRefreshTimer=null;

// Audio
let audioCtx=null,analyser=null,audioOn=false;
let freqData=null,timeData=null;
let bass=0,mid=0,treble=0,beat=false,lastBass=0,beatStrength=0,bassFloor=0;

// FX from control page
const FX_VERSION='cinema-v1';
if(localStorage.getItem('zapviz_fx_version')!==FX_VERSION){
  ['zapviz_fx','zapviz_fxp','zapviz_fxmin','zapviz_fxmax','zapviz_fxmix','zapviz_auto',
   'zapviz_hues','zapviz_huespeed','zapviz_huebass'].forEach(k=>localStorage.removeItem(k));
  localStorage.setItem('zapviz_fx_version',FX_VERSION);
}
let fx;try{fx=JSON.parse(localStorage.getItem('zapviz_fx'))}catch{}
if(!fx)fx={pulse:true,flash:true,hue:false,shake:false,bloom:true,wave:false,vignette:true,strobe:false,mirror:false,invert:false};
let fxp;try{fxp=JSON.parse(localStorage.getItem('zapviz_fxp'))}catch{}
if(!fxp)fxp={pulse:28,flash:14,hue:0,shake:18,bloom:46,wave:24,vignette:68,strobe:18,invert:20};
let fxMin;try{fxMin=JSON.parse(localStorage.getItem('zapviz_fxmin'))}catch{}
if(!fxMin)fxMin={pulse:4,flash:0,hue:0,shake:0,bloom:28,wave:0,vignette:42,strobe:0,invert:0};
let fxMax;try{fxMax=JSON.parse(localStorage.getItem('zapviz_fxmax'))}catch{}
if(!fxMax)fxMax={pulse:42,flash:30,hue:360,shake:34,bloom:72,wave:44,vignette:86,strobe:24,invert:28};
let autoMode=localStorage.getItem('zapviz_auto')==='1';
let apSpeed=parseInt(localStorage.getItem('zapviz_apspeed'))||25;
let activeHues=new Array(16).fill(false);
let hueSpeed=5;
let hueBass=0;
let mix=(parseInt(localStorage.getItem('zapviz_fxmix'))||46)/100;
setInterval(()=>{try{const f=JSON.parse(localStorage.getItem('zapviz_fx'));if(f)Object.assign(fx,f);
  const p=JSON.parse(localStorage.getItem('zapviz_fxp'));if(p)Object.assign(fxp,p);
  const mn=JSON.parse(localStorage.getItem('zapviz_fxmin'));if(mn)Object.assign(fxMin,mn);
  const mx=JSON.parse(localStorage.getItem('zapviz_fxmax'));if(mx)Object.assign(fxMax,mx);
  autoMode=localStorage.getItem('zapviz_auto')==='1';
  apSpeed=parseInt(localStorage.getItem('zapviz_apspeed'))||25;
  try{const ah=JSON.parse(localStorage.getItem('zapviz_hues'));if(ah&&ah.length===16)activeHues=ah}catch{}
  hueSpeed=parseInt(localStorage.getItem('zapviz_huespeed'))||5;
  hueBass=parseInt(localStorage.getItem('zapviz_huebass'))||0;
  mix=(parseInt(localStorage.getItem('zapviz_fxmix'))||46)/100}catch{}},1000);

// Auto-mode: compute current value for a param by drifting between min/max using audio + time
// Each param gets a unique phase offset so they don't all move in sync
const _autoPhase={pulse:0,flash:1.1,hue:2.3,shake:3.7,bloom:4.9,wave:5.3,vignette:0.7,strobe:6.1,invert:1.9};
function autoVal(key,audioLevel,t){
  if(!autoMode)return fxp[key];
  const mn=fxMin[key],mx=fxMax[key];
  const ph=_autoPhase[key]||0;
  // Blend audio reactivity with slow organic drift
  const drift=0.5+0.5*Math.sin(t*0.3+ph)+0.2*Math.sin(t*0.7+ph*2);
  const audio=audioLevel; // 0-1
  const blend=Math.max(0,Math.min(1,drift*0.6+audio*0.4));
  return mn+(mx-mn)*blend;
}

// Drop the MJPEG connection when the stream goes away, so a stale last frame
// does not sit on the wall pretending to be live.
function clearStreamImage(){
  if(main.src){main.src=''}
}

// Apply FX toggles to CSS
setInterval(()=>{
  const vig=document.getElementById('vignette');const _vt=Date.now()/1000;
  if(fx.vignette){vig.style.display='block';vig.style.opacity=(0.18+autoVal('vignette',0.5,_vt)/180)}else{vig.style.display='none'}
},500);

// Beamer resolution
const params=new URLSearchParams(location.search);
if(params.get('w'))document.documentElement.requestFullscreen().catch(()=>{});

function startAudio(){
  if(audioOn)return;
  navigator.mediaDevices.getUserMedia({audio:true}).then(stream=>{
    audioCtx=new AudioContext();analyser=audioCtx.createAnalyser();
    analyser.fftSize=512;analyser.smoothingTimeConstant=0.85;
    audioCtx.createMediaStreamSource(stream).connect(analyser);
    freqData=new Uint8Array(analyser.frequencyBinCount);
    timeData=new Uint8Array(analyser.fftSize);
    audioOn=true;
  }).catch(()=>{})
}

function audioLoop(){
  if(audioOn&&analyser){
    analyser.getByteFrequencyData(freqData);
    analyser.getByteTimeDomainData(timeData);
    const avg=(a,s,e)=>{let v=0;for(let i=s;i<e;i++)v+=a[i];return v/((e-s)*255)};
    const bassRaw=avg(freqData,0,8),midRaw=avg(freqData,8,40),trebleRaw=avg(freqData,40,80);
    bassFloor=bassFloor*0.92+bassRaw*0.08;
    const transient=Math.max(0,bassRaw-bassFloor);
    beatStrength=Math.max(transient*2.4,Math.max(0,bassRaw-lastBass)*1.6,beatStrength*0.88);
    bass=bass*0.72+bassRaw*0.28;
    mid=mid*0.72+midRaw*0.28;
    treble=treble*0.72+trebleRaw*0.28;
    beat=beatStrength>0.18;
    lastBass=bassRaw;
  } else {
    beat=false;
    beatStrength*=0.94;
    bass*=0.96;
    mid*=0.96;
    treble*=0.96;
  }

  // ─── Effects (work with AND without audio, time-based fallback) ───
  const t=Date.now()/1000;
  // Use audio values or organic time-based simulation
  const bVal=audioOn?Math.min(1,bass+beatStrength*0.2):0.25+0.2*Math.sin(t*0.7)+0.1*Math.sin(t*1.9);
  const mVal=audioOn?mid:0.3+0.15*Math.sin(t*0.4)+0.08*Math.sin(t*1.1);
  const tVal=audioOn?treble:0.2+0.1*Math.sin(t*1.3)+0.05*Math.sin(t*2.7);
  const drive=audioOn?Math.min(1,(bass*0.55+mid*0.3+treble*0.15)+beatStrength*0.25):Math.max(bVal,mVal*0.8);
  const bBeat=audioOn?beatStrength>0.18:(Math.sin(t*2.2)+Math.sin(t*3.1))>1.7;

  // Auto-mode resolves current values per-param
  const _p=autoVal('pulse',bVal,t);
  const _fl=autoVal('flash',bVal,t);
  // Hue: cycle through active colors from wheel
  const _activeIdxs=[];for(let i=0;i<16;i++)if(activeHues[i])_activeIdxs.push(i);
  let _hu=0;
  if(_activeIdxs.length>0){
    // Smooth cycling: speed slider controls how fast we move through active colors
    // Audio mid adds reactivity to the cycle position
    const cyclePos=(t*hueSpeed*0.1+mVal*2)%_activeIdxs.length;
    const idxA=Math.floor(cyclePos)%_activeIdxs.length;
    const idxB=(idxA+1)%_activeIdxs.length;
    const blend=cyclePos-Math.floor(cyclePos);
    const hA=_activeIdxs[idxA]*360/16;
    const hB=_activeIdxs[idxB]*360/16;
    // Shortest path interpolation around the wheel
    let diff=hB-hA;if(diff>180)diff-=360;if(diff<-180)diff+=360;
    _hu=hA+diff*blend;if(_hu<0)_hu+=360;
  }
  const _sh=autoVal('shake',bVal,t);
  const _bl=autoVal('bloom',tVal,t);
  const _st=autoVal('strobe',bVal,t);
  const _inv=autoVal('invert',bVal,t);

  // Pulse: scale image — 0-100 maps to 0-0.10 scale add
  const pAmt=_p/1800;
  const sc=fx.pulse?(1+Math.max(bVal,beatStrength)*pAmt*mix):1;
  const tx=fx.mirror?'scaleX(-1)':'';
  main.style.transform='translate(-50%,-50%) scale('+sc+') '+tx;

  // Shake: jitter position — 0-100 maps to 0-24 px
  if(fx.shake&&drive>0.22){
    const shAmt=_sh/100*12;
    const dx=Math.round((Math.random()-0.5)*drive*shAmt*mix);
    const dy=Math.round((Math.random()-0.5)*drive*(shAmt*0.8)*mix);
    main.style.left='calc(50% + '+dx+'px)';main.style.top='calc(50% + '+dy+'px)';
  } else {main.style.left='50%';main.style.top='50%'}

  // Beat flash — 0-100 maps to 0-0.4 opacity
  if(fx.flash&&bBeat){const flOp=_fl/520*mix*(0.45+Math.min(1,beatStrength));
    flash.style.background='rgba(255,190,90,'+flOp+')';
    setTimeout(()=>{flash.style.background='transparent'},80)}

  // Strobe — 0-100 maps to 0-0.5 opacity
  if(fx.strobe&&bBeat){const stOp=_st/420*mix*(0.45+Math.min(1,beatStrength));
    flash.style.background='rgba(255,255,255,'+stOp+')';
    setTimeout(()=>{flash.style.background='transparent'},50)}

  // Color shift via CSS filter
  let filters=[];
  // hueBass slider: 0=always on, 1-100=bass threshold (higher=more sensitive)
  const hueActive=fx.hue&&_activeIdxs.length>0&&(hueBass===0||Math.max(bVal,beatStrength)>(1-hueBass/100));
  if(hueActive)filters.push('hue-rotate('+_hu+'deg)');
  if(fx.bloom){
    const blAmt=_bl/100;
    filters.push('brightness('+(1.02+drive*0.16*blAmt*mix)+')');
    filters.push('contrast('+(1.04+0.18*blAmt*mix)+')');
    filters.push('saturate('+(1.08+0.48*blAmt*mix)+')');
    filters.push('drop-shadow(0 0 '+(8+drive*30*blAmt*mix)+'px rgba(247,147,26,'+(0.12+drive*0.22*mix)+'))');
  } else {
    filters.push('contrast(1.04)');
    filters.push('saturate(1.08)');
    filters.push('brightness(1.02)');
  }
  if(fx.invert){const invThr=_inv/100;if(bVal>invThr)filters.push('invert(1)')}
  main.style.filter=filters.length?filters.join(' '):'none';

  grade.style.opacity=(0.24+drive*0.13*mix).toFixed(3);
  grain.style.opacity=(0.032+drive*0.018*mix).toFixed(3);

  // Waveform (audio or sine wave fallback)
  if(fx.wave){
    const cw=waveCv.width,ch=waveCv.height;
    waveCv.style.display='block';
    wCtx.clearRect(0,0,cw,ch);
    // Multiple layered waves for depth
    const wAmp=autoVal('wave',drive,t)/100;  // 0-1 wave amplitude scale
    const layers=[
      {color:'rgba(247,147,26,'+0.4*mix*wAmp+')',width:3,speed:3,amp:0.35*wAmp,freq:0.08},
      {color:'rgba(247,100,0,'+0.2*mix*wAmp+')',width:2,speed:2,amp:0.25*wAmp,freq:0.12},
      {color:'rgba(255,200,50,'+0.15*mix*wAmp+')',width:1,speed:4.5,amp:0.15*wAmp,freq:0.05},
    ];
    layers.forEach(l=>{
      wCtx.strokeStyle=l.color;wCtx.lineWidth=l.width;wCtx.beginPath();
      if(audioOn&&timeData){
        for(let i=0;i<timeData.length;i++){const x=i/timeData.length*cw;
          const y=ch/2+(timeData[i]-128)/128*ch*l.amp*(1+drive*0.6);
          i===0?wCtx.moveTo(x,y):wCtx.lineTo(x,y)}
      } else {
        const pts=300;
        for(let i=0;i<pts;i++){const x=i/pts*cw;
          const y=ch/2
            +Math.sin(t*l.speed+i*l.freq)*ch*l.amp*drive*3
            +Math.sin(t*l.speed*0.6+i*l.freq*1.7)*ch*l.amp*0.4;
          i===0?wCtx.moveTo(x,y):wCtx.lineTo(x,y)}
      }
      wCtx.stroke()});
  } else {waveCv.style.display='none'}

  // ─── Smooth auto-variation ───
  mix=(parseInt(localStorage.getItem('zapviz_fxmix'))||46)/100;
  // Organic mix modulation: slow breathing with two sine waves
  mix*=(0.8+0.2*Math.sin(t*0.25)+0.1*Math.sin(t*0.67));
  mix=Math.max(0.2,Math.min(1.0,mix));

  // Autopilot: curated effect presets that cycle at configurable speed (only when AUTO is on)
  if(!window._apNext){window._apNext=t+apSpeed;window._apPreset=0}
  if(autoMode&&t>window._apNext){
    const presets=[
      {pulse:true,bloom:true,vignette:true,wave:false,hue:false,shake:false,flash:false,strobe:false,mirror:false,invert:false},
      {pulse:true,bloom:true,vignette:true,wave:true,hue:false,shake:false,flash:true,strobe:false,mirror:false,invert:false},
      {pulse:true,bloom:true,vignette:true,wave:false,hue:true,shake:false,flash:false,strobe:false,mirror:false,invert:false},
      {pulse:true,bloom:true,vignette:true,wave:false,hue:false,shake:false,flash:false,strobe:false,mirror:true,invert:false},
      {pulse:true,bloom:true,vignette:true,wave:true,hue:true,shake:false,flash:true,strobe:false,mirror:false,invert:false},
      {pulse:true,bloom:false,vignette:true,wave:false,hue:false,shake:false,flash:false,strobe:false,mirror:false,invert:false},
    ];
    window._apPreset=(window._apPreset+1)%presets.length;
    Object.assign(fx,presets[window._apPreset]);
    localStorage.setItem('zapviz_fx',JSON.stringify(fx));
    // Speed slider controls base interval, add some randomness (±30%)
    window._apNext=t+apSpeed*(0.7+Math.random()*0.6);
  }

  requestAnimationFrame(audioLoop);
}
audioLoop();

// Boot indicator: black screen during the ~5 min container boot reads as "broken"
// and invites restart clicks that kill the boot — show the state instead.
let _bootSince=null,_bootBusy=false;
// Remove ALL matches, not just the first: duplicates are fatal here, since
// getElementById would then leave the extras on screen forever.
function clearBootBadge(){
  document.querySelectorAll('#boot-badge').forEach(e=>e.remove());
  _bootSince=null;
}
async function updateBootBadge(ready){
  if(ready){clearBootBadge();return}
  if(_bootBusy)return;  // the await below must not let a second poll in
  _bootBusy=true;
  try{
    const ds=await (await fetch('/api/docker/status')).json();
    if(ds.status!=='running'){clearBootBadge();return}
    if(!_bootSince)_bootSince=Date.now();
    let el=document.getElementById('boot-badge');
    if(!el){
      el=document.createElement('div');el.id='boot-badge';
      el.style.cssText='position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);'+
        'color:#f7931a;font:800 3.4rem/1.3 system-ui;text-align:center;z-index:50;'+
        'text-shadow:0 0 28px rgba(247,147,26,.55);white-space:nowrap';
      el.animate([{opacity:.55},{opacity:1},{opacity:.55}],{duration:2400,iterations:Infinity});
      document.body.appendChild(el);
    }
    const el_ms=Date.now()-_bootSince;
    const m=Math.floor(el_ms/60000),s=Math.floor((el_ms%60000)/1000);
    // Past ~9 min it is not booting any more: a WSL VM bounce leaves the container
    // with a dead 9p mount, hung at 0% forever. Then restarting IS the fix.
    const stalled=el_ms>9*60000;
    el.style.color=stalled?'#e05555':'#f7931a';
    el.style.textShadow=stalled?'0 0 28px rgba(224,85,85,.55)':'0 0 28px rgba(247,147,26,.55)';
    el.innerHTML=(stalled?'⚠ BOOT STALLED':'⚡ STREAM BOOTING')+
      '<br><span style="font-size:1.3rem;color:#ddd;font-weight:600;letter-spacing:.08em">'+
      m+'m '+(s<10?'0':'')+s+'s — '+(stalled?'restart the container (mount is dead)':'ready in ~5 min, do not restart')+'</span>';
  }catch{}
  finally{_bootBusy=false}
}

async function poll(){try{
  const r=await fetch('/api/stream_status');const d=await r.json();
  updateBootBadge(!!d.ready);
  if(!d.ready)clearStreamImage();
  if(d.ready){
    // Keep one direct MJPEG stream for the foreground only.
    if(!main.src.includes('/stream')){main.src=DS+'/stream';
      main.onerror=()=>{setTimeout(()=>{main.src='';setTimeout(()=>{main.src=DS+'/stream'},1000)},2000)}}
    ensureBackgroundRefresh();
    document.getElementById('info').textContent=(d.fps||0)+' FPS'+(audioOn?' | Audio ON':' | Click for audio | F=fullscreen');
    if(d.prompt&&d.prompt!==currentPrompt){
      const isFirst=!currentPrompt;
      currentPrompt=d.prompt;
      const el=document.getElementById('prompt-display');
      el.textContent=currentPrompt;el.classList.add('show');setTimeout(()=>el.classList.remove('show'),4000);
      // Trigger zap animation only for actual zaps, not gallery replays (debounce 6s)
      const now=Date.now();
      if(!isFirst&&d.is_zap&&(!window._lastZapAt||now-window._lastZapAt>6000)){
        window._lastZapAt=now;
        fetch('/api/payments').then(r=>r.json()).then(pd=>{
          const newest=pd.payments&&pd.payments[0];
          showZapOverlay(newest?newest.sats:21,newest?newest.prompt:currentPrompt);
        }).catch(()=>showZapOverlay(21,currentPrompt));
      }
    }
  }}catch{}}
poll();setInterval(poll,3000);

document.addEventListener('keydown',e=>{
  if(e.key==='f')document.documentElement.requestFullscreen().catch(()=>{});
  if(e.key==='a')startAudio();
});
document.addEventListener('click',()=>{if(!audioOn)startAudio()},{once:true});

// Zap overlay — multi-stage lightning effect
function showZapOverlay(sats,memo){
  const ov=document.getElementById('zap-overlay');
  const bolt=document.getElementById('zap-bolt');
  const txt=document.getElementById('zap-text');
  const satEl=document.getElementById('zap-sats');
  const memoEl=document.getElementById('zap-memo');

  // Reset
  ov.style.display='flex';
  bolt.style.opacity='0';txt.style.opacity='0';satEl.style.opacity='0';memoEl.style.opacity='0';
  const paths=bolt.querySelectorAll('path');
  paths.forEach(p=>{p.style.animation='none';p.getBoundingClientRect();p.style.animation=''});

  // Stage 1: White flash (0ms) — instant impact
  flash.style.transition='none';
  flash.style.background='rgba(255,255,255,0.7)';
  setTimeout(()=>{flash.style.transition='background 0.3s ease-out';flash.style.background='rgba(247,147,26,0.3)'},80);
  setTimeout(()=>{flash.style.background='transparent'},400);

  // Stage 2: Lightning bolt strikes down (50ms)
  setTimeout(()=>{
    bolt.style.opacity='1';
    paths.forEach(p=>{p.style.animation='boltStrike 0.25s ease-out forwards'});
    setTimeout(()=>{bolt.style.animation='boltGlow 1.5s ease-out forwards'},250);
  },50);

  // Stage 3: Image punch (100ms)
  setTimeout(()=>{main.style.animation='imgPunch 0.5s ease-out'},100);

  // Stage 4: ZAP text slams in (200ms)
  setTimeout(()=>{txt.style.animation='textSlam 0.4s ease-out forwards';
    txt.style.opacity='1';txt.style.animation+='';
    // Pulsing glow while visible
    setTimeout(()=>{txt.style.animation='textGlow 1s ease-in-out infinite'},400);
  },200);

  // Stage 5: Sats counter pops (500ms)
  setTimeout(()=>{
    satEl.style.opacity='1';satEl.style.animation='satsPop 0.3s ease-out';
    // Animated count-up
    let cur=0;const target=sats;const step=Math.max(1,Math.floor(target/20));
    const counter=setInterval(()=>{cur=Math.min(cur+step,target);
      satEl.textContent=cur.toLocaleString()+' sats';if(cur>=target)clearInterval(counter)},30);
  },500);

  // Stage 6: Memo text fades in (800ms)
  setTimeout(()=>{if(memo){memoEl.textContent='"'+memo+'"';memoEl.style.opacity='1';memoEl.style.transition='opacity 0.8s'}},800);

  // Stage 7: Second flash ripple (300ms) — aftershock
  setTimeout(()=>{flash.style.transition='none';flash.style.background='rgba(247,147,26,0.15)';
    setTimeout(()=>{flash.style.transition='background 0.4s';flash.style.background='transparent'},60)},300);

  // Fade everything out (3.5s)
  setTimeout(()=>{
    ov.style.transition='opacity 1.5s ease-out';ov.style.opacity='0';
  },3500);
  // Cleanup (5s)
  setTimeout(()=>{
    ov.style.display='none';ov.style.opacity='1';ov.style.transition='';
    bolt.style.opacity='0';bolt.style.animation='';
    txt.style.animation='';txt.style.opacity='0';
    satEl.style.animation='';satEl.style.opacity='0';
    memoEl.style.opacity='0';memoEl.style.transition='';
    main.style.animation='';
  },5000);
}

// Zap animation is now triggered via poll() prompt change detection (is_zap flag)

// 600 logo overlay: triggered from control page, blends over stream for 60s
const LOGO_DURATION=60*1000;
function showLogoOverlay(){
  const el=document.getElementById('logo-overlay');
  el.classList.add('show');
  setTimeout(()=>{el.classList.remove('show')},LOGO_DURATION);
}
// Listen for overlay trigger from control page
setInterval(()=>{
  const v=localStorage.getItem('zapviz_logo');
  if(v){localStorage.removeItem('zapviz_logo');
    if(v==='overlay')showLogoOverlay();
  }
},1000);
</script></body></html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5001, workers=1)
