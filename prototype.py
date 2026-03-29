"""ZapViz — Lightning-powered AI party visuals."""

import asyncio
import base64
import io
import logging
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config import settings
from generators import generate_seed_image

logger = logging.getLogger(__name__)

STREAM_URL = settings.stream_url
OLLAMA_URL = settings.ollama_url
OLLAMA_MODEL = settings.ollama_model
TEST_IMAGES_DIR = Path(__file__).parent / "test_images"
GALLERY_DIR = Path(__file__).parent / "gallery"
GALLERY_DIR.mkdir(exist_ok=True)
LOGO_IMAGE = "default.png"  # 600B logo

import random
from contextlib import asynccontextmanager


auto_drift_enabled = True
last_zap_prompt = ""


DRIFT_MOODS = [
    "at night", "in golden light", "underwater", "in neon colors",
    "in a storm", "at sunset", "frozen in ice", "on fire",
    "in space", "in the rain", "glowing", "in fog",
    "cyberpunk", "ancient", "futuristic", "dreamy",
    "dark and moody", "bright and colorful", "abstract", "geometric",
]

DRIFT_FALLBACK = [
    "cosmic nebula stars", "neon city rain", "crystal cave glow",
    "volcanic lava flow", "aurora mountain night", "zen garden water",
    "bitcoin orange citadel", "lightning network energy", "ocean bioluminescence",
]


async def feedback_drift_loop():
    """Randomize feedback every 30 seconds between 0.1 and 0.7."""
    while True:
        await asyncio.sleep(30)
        if not auto_drift_enabled:
            continue
        val = round(random.uniform(0.1, 0.7), 2)
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                await client.post(f"{STREAM_URL}/api/feedback", json={"strength": val})
            logger.info("[drift] feedback → %s", val)
        except Exception:
            pass


async def prompt_drift_loop():
    """Every 60s, generate a ~4 word SD prompt variation based on the last zap."""
    while True:
        await asyncio.sleep(60)
        if not auto_drift_enabled:
            continue
        try:
            if last_zap_prompt:
                # Riff on the zap prompt with a random mood
                mood = random.choice(DRIFT_MOODS)
                short = f"{last_zap_prompt} {mood}"
            else:
                short = random.choice(DRIFT_FALLBACK)
            # Keep it ~4 words max
            words = short.split()[:5]
            short = " ".join(words)
            async with httpx.AsyncClient(timeout=5) as client:
                await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": short})
            logger.info("[drift] prompt → '%s'", short)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app):
    t1 = asyncio.create_task(feedback_drift_loop())
    t2 = asyncio.create_task(prompt_drift_loop())
    yield
    t1.cancel()
    t2.cancel()


app = FastAPI(title="ZapViz", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/test_images", StaticFiles(directory=str(TEST_IMAGES_DIR)), name="test_images")
app.mount("/gallery", StaticFiles(directory=str(GALLERY_DIR)), name="gallery")

# ─── Gallery state ───
gallery: list[dict] = []  # [{filename, prompt, raw_prompt, sats, timestamp}]
logo_interval = 600  # seconds (10 min)
logo_duration = 30   # seconds
last_logo_time = time.time()
logo_active = False

PROMPT_SYSTEM = """You are a visual prompt engineer for real-time AI art streaming. Your job:
1. Take the user's raw input and transform it into a vivid scene description
2. Keep it between 15-25 words — focused and clear
3. Always include: subject, composition, lighting, color palette, mood
4. STYLE RULES — aim for realistic comic art (think graphic novels, concept art):
   - Realistic proportions and lighting, but with clean smooth rendering
   - Bold vivid colors, strong contrast, clear subjects
   - Simple clean backgrounds — avoid busy clutter
   - NO fine textures, NO tiny details, NO photographic grain
   - Think: movie concept art, high-quality comic book panels, anime film stills
5. Filter out anything inappropriate or harmful — replace with something creative
6. Output ONLY the transformed prompt, nothing else. No explanation, no thinking.
7. Never include text/words/letters/numbers in the scene — only visual elements

Examples:
Input: "bitcoin to the moon" → Output: "golden bitcoin rocket soaring through cosmic nebula, bold orange fire trail, dramatic lighting, digital comic art style"
Input: "my cat" → Output: "majestic cat portrait with vivid amber eyes, smooth fur rendering, warm studio lighting, comic book art style"
Input: "party" → Output: "people dancing under neon lights, electric blue and magenta, dark club background, cinematic comic style"
Input: "nature" → Output: "ancient forest with golden sunbeams through canopy, lush green, misty atmosphere, concept art style"
"""


async def transform_prompt_ollama(raw_prompt: str) -> str | None:
    """Use Ollama to transform raw user prompt into a visual SD prompt."""
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": raw_prompt,
                    "system": PROMPT_SYSTEM,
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
                        {"role": "system", "content": PROMPT_SYSTEM},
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


async def transform_prompt(raw_prompt: str) -> str:
    """Transform raw prompt using the configured backend. Falls back gracefully."""
    result = None

    if settings.prompt_backend == "ollama":
        result = await transform_prompt_ollama(raw_prompt)
    elif settings.prompt_backend == "groq":
        result = await transform_prompt_groq(raw_prompt)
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
        pass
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
        pass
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


# ─── API ───

@app.post("/api/zap")
async def zap(data: dict):
    """Main entry: receive a prompt (from LNbits webhook or UI), transform it, send to stream."""
    raw_prompt = data.get("prompt", "").strip()
    sats = data.get("sats", 0)
    if not raw_prompt:
        return {"status": "error", "reason": "no prompt"}

    # Transform with LLM
    global last_zap_prompt
    prompt = await transform_prompt(raw_prompt)
    last_zap_prompt = raw_prompt
    logger.info("[zap] '%s' → '%s' (%d sats)", raw_prompt, prompt, sats)

    # Generate seed image via API (or fall back to black base)
    seed_bytes = await generate_seed_image(
        prompt=prompt,
        backend=settings.seed_backend,
        fal_api_key=settings.fal_api_key,
        together_api_key=settings.together_api_key,
        fal_model=settings.fal_model,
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
        await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": short_prompt})
        logger.info("[zap] stream prompt: '%s'", short_prompt)

    async def staged_feedback():
        # Wait 1s for image to arrive in StreamDiffusion
        await asyncio.sleep(1)
        async with httpx.AsyncClient(timeout=5) as client:
            # Lock-in: seed image dominates for 2 seconds
            await client.post(f"{STREAM_URL}/api/feedback", json={"strength": 0.1})
            await client.post(f"{STREAM_URL}/api/noise", json={"strength": 0.0})
        logger.info("[zap] lock-in at 0.1")
        await asyncio.sleep(2)
        async with httpx.AsyncClient(timeout=5) as client:
            # Evolve: let it drift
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


@app.post("/api/replay")
async def replay(data: dict):
    """Replay a gallery image: set it as base + its prompt."""
    filename = data.get("filename")
    entry = next((g for g in gallery if g["filename"] == filename), None)
    if not entry:
        return {"status": "error", "reason": "not found"}
    async with httpx.AsyncClient(timeout=15) as client:
        img_path = GALLERY_DIR / filename
        if img_path.exists():
            b64 = base64.b64encode(img_path.read_bytes()).decode()
            await client.post(f"{STREAM_URL}/api/image", json={"image_base64": b64})
            await client.post(f"{STREAM_URL}/api/reset")
        await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": entry["prompt"]})
    return {"status": "ok", "prompt": entry["prompt"]}


@app.post("/api/save_frame")
async def save_frame():
    """Capture current frame to gallery."""
    status = await stream_status()
    prompt = status.get("prompt", "")
    entry = await save_to_gallery(prompt, prompt)
    return {"status": "ok", "entry": entry}


@app.post("/api/logo")
async def show_logo():
    """Show 600B logo."""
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


@app.get("/api/stream_status")
async def stream_status():
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            return (await client.get(f"{STREAM_URL}/api/status")).json()
    except Exception:
        return {"ready": False, "error": "stream server unreachable"}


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
        return StreamingResponse(io.BytesIO(resp.content), media_type="image/jpeg")


# ─── Docker control (StreamDiffusion container via WSL) ───

DOCKER_CONTAINER = "streamdiff"
DOCKER_IMAGE = "streamdiffusion:latest"
DOCKER_HF_CACHE = "/mnt/g/Tools/StreamDiffusion/hf-cache"
DOCKER_STREAM_SERVER = "/mnt/g/Github/ZapViz/stream_server.py"

# SD 1.5 model presets — all fit in 12GB VRAM with TensorRT
# Model presets — reference: github.com/cumulo-autumn/StreamDiffusion
MODEL_PRESETS = {
    "kohaku": {
        "label": "KohakuV2 + LCM (recommended)",
        "MODEL": "KBlueLeaf/kohaku-v2.1",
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


@app.post("/api/docker/start")
async def docker_start():
    """Start the StreamDiffusion container."""
    # Check current state
    code, state = await _wsl_docker(f"inspect -f '{{{{.State.Status}}}}' {DOCKER_CONTAINER}")
    if code == 0 and state == "running":
        return {"status": "already_running"}

    # Start existing stopped container
    code, out = await _wsl_docker(f"start {DOCKER_CONTAINER}", timeout=60)
    if code == 0:
        logger.info("Docker container '%s' started", DOCKER_CONTAINER)
        return {"status": "started"}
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


@app.get("/api/models")
async def list_models():
    """List available model presets."""
    return {"models": {k: v["label"] for k, v in MODEL_PRESETS.items()}}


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
    logger.info("Switching model to %s (%s)", preset_name, model)

    # Stop and remove old container
    await _wsl_docker(f"stop {DOCKER_CONTAINER}", timeout=30)
    await _wsl_docker(f"rm {DOCKER_CONTAINER}", timeout=10)

    # Recreate with new model (use per-preset overrides)
    lora = preset.get("LORA", "latent-consistency/lcm-lora-sdv1-5")
    steps = preset.get("STEPS", "22,32,45")
    cfg_type = preset.get("CFG_TYPE", "none")
    lora_flag = f"-e LORA={lora} " if lora != "none" else ""
    env_flags = (
        f"-e HF_HOME=/cache "
        f"-e ACCEL=tensorrt "
        f"-e STEPS={steps} "
        f"-e CFG_TYPE={cfg_type} "
        f"-e MODEL={model} "
        f"-e FEEDBACK=0.85 "
        f"-e DELTA=0.5 "
        f"-e NOISE=0.015 "
        f"-e GUIDANCE=1.2 "
        f"-e VAE=madebyollin/taesd "
        f"{lora_flag}"
    )
    run_cmd = (
        f"run -d --name {DOCKER_CONTAINER} --gpus all -p 7860:7860 "
        f"{env_flags} "
        f"-v {DOCKER_HF_CACHE}:/cache "
        f"-v {DOCKER_STREAM_SERVER}:/streamdiffusion/stream_server.py "
        f"-w /streamdiffusion "
        f"{DOCKER_IMAGE} "
        f"bash -c \"pip install 'numpy<2' 'cuda-python<12.4' fastapi uvicorn -q && python stream_server.py\""
    )
    code, out = await _wsl_docker(run_cmd, timeout=120)
    if code == 0:
        logger.info("Container recreated with model %s", model)
        return {"status": "switching", "model": preset_name, "label": preset["label"]}
    return {"status": "error", "detail": out}


@app.post("/api/upload")
async def upload_image(file: UploadFile):
    content = await file.read()
    (TEST_IMAGES_DIR / file.filename).write_bytes(content)
    return {"status": "ok", "filename": file.filename}


@app.get("/api/images")
async def list_images():
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    images = sorted(f.name for f in TEST_IMAGES_DIR.iterdir() if f.suffix.lower() in exts)
    return {"images": images}


@app.get("/", response_class=HTMLResponse)
async def index():
    return CONTROL_HTML

@app.get("/fullscreen", response_class=HTMLResponse)
async def fullscreen_page():
    return FULLSCREEN_HTML


# ─── CONTROL PAGE ───

CONTROL_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZapViz Control</title>
<style>
:root{--o:#f7931a;--bg:#0a0a0a;--card:#151515;--t:#ddd;--d:#555}
*{margin:0;padding:0;box-sizing:border-box}
body{background:var(--bg);color:var(--t);font-family:'Segoe UI',sans-serif}
nav{display:flex;gap:16px;padding:8px 16px;border-bottom:1px solid #222;align-items:center}
nav a{color:var(--o);text-decoration:none;font-weight:bold;font-size:0.9rem}
nav .spacer{flex:1}
nav .live{font-size:.75rem;color:var(--d);font-family:monospace}
.L{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px;max-width:1800px;margin:0 auto}
@media(max-width:1100px){.L{grid-template-columns:1fr}}
.c{background:var(--card);border-radius:8px;padding:10px;margin-bottom:8px}
.c h2{color:var(--o);font-size:0.65rem;margin-bottom:6px;text-transform:uppercase;letter-spacing:1px}
.preview{position:relative;background:#000;border-radius:8px;overflow:hidden}
.preview canvas{width:100%;display:block}
.b{position:absolute;padding:3px 8px;border-radius:4px;font-size:0.75rem;font-weight:bold;z-index:2}
#fps{top:6px;right:6px;background:rgba(0,0,0,.7);color:var(--o)}
#st{top:6px;left:6px}
.on{background:rgba(0,150,0,.8);color:#fff}.off{background:rgba(150,0,0,.8);color:#fff}
.r{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
.sr{display:flex;align-items:center;gap:8px;margin-bottom:4px}
.sr label{min-width:70px;font-size:.75rem;color:var(--d)}
.sr input[type=range]{flex:1;accent-color:var(--o);height:4px}
.sr .v{min-width:40px;text-align:right;font-size:.75rem;color:var(--o);font-family:monospace}
input[type=text]{width:100%;padding:7px 10px;background:#1a1a1a;border:1px solid #333;color:#fff;border-radius:6px;font-size:.85rem}
input[type=text]:focus{border-color:var(--o);outline:none}
button{padding:6px 14px;background:var(--o);color:#000;border:none;border-radius:6px;font-weight:bold;cursor:pointer;font-size:.8rem}
button:hover{opacity:.85}
.bs{background:#333;color:var(--t)}
.ba{background:#333;color:var(--t)}.ba.on{background:var(--o);color:#000}
.bd{background:#600;color:#fff}
.p{max-height:calc(100vh - 50px);overflow-y:auto}
pre#raw{font-size:.6rem;color:var(--d);white-space:pre-wrap;max-height:50px;overflow:auto}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(50px,1fr));gap:3px;max-height:100px;overflow-y:auto}
.gal img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;cursor:pointer;border:1px solid #222}
.gal img:hover{border-color:var(--o)}
#zap-result{font-size:.7rem;color:var(--o);margin-top:4px;min-height:14px;font-style:italic}
#cur-prompt{font-size:.6rem;color:var(--d);margin-top:3px;word-break:break-all}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:6px}
#waveform{width:100%;height:40px;background:#111;border-radius:4px;margin-top:4px}
.fx-row{display:flex;gap:4px;flex-wrap:wrap;margin-top:4px}
.fx-row button{padding:4px 10px;font-size:.7rem}
</style></head><body>
<nav>
  <a href="/">ZapViz</a>
  <a href="/fullscreen" target="_blank">Fullscreen</a>
  <div class="spacer"></div>
  <span class="live" id="nav-model" style="color:var(--o)">--</span>
  <span class="live" id="nav-fps">-- FPS</span>
  <span class="live" id="nav-docker">--</span>
</nav>
<div class="L">
  <!-- LEFT: AI Generation + Controls -->
  <div class="p">
    <div class="c" style="padding:0;overflow:hidden;position:relative">
      <img id="raw" src="" style="width:100%;display:block">
      <div class="b" style="top:6px;left:6px;background:rgba(0,0,0,.7);color:var(--d);font-size:.6rem">RAW</div>
    </div>
    <!-- Hidden source for canvas (must stay in DOM for MJPEG updates) -->
    <img id="si" src="" style="position:absolute;width:1px;height:1px;opacity:0;pointer-events:none">
    <div class="c"><h2>Zap Prompt</h2>
      <input type="text" id="pr" placeholder="describe anything... AI transforms it">
      <input type="text" id="theme" placeholder="style theme (e.g. party, cyberpunk, bitcoin)" style="margin-top:4px">
      <div class="r"><button onclick="zap()">Zap!</button><button class="bs" onclick="saveFrame()">Save</button></div>
      <div id="zap-result"></div>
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
      <div class="sr"><label>Feedback</label><input type="range" id="fb" min="0" max="100" value="60" oninput="lv()"><span class="v" id="fb-v">0.60</span></div>
      <div class="sr"><label>Noise</label><input type="range" id="ns" min="0" max="100" value="15" oninput="lv()"><span class="v" id="ns-v">0.015</span></div>
      <div class="sr"><label>Guidance</label><input type="range" id="gs" min="50" max="200" value="120" oninput="lv()"><span class="v" id="gs-v">1.20</span></div>
      <div class="sr"><label>Delta</label><input type="range" id="dt" min="0" max="200" value="50" oninput="lv()"><span class="v" id="dt-v">0.50</span></div>
    </div>
    <div class="c"><h2>Gallery</h2>
      <div class="gal" id="gal"></div>
    </div>
    <div class="c"><h2>Docker</h2>
      <div class="r">
        <button onclick="dockerCmd('start')">Start</button>
        <button class="bs" onclick="dockerCmd('restart')">Restart</button>
        <button class="bd" onclick="dockerCmd('stop')">Stop</button>
      </div>
      <div id="docker-status" style="font-size:.7rem;color:var(--d);margin-top:4px">--</div>
      <h2 style="margin-top:6px">Model</h2>
      <div class="r" id="model-btns"></div>
      <div id="model-status" style="font-size:.7rem;color:var(--d);margin-top:4px"></div>
    </div>
    <div class="c"><h2>Status</h2><pre id="raw">{}</pre></div>
  </div>
  <!-- RIGHT: Mastered Output -->
  <div class="p">
    <div class="c" style="padding:0;overflow:hidden;position:relative">
      <canvas id="cv" width="512" height="512" style="width:100%;display:block;cursor:pointer" onclick="window.open('/fullscreen','_blank')"></canvas>
      <div class="b" id="fps">-- FPS</div>
      <div class="b off" id="st">OFFLINE</div>
      <div style="text-align:center;font-size:.6rem;color:var(--d);padding:4px">Click for fullscreen</div>
    </div>
    <div id="cur-prompt"></div>
    <div class="c"><h2>Post-FX (Audio Reactive)</h2>
      <div class="r"><button class="ba" id="audio-btn" onclick="toggleAudio()">Enable Audio</button></div>
      <canvas id="waveform" width="340" height="40"></canvas>
      <div class="fx-row">
        <button class="ba" onclick="togFx(this,'pulse')">Bass Pulse</button>
        <button class="ba" onclick="togFx(this,'flash')">Beat Flash</button>
        <button class="ba" onclick="togFx(this,'hue')">Color Shift</button>
        <button class="ba" onclick="togFx(this,'shake')">Shake</button>
        <button class="ba" onclick="togFx(this,'bloom')">Bloom</button>
        <button class="ba" onclick="togFx(this,'wave')">Waveform</button>
      </div>
      <div class="sr" style="margin-top:6px"><label>FX Mix</label><input type="range" id="fxmix" min="0" max="100" value="60"><span class="v" id="fxmix-v">60%</span></div>
    </div>
  </div>
</div>
<script>
const DS='http://localhost:7860';
let _t=null;
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
const si=document.getElementById('si'); // raw MJPEG on left
const wfCv=document.getElementById('waveform'),wfCtx=wfCv.getContext('2d');

// ─── Audio ───
let audioCtx=null,analyser=null,audioOn=false,audioStream=null;
let freqData=null,timeData=null;
let bass=0,mid=0,treble=0,beat=false,lastBass=0;

function toggleAudio(){
  const btn=document.getElementById('audio-btn');
  if(audioOn){audioOn=false;btn.classList.remove('on');btn.textContent='Enable Audio';
    if(audioStream)audioStream.getTracks().forEach(t=>t.stop());
    if(audioCtx)audioCtx.close();audioCtx=null;analyser=null;return}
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
  bass=avg(freqData,0,8);mid=avg(freqData,8,40);treble=avg(freqData,40,80);
  beat=bass>0.5&&bass-lastBass>0.1;lastBass=bass;
  // Draw waveform
  wfCtx.fillStyle='#111';wfCtx.fillRect(0,0,340,40);
  wfCtx.strokeStyle='rgba(247,147,26,0.6)';wfCtx.lineWidth=1;wfCtx.beginPath();
  for(let i=0;i<timeData.length;i++){const x=i/timeData.length*340,y=(timeData[i]/255)*40;
    i===0?wfCtx.moveTo(x,y):wfCtx.lineTo(x,y)}
  wfCtx.stroke();
  // Bass bar
  wfCtx.fillStyle=beat?'#f7931a':'rgba(247,147,26,0.3)';
  wfCtx.fillRect(0,38,bass*340,2);
}

// ─── Post-FX ───
const fx={pulse:false,flash:false,hue:false,shake:false,bloom:false,wave:false};
function togFx(btn,name){fx[name]=!fx[name];btn.classList.toggle('on')}

function drawFrame(){
  updateAudio();
  const mix=document.getElementById('fxmix').value/100;
  document.getElementById('fxmix-v').textContent=Math.round(mix*100)+'%';
  if(!si.complete||si.naturalWidth===0){requestAnimationFrame(drawFrame);return}
  // Base: draw MJPEG frame from dedicated canvas source
  let dx=0,dy=0;
  // Shake
  if(fx.shake&&audioOn&&bass>0.4){dx=Math.round((Math.random()-0.5)*bass*8*mix);dy=Math.round((Math.random()-0.5)*bass*6*mix)}
  // Pulse (zoom)
  const sc=fx.pulse&&audioOn?1+bass*0.08*mix:1;
  const w=512*sc,h=512*sc;
  ctx.clearRect(0,0,512,512);
  ctx.drawImage(si,(512-w)/2+dx,(512-h)/2+dy,w,h);
  // Bloom
  if(fx.bloom&&audioOn&&treble>0.2){
    ctx.globalCompositeOperation='lighter';ctx.globalAlpha=treble*0.15*mix;
    ctx.filter='blur(6px)';ctx.drawImage(cv,0,0);
    ctx.filter='none';ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over'}
  // Color shift
  if(fx.hue&&audioOn){
    const hue=mid*360*mix;ctx.filter='hue-rotate('+hue+'deg)';ctx.drawImage(cv,0,0);ctx.filter='none'}
  // Beat flash
  if(fx.flash&&audioOn&&beat){
    ctx.fillStyle='rgba(247,147,26,'+0.15*mix+')';ctx.fillRect(0,0,512,512)}
  // Waveform overlay
  if(fx.wave&&audioOn&&timeData){
    ctx.strokeStyle='rgba(247,147,26,'+0.4*mix+')';ctx.lineWidth=2;ctx.beginPath();
    for(let i=0;i<timeData.length;i++){const x=i/timeData.length*512,y=350+(timeData[i]-128)/128*60;
      i===0?ctx.moveTo(x,y):ctx.lineTo(x,y)}
    ctx.stroke()}
  requestAnimationFrame(drawFrame);
}

// Start render loop
drawFrame();

// ─── Controls ───
function gv(id){return document.getElementById(id).value}

async function zap(){
  const p=gv('pr'),theme=gv('theme');if(!p)return;
  const fullPrompt=theme?p+', '+theme+' style':p;
  document.getElementById('zap-result').textContent='transforming...';
  const r=await fetch('/api/zap',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:fullPrompt})});
  const d=await r.json();
  document.getElementById('zap-result').textContent=(d.seed==='api'?'[FLUX] ':'')+( d.prompt||d.reason||'error');
  document.getElementById('pr').value='';
  loadGallery();
}

function lv(){
  const fb=gv('fb')/100,ns=gv('ns')/1000,gs=gv('gs')/100,dt=gv('dt')/100;
  document.getElementById('fb-v').textContent=fb.toFixed(2);
  document.getElementById('ns-v').textContent=ns.toFixed(3);
  document.getElementById('gs-v').textContent=gs.toFixed(2);
  document.getElementById('dt-v').textContent=dt.toFixed(2);
  clearTimeout(_t);_t=setTimeout(()=>{
    fetch('/api/feed',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({feedback:fb,noise:ns,guidance:gs,delta:dt})}).catch(console.error)},500)
}

async function setNeg(){
  const n=gv('neg');
  await fetch(DS+'/api/negative',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:n})});
  document.getElementById('zap-result').textContent='Negative set';
}

async function sdOverride(){
  const p=gv('sdpr');if(!p)return;
  await fetch(DS+'/api/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:p})});
  document.getElementById('zap-result').textContent='SD: '+p;
}

async function saveFrame(){await fetch('/api/save_frame',{method:'POST'});loadGallery()}

async function loadGallery(){
  const r=await fetch('/api/gallery');const d=await r.json();
  const g=document.getElementById('gal');g.innerHTML='';
  d.gallery.slice(-24).reverse().forEach(e=>{
    const i=document.createElement('img');
    i.src='/gallery/'+e.filename;i.title=e.prompt||e.filename;
    i.onclick=async()=>{
      await fetch('/api/replay',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:e.filename})});
      document.getElementById('zap-result').textContent='Replay: '+(e.prompt||e.filename);
    };g.appendChild(i)})
}

async function poll(){try{
  const r=await fetch('/api/stream_status');const d=await r.json();
  const s=document.getElementById('st');
  if(d.ready){
    s.textContent='LIVE';s.className='b on';
    const fpsText=(d.fps||0)+' FPS';
    document.getElementById('fps').textContent=fpsText;
    document.getElementById('nav-fps').textContent=fpsText;
    // Raw stream on left
    const raw=document.getElementById('raw');
    if(!raw.src.includes('/stream')){raw.src=DS+'/stream';
      raw.onerror=()=>{setTimeout(()=>{raw.src='';setTimeout(()=>{raw.src=DS+'/stream'},1000)},2000)}}
    // Canvas source (separate MJPEG connection)
    if(!si.src.includes('/stream')){si.src=DS+'/stream';
      si.onerror=()=>{setTimeout(()=>{si.src='';setTimeout(()=>{si.src=DS+'/stream'},1000)},2000)}}
    // Live slider sync
    document.getElementById('fb').value=Math.round((d.feedback||0.6)*100);
    document.getElementById('ns').value=Math.round((d.noise||0.015)*1000);
    document.getElementById('gs').value=Math.round((d.guidance_scale||1.2)*100);
    document.getElementById('dt').value=Math.round((d.delta||0.5)*100);
    document.getElementById('fb-v').textContent=(d.feedback||0.6).toFixed(2);
    document.getElementById('ns-v').textContent=(d.noise||0.015).toFixed(3);
    document.getElementById('gs-v').textContent=(d.guidance_scale||1.2).toFixed(2);
    document.getElementById('dt-v').textContent=(d.delta||0.5).toFixed(2);
    document.getElementById('cur-prompt').textContent=d.prompt||'';
  } else {
    s.textContent='OFFLINE';s.className='b off';
    document.getElementById('fps').textContent='-- FPS';
    document.getElementById('nav-fps').textContent='OFFLINE';
  }
  document.getElementById('raw').textContent=JSON.stringify(d,null,2)
}catch{document.getElementById('st').textContent='OFFLINE';document.getElementById('st').className='b off'}}

document.getElementById('pr').addEventListener('keydown',e=>{if(e.key==='Enter')zap()});
document.getElementById('theme').addEventListener('keydown',e=>{if(e.key==='Enter')zap()});
document.getElementById('sdpr').addEventListener('keydown',e=>{if(e.key==='Enter')sdOverride()});
document.getElementById('neg').addEventListener('keydown',e=>{if(e.key==='Enter')setNeg()});

// ─── Docker ───
async function dockerCmd(action){
  const el=document.getElementById('docker-status');el.textContent=action+'ing...';
  try{const r=await fetch('/api/docker/'+action,{method:'POST'});const d=await r.json();
    el.textContent=d.status+(d.detail?' — '+d.detail:'');pollDocker()}
  catch(e){el.textContent='error: '+e.message}
}
async function pollDocker(){
  try{const r=await fetch('/api/docker/status');const d=await r.json();
    const el=document.getElementById('docker-status');
    const s=d.status;el.textContent=s;
    el.style.color=s==='running'?'#0a0':'#a00';
    document.getElementById('nav-docker').textContent=s==='running'?'Docker OK':'Docker OFF';
    document.getElementById('nav-docker').style.color=s==='running'?'#0a0':'#a00'}catch{}}
async function pollModel(){
  try{const r=await fetch('/api/current_model');const d=await r.json();
    document.getElementById('nav-model').textContent=d.label||'--'}catch{}}

async function loadModels(){
  try{const r=await fetch('/api/models');const d=await r.json();
    const c=document.getElementById('model-btns');c.innerHTML='';
    Object.entries(d.models).forEach(([k,label])=>{
      const b=document.createElement('button');b.className='bs';b.textContent=label.split('(')[0].trim();
      b.title=label;b.onclick=()=>switchModel(k);c.appendChild(b)})}catch{}}

async function switchModel(name){
  const el=document.getElementById('model-status');
  el.textContent='Switching... (TensorRT ~2-5 min)';el.style.color='var(--o)';
  try{const r=await fetch('/api/docker/switch_model',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model:name})});const d=await r.json();
    el.textContent=d.status==='switching'?'Building: '+d.label:d.reason||d.detail||d.status;
    if(d.label)document.getElementById('nav-model').textContent=d.label+' (building...)'}
  catch(e){el.textContent='error: '+e.message}
}

setInterval(poll,2000);poll();loadGallery();
setInterval(pollDocker,5000);pollDocker();pollModel();loadModels();
</script></body></html>"""


# ─── FULLSCREEN ───

FULLSCREEN_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZapViz</title>
<style>
*{margin:0;padding:0}body{background:#000;overflow:hidden;cursor:none}
canvas{width:100vw;height:100vh;display:block}
#hud{position:fixed;top:0;left:0;right:0;padding:10px 16px;display:flex;justify-content:space-between;
  opacity:0;transition:opacity .3s;pointer-events:none;z-index:10}
body:hover #hud{opacity:1}body:hover{cursor:default}
#hud span{color:rgba(247,147,26,.5);font-family:monospace;font-size:.8rem}
#prompt-display{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);color:rgba(247,147,26,.4);
  font-family:'Segoe UI',sans-serif;font-size:1rem;letter-spacing:1px;opacity:0;transition:opacity 1s;
  text-shadow:0 0 10px rgba(0,0,0,.8);pointer-events:none;z-index:10;text-align:center;max-width:80vw}
#prompt-display.show{opacity:1}
</style></head><body>
<canvas id="cv"></canvas>
<img id="si" src="" style="display:none">
<div id="hud"><span id="info">-- FPS</span></div>
<div id="prompt-display"></div>
<script>
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
const si=document.getElementById('si');
let currentPrompt='';

// Audio (auto-enable)
let audioCtx=null,analyser=null,audioOn=false;
let freqData=null,timeData=null;
let bass=0,mid=0,treble=0,beat=false,lastBass=0;

// All effects on by default in fullscreen
const fx={pulse:true,flash:true,hue:true,shake:true,bloom:true,wave:true};
const mix=0.6;

function resize(){cv.width=window.innerWidth;cv.height=window.innerHeight}
window.addEventListener('resize',resize);resize();

function startAudio(){
  navigator.mediaDevices.getUserMedia({audio:true}).then(stream=>{
    audioCtx=new AudioContext();analyser=audioCtx.createAnalyser();
    analyser.fftSize=512;analyser.smoothingTimeConstant=0.85;
    audioCtx.createMediaStreamSource(stream).connect(analyser);
    freqData=new Uint8Array(analyser.frequencyBinCount);
    timeData=new Uint8Array(analyser.fftSize);
    audioOn=true;
  }).catch(()=>{})
}

function updateAudio(){
  if(!audioOn||!analyser)return;
  analyser.getByteFrequencyData(freqData);
  analyser.getByteTimeDomainData(timeData);
  const avg=(a,s,e)=>{let v=0;for(let i=s;i<e;i++)v+=a[i];return v/((e-s)*255)};
  bass=avg(freqData,0,8);mid=avg(freqData,8,40);treble=avg(freqData,40,80);
  beat=bass>0.5&&bass-lastBass>0.1;lastBass=bass;
}

function drawFrame(){
  updateAudio();
  const w=cv.width,h=cv.height;
  if(!si.complete||si.naturalWidth===0){requestAnimationFrame(drawFrame);return}
  let dx=0,dy=0;
  if(fx.shake&&audioOn&&bass>0.4){dx=Math.round((Math.random()-0.5)*bass*12*mix);dy=Math.round((Math.random()-0.5)*bass*10*mix)}
  const sc=fx.pulse&&audioOn?1+bass*0.06*mix:1;
  const dw=w*sc,dh=h*sc;
  ctx.clearRect(0,0,w,h);
  ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';
  ctx.drawImage(si,(w-dw)/2+dx,(h-dh)/2+dy,dw,dh);
  if(fx.bloom&&audioOn&&treble>0.2){
    ctx.globalCompositeOperation='lighter';ctx.globalAlpha=treble*0.12*mix;
    ctx.filter='blur(8px)';ctx.drawImage(cv,0,0);
    ctx.filter='none';ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over'}
  if(fx.hue&&audioOn){
    const hue=mid*360*mix;ctx.filter='hue-rotate('+hue+'deg)';ctx.drawImage(cv,0,0);ctx.filter='none'}
  if(fx.flash&&audioOn&&beat){
    ctx.fillStyle='rgba(247,147,26,'+0.12*mix+')';ctx.fillRect(0,0,w,h)}
  if(fx.wave&&audioOn&&timeData){
    ctx.strokeStyle='rgba(247,147,26,'+0.3*mix+')';ctx.lineWidth=2;ctx.beginPath();
    for(let i=0;i<timeData.length;i++){const x=i/timeData.length*w,y=h*0.8+(timeData[i]-128)/128*h*0.1;
      i===0?ctx.moveTo(x,y):ctx.lineTo(x,y)}
    ctx.stroke()}
  requestAnimationFrame(drawFrame);
}
drawFrame();

async function poll(){try{
  const r=await fetch('/api/stream_status');const d=await r.json();
  if(d.ready){
    if(!si.src.includes('/stream')){si.src='http://localhost:7860/stream';
      si.onerror=()=>{setTimeout(()=>{si.src='';setTimeout(()=>{si.src='http://localhost:7860/stream'},1000)},2000)}}
    document.getElementById('info').textContent=(d.fps||0)+' FPS';
    if(d.prompt&&d.prompt!==currentPrompt){currentPrompt=d.prompt;const el=document.getElementById('prompt-display');
      el.textContent=currentPrompt;el.classList.add('show');setTimeout(()=>el.classList.remove('show'),4000)}
  }}catch{}}
poll();setInterval(poll,3000);

document.addEventListener('keydown',e=>{
  if(e.key==='f')document.documentElement.requestFullscreen().catch(()=>{});
  if(e.key==='a')startAudio();
});
// Auto-start audio on first click
document.addEventListener('click',()=>{if(!audioOn)startAudio()},{once:true});
</script></body></html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5001, workers=1)
