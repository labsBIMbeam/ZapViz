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

app = FastAPI(title="ZapViz")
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


# ─── API ───

@app.post("/api/zap")
async def zap(data: dict):
    """Main entry: receive a prompt (from LNbits webhook or UI), transform it, send to stream."""
    raw_prompt = data.get("prompt", "").strip()
    sats = data.get("sats", 0)
    if not raw_prompt:
        return {"status": "error", "reason": "no prompt"}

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
    )

    seed_source = "api"
    if seed_bytes is None:
        # Fallback: use black base
        img_path = TEST_IMAGES_DIR / "black.png"
        if img_path.exists():
            seed_bytes = img_path.read_bytes()
            seed_source = "black"

    # Save seed image to gallery
    if seed_bytes and seed_source == "api":
        ts = int(time.time() * 1000)
        filename = f"seed_{ts}.jpg"
        (GALLERY_DIR / filename).write_bytes(seed_bytes)
        gallery.append({
            "filename": filename,
            "prompt": prompt,
            "raw_prompt": raw_prompt,
            "sats": sats,
            "timestamp": ts,
            "type": "seed",
        })

    # Send seed image + prompt to StreamDiffusion
    # Order: feedback/noise first, then image, then prompt (triggers re-prepare + warmup)
    async with httpx.AsyncClient(timeout=15) as client:
        await client.post(f"{STREAM_URL}/api/feedback", json={"strength": 0.85})
        await client.post(f"{STREAM_URL}/api/noise", json={"strength": 0.015})
        if seed_bytes:
            b64 = base64.b64encode(seed_bytes).decode()
            await client.post(f"{STREAM_URL}/api/image", json={"image_base64": b64})
        # Prompt LAST — triggers re-prepare + warmup with seed image loaded
        await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": prompt})

    logger.info("[zap] seed=%s, streaming prompt", seed_source)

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
        if data.get("image"):
            img_path = TEST_IMAGES_DIR / data["image"]
            if img_path.exists():
                b64 = base64.b64encode(img_path.read_bytes()).decode()
                await client.post(f"{STREAM_URL}/api/image", json={"image_base64": b64})
                await client.post(f"{STREAM_URL}/api/reset")
        if data.get("prompt") is not None:
            await client.post(f"{STREAM_URL}/api/prompt", json={"prompt": data["prompt"]})
        if data.get("feedback") is not None:
            await client.post(f"{STREAM_URL}/api/feedback", json={"strength": float(data["feedback"])})
        if data.get("noise") is not None:
            await client.post(f"{STREAM_URL}/api/noise", json={"strength": float(data["noise"])})
        if data.get("guidance") is not None:
            await client.post(f"{STREAM_URL}/api/guidance", json={"scale": float(data["guidance"])})
        if data.get("delta") is not None:
            await client.post(f"{STREAM_URL}/api/delta", json={"delta": float(data["delta"])})
        if data.get("negative_prompt") is not None:
            await client.post(f"{STREAM_URL}/api/negative", json={"prompt": data["negative_prompt"]})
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


@app.post("/api/audio")
async def audio_reactive(data: dict):
    """Map audio FFT bands to StreamDiffusion parameters for music-reactive visuals."""
    bass = max(0.0, min(1.0, float(data.get("bass", 0))))
    mid = max(0.0, min(1.0, float(data.get("mid", 0))))
    treble = max(0.0, min(1.0, float(data.get("treble", 0))))
    beat = bool(data.get("beat", False))

    # Map audio → StreamDiffusion params
    feedback = 0.85 + bass * 0.14          # bass → feedback (0.85–0.99)
    delta_val = 0.3 + mid * 1.2            # mid → evolution speed (0.3–1.5)
    noise_val = treble * 0.05              # treble → perturbation (0.0–0.05)

    if beat:
        noise_val = min(0.1, noise_val + 0.06)  # beat spike

    async with httpx.AsyncClient(timeout=3) as client:
        await client.post(
            f"{STREAM_URL}/api/params",
            json={"feedback": feedback, "noise": noise_val, "delta": delta_val},
        )

    return {"status": "ok", "feedback": feedback, "delta": delta_val, "noise": noise_val}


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
nav{display:flex;gap:16px;padding:10px 16px;border-bottom:1px solid #222;align-items:center}
nav a{color:var(--o);text-decoration:none;font-weight:bold;font-size:0.9rem}
.L{display:grid;grid-template-columns:1fr 360px;gap:12px;padding:12px;max-width:1400px}
@media(max-width:900px){.L{grid-template-columns:1fr}}
.c{background:var(--card);border-radius:8px;padding:12px;margin-bottom:10px}
.c h2{color:var(--o);font-size:0.75rem;margin-bottom:8px;text-transform:uppercase;letter-spacing:1px}
#sb{position:relative;background:#000;border-radius:8px;overflow:hidden;aspect-ratio:1}
#sb canvas{width:100%;height:100%;display:block}
.b{position:absolute;padding:3px 8px;border-radius:4px;font-size:0.8rem;font-weight:bold;z-index:2}
#fps{top:8px;right:8px;background:rgba(0,0,0,.7);color:var(--o)}
#st{top:8px;left:8px}
.on{background:rgba(0,150,0,.8);color:#fff}.off{background:rgba(150,0,0,.8);color:#fff}
.r{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
.sr{display:flex;align-items:center;gap:8px;margin-bottom:6px}
.sr label{min-width:90px;font-size:.8rem;color:var(--d)}
.sr input[type=range]{flex:1;accent-color:var(--o)}
.sr .v{min-width:44px;text-align:right;font-size:.8rem;color:var(--o);font-family:monospace}
.h{font-size:.6rem;color:#333;margin:-2px 0 4px 98px}
input[type=text]{width:100%;padding:8px;background:#1a1a1a;border:1px solid #333;color:#fff;border-radius:6px;font-size:.9rem}
input[type=text]:focus{border-color:var(--o);outline:none}
button{padding:8px 16px;background:var(--o);color:#000;border:none;border-radius:6px;font-weight:bold;cursor:pointer;font-size:.85rem}
button:hover{opacity:.85}
.bs{background:#333;color:var(--t)}
.ba{background:#333;color:var(--t)}.ba.active{background:var(--o);color:#000}
.bd{background:#600;color:#fff}
.p{max-height:calc(100vh - 50px);overflow-y:auto}
pre#raw{font-size:.65rem;color:var(--d);white-space:pre-wrap;max-height:80px;overflow:auto}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(64px,1fr));gap:4px;max-height:150px;overflow-y:auto}
.gal img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;cursor:pointer;border:1px solid #222}
.gal img:hover{border-color:var(--o)}
#zap-result{font-size:.75rem;color:var(--o);margin-top:6px;min-height:18px;font-style:italic}
#audio-viz{height:30px;display:flex;gap:2px;align-items:flex-end;margin-top:6px}
#audio-viz .bar{flex:1;background:var(--o);min-height:2px;border-radius:2px;transition:height 0.1s}
</style></head><body>
<nav><a href="/">Control</a><a href="/fullscreen" target="_blank">Fullscreen</a></nav>
<div class="L">
  <div><div id="sb">
    <canvas id="cv" width="512" height="512"></canvas>
    <div class="b" id="fps">-- FPS</div>
    <div class="b off" id="st">OFFLINE</div>
  </div></div>
  <div class="p">
    <div class="c"><h2>Zap Prompt</h2>
      <input type="text" id="pr" placeholder="type anything... LLM transforms it into visuals">
      <div class="r"><button onclick="zap()">Zap!</button><button class="bs" onclick="saveFrame()">Save Frame</button><button class="bs" onclick="showLogo()">600B Logo</button></div>
      <div id="zap-result"></div>
    </div>
    <div class="c"><h2>Parameters</h2>
      <div class="sr"><label>Feedback</label><input type="range" id="fb" min="0" max="100" value="95" oninput="lv()"><span class="v" id="fb-v">0.95</span></div>
      <div class="h">0 = always base, 1 = self-feeding (prompt-driven)</div>
      <div class="sr"><label>Guidance</label><input type="range" id="gs" min="80" max="180" value="120" oninput="lv()"><span class="v" id="gs-v">1.20</span></div>
      <div class="h">Prompt strength (1.0-1.8 safe range, higher breaks)</div>
      <div class="sr"><label>Delta</label><input type="range" id="dt" min="0" max="200" value="100" oninput="lv()"><span class="v" id="dt-v">1.00</span></div>
      <div class="h">Frame-to-frame evolution speed</div>
      <div class="sr"><label>Noise</label><input type="range" id="ns" min="0" max="100" value="0" oninput="lv()"><span class="v" id="ns-v">0.000</span></div>
      <div class="h">Per-frame perturbation</div>
    </div>
    <div class="c"><h2>Presets</h2>
      <div class="r">
        <button class="bs" onclick="ps(0.95,1.2,0.8,0)">Default</button>
        <button class="bs" onclick="ps(0.98,1.0,0.3,0)">Slow Evolve</button>
        <button class="bs" onclick="ps(0.9,1.4,1.2,0.01)">Creative</button>
        <button class="bs" onclick="ps(0.85,1.6,1.5,0.03)">Trippy</button>
      </div>
    </div>
    <div class="c"><h2>Post-FX</h2>
      <div class="r">
        <button class="ba" onclick="toggleFx(this,'bloom')">Bloom</button>
        <button class="ba" onclick="toggleFx(this,'vignette')">Vignette</button>
        <button class="ba" onclick="toggleFx(this,'scanlines')">Scanlines</button>
        <button class="ba" onclick="toggleFx(this,'chroma')">Chroma</button>
        <button class="ba" onclick="toggleFx(this,'saturate')">Saturate</button>
      </div>
      <div class="sr" style="margin-top:8px"><label>FX Intensity</label><input type="range" id="fxi" min="0" max="100" value="50" oninput="updateFxIntensity()"><span class="v" id="fxi-v">50%</span></div>
    </div>
    <div class="c"><h2>Audio Reactive</h2>
      <div class="r">
        <button class="ba" id="audio-btn" onclick="toggleAudio()">Enable Mic</button>
      </div>
      <div id="audio-viz"><div class="bar" id="bar-bass"></div><div class="bar" id="bar-mid"></div><div class="bar" id="bar-treble"></div></div>
    </div>
    <div class="c"><h2>Negative Prompt</h2>
      <input type="text" id="neg" value="blurry, low quality, deformed, artifacts, noise, text, letters, words">
      <div class="r"><button class="bs" onclick="sn()">Apply</button></div>
    </div>
    <div class="c"><h2>Gallery</h2>
      <div class="gal" id="gal"></div>
    </div>
    <div class="c"><h2>StreamDiffusion Docker</h2>
      <div class="r">
        <button onclick="dockerCmd('start')">Start</button>
        <button class="bs" onclick="dockerCmd('restart')">Restart</button>
        <button class="bd" onclick="dockerCmd('stop')">Stop</button>
      </div>
      <div id="docker-status" style="font-size:.75rem;color:var(--d);margin-top:6px">checking...</div>
    </div>
    <div class="c"><h2>Status</h2><pre id="raw">{}</pre></div>
  </div>
</div>
<script>
const DS='http://localhost:7860';
let _t=null;
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');

// ─── Post-FX state ───
const fx={bloom:false,vignette:false,scanlines:false,chroma:false,saturate:false};
let fxIntensity=0.5;

function toggleFx(btn,name){fx[name]=!fx[name];btn.classList.toggle('active')}
function updateFxIntensity(){fxIntensity=document.getElementById('fxi').value/100;document.getElementById('fxi-v').textContent=Math.round(fxIntensity*100)+'%'}

function applyPostFx(){
  const i=fxIntensity;
  if(fx.bloom){ctx.globalCompositeOperation='lighter';ctx.globalAlpha=0.12*i;ctx.filter=`blur(${8*i}px)`;ctx.drawImage(cv,0,0);ctx.filter='none';ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over'}
  if(fx.saturate){ctx.filter=`saturate(${1+1.5*i})`;ctx.drawImage(cv,0,0);ctx.filter='none'}
  if(fx.chroma){ctx.globalCompositeOperation='lighter';ctx.globalAlpha=0.06*i;ctx.drawImage(cv,Math.round(2*i),0);ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over'}
  if(fx.vignette){const g=ctx.createRadialGradient(256,256,100,256,256,360);g.addColorStop(0,'transparent');g.addColorStop(1,`rgba(0,0,0,${0.7*i})`);ctx.fillStyle=g;ctx.fillRect(0,0,512,512)}
  if(fx.scanlines){ctx.fillStyle=`rgba(0,0,0,${0.08*i})`;for(let y=0;y<512;y+=3)ctx.fillRect(0,y,512,1)}
}

// ─── Direct MJPEG stream → Canvas ───
const mjpeg=new Image();
mjpeg.src=DS+'/stream';
function drawLoop(){
  if(mjpeg.complete&&mjpeg.naturalWidth>0){ctx.drawImage(mjpeg,0,0,512,512);applyPostFx()}
  requestAnimationFrame(drawLoop)}
mjpeg.onload=()=>{drawLoop()};
mjpeg.onerror=()=>{setTimeout(()=>{mjpeg.src='';setTimeout(()=>{mjpeg.src=DS+'/stream'},1000)},2000)};

// ─── Audio Reactive ───
let audioCtx=null,analyser=null,audioStream=null,audioActive=false,audioInterval=null;

function toggleAudio(){
  const btn=document.getElementById('audio-btn');
  if(audioActive){stopAudio();btn.textContent='Enable Mic';btn.classList.remove('active');return}
  navigator.mediaDevices.getUserMedia({audio:true}).then(stream=>{
    audioStream=stream;audioCtx=new AudioContext();analyser=audioCtx.createAnalyser();
    analyser.fftSize=256;analyser.smoothingTimeConstant=0.8;
    audioCtx.createMediaStreamSource(stream).connect(analyser);
    audioActive=true;btn.textContent='Mic Active';btn.classList.add('active');
    audioInterval=setInterval(sendAudio,100);
  }).catch(err=>{console.error('Mic access denied:',err)})
}

function stopAudio(){
  audioActive=false;clearInterval(audioInterval);
  if(audioStream)audioStream.getTracks().forEach(t=>t.stop());
  if(audioCtx)audioCtx.close();audioCtx=null;analyser=null;audioStream=null;
}

function sendAudio(){
  if(!analyser)return;
  const data=new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteFrequencyData(data);
  const avg=(arr)=>arr.reduce((a,b)=>a+b,0)/arr.length/255;
  const bass=avg(data.slice(0,8)),mid=avg(data.slice(8,40)),treble=avg(data.slice(40,80));
  // Simple beat detection: bass spike above threshold
  const beat=bass>0.6;
  // Update viz bars
  document.getElementById('bar-bass').style.height=Math.round(bass*30)+'px';
  document.getElementById('bar-mid').style.height=Math.round(mid*30)+'px';
  document.getElementById('bar-treble').style.height=Math.round(treble*30)+'px';
  fetch('/api/audio',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({bass,mid,treble,beat})}).catch(()=>{})
}

// ─── Controls ───
function gv(id){return document.getElementById(id).value}

async function zap(){
  const p=gv('pr');if(!p)return;
  document.getElementById('zap-result').textContent='transforming...';
  const r=await fetch('/api/zap',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:p})});
  const d=await r.json();
  document.getElementById('zap-result').textContent=(d.seed==='api'?'[FLUX] ':'')+( d.prompt||d.reason||'error');
  document.getElementById('pr').value='';
  loadGallery();
}

function lv(){
  const fb=gv('fb')/100,gs=gv('gs')/100,dt=gv('dt')/100,ns=gv('ns')/1000;
  document.getElementById('fb-v').textContent=fb.toFixed(2);
  document.getElementById('gs-v').textContent=gs.toFixed(2);
  document.getElementById('dt-v').textContent=dt.toFixed(2);
  document.getElementById('ns-v').textContent=ns.toFixed(3);
  clearTimeout(_t);_t=setTimeout(()=>{
    fetch('/api/feed',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({feedback:fb,noise:ns,guidance:gs,delta:dt})}).catch(console.error)},300)
}

async function sn(){await fetch('/api/feed',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({negative_prompt:gv('neg')})})}
async function saveFrame(){await fetch('/api/save_frame',{method:'POST'});loadGallery()}
async function showLogo(){await fetch('/api/logo',{method:'POST'})}

function ps(fb,gs,dt,ns){
  document.getElementById('fb').value=fb*100;document.getElementById('gs').value=gs*100;
  document.getElementById('dt').value=dt*100;document.getElementById('ns').value=ns*1000;lv()
}

async function loadGallery(){
  const r=await fetch('/api/gallery');const d=await r.json();
  const g=document.getElementById('gal');g.innerHTML='';
  d.gallery.slice(-20).reverse().forEach(e=>{
    const i=document.createElement('img');
    i.src='/gallery/'+e.filename;i.title=e.prompt;
    i.onclick=async()=>{
      await fetch('/api/replay',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:e.filename})});
      document.getElementById('zap-result').textContent='Replaying: '+e.prompt;
    };g.appendChild(i)})
}

async function poll(){try{
  const r=await fetch('/api/stream_status');const d=await r.json();
  const s=document.getElementById('st');
  if(d.ready){s.textContent='LIVE';s.className='b on';document.getElementById('fps').textContent=(d.fps||0)+' FPS'}
  else{s.textContent='OFFLINE';s.className='b off';document.getElementById('fps').textContent='-- FPS'}
  document.getElementById('raw').textContent=JSON.stringify(d,null,2)
}catch{document.getElementById('st').textContent='OFFLINE';document.getElementById('st').className='b off'}}

document.getElementById('pr').addEventListener('keydown',e=>{if(e.key==='Enter')zap()});
document.getElementById('neg').addEventListener('keydown',e=>{if(e.key==='Enter')sn()});
// ─── Docker control ───
async function dockerCmd(action){
  const el=document.getElementById('docker-status');el.textContent=action+'ing...';
  try{const r=await fetch('/api/docker/'+action,{method:'POST'});const d=await r.json();
    el.textContent=d.status+(d.detail?' — '+d.detail:'');pollDocker()}
  catch(e){el.textContent='error: '+e.message}
}
async function pollDocker(){
  try{const r=await fetch('/api/docker/status');const d=await r.json();
    const el=document.getElementById('docker-status');
    const s=d.status;el.textContent='Container: '+s;
    el.style.color=s==='running'?'#0a0':'#a00'}catch{}}

setInterval(poll,2000);poll();lv();loadGallery();
setInterval(pollDocker,5000);pollDocker();
</script></body></html>"""


# ─── FULLSCREEN ───

FULLSCREEN_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZapViz</title>
<style>
*{margin:0;padding:0}body{background:#000;overflow:hidden;cursor:none}
canvas{width:100vw;height:100vh;display:block;object-fit:contain;image-rendering:auto}
#hud{position:fixed;top:0;left:0;right:0;padding:10px 16px;display:flex;justify-content:space-between;
  opacity:0;transition:opacity .3s;pointer-events:none;z-index:10}
body:hover #hud{opacity:1}
body:hover{cursor:default}
#hud span{color:rgba(247,147,26,.5);font-family:monospace;font-size:.8rem}
#prompt-display{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);color:rgba(247,147,26,.4);
  font-family:'Segoe UI',sans-serif;font-size:1rem;letter-spacing:1px;opacity:0;transition:opacity 1s;
  text-shadow:0 0 10px rgba(0,0,0,.8);pointer-events:none;z-index:10;text-align:center;max-width:80vw}
#prompt-display.show{opacity:1}
</style></head><body>
<canvas id="cv"></canvas>
<div id="hud"><span id="info">-- FPS</span><span id="fx-label"></span></div>
<div id="prompt-display"></div>
<script>
const DS='http://localhost:7860';
let cv=document.getElementById('cv'),ctx=cv.getContext('2d');
let lastPrompt='',fxMode=0;
const fxModes=['none','bloom','vignette','scanlines','dream','rave'];

// Resize canvas to window
function resize(){cv.width=window.innerWidth;cv.height=window.innerHeight}
window.addEventListener('resize',resize);resize();

// ─── Post-FX (fullscreen optimized) ───
function applyFx(mode){
  const w=cv.width,h=cv.height,cx=w/2,cy=h/2;
  if(mode==='bloom'||mode==='dream'){
    ctx.globalCompositeOperation='lighter';ctx.globalAlpha=mode==='dream'?0.18:0.1;
    ctx.filter=mode==='dream'?'blur(12px) saturate(1.5)':'blur(6px)';
    ctx.drawImage(cv,0,0);ctx.filter='none';ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over';
  }
  if(mode==='saturate'||mode==='rave'){
    const hue=mode==='rave'?Date.now()/20%360:0;
    ctx.filter=`saturate(${mode==='rave'?2.5:1.8}) hue-rotate(${hue}deg)`;ctx.drawImage(cv,0,0);ctx.filter='none';
  }
  if(mode==='vignette'||mode==='dream'){
    const r=Math.max(w,h)*0.7;const g=ctx.createRadialGradient(cx,cy,r*0.3,cx,cy,r);
    g.addColorStop(0,'transparent');g.addColorStop(1,'rgba(0,0,0,0.65)');ctx.fillStyle=g;ctx.fillRect(0,0,w,h);
  }
  if(mode==='scanlines'){ctx.fillStyle='rgba(0,0,0,0.06)';for(let y=0;y<h;y+=3)ctx.fillRect(0,y,w,1)}
}

// ─── Direct MJPEG stream → Canvas (upscaled) ───
const mjpeg=new Image();
mjpeg.src=DS+'/stream';
function drawLoop(){
  if(mjpeg.complete&&mjpeg.naturalWidth>0){
    ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';
    ctx.drawImage(mjpeg,0,0,cv.width,cv.height);applyFx(fxModes[fxMode])}
  requestAnimationFrame(drawLoop)}
mjpeg.onload=()=>{drawLoop()};
mjpeg.onerror=()=>{setTimeout(()=>{mjpeg.src='';setTimeout(()=>{mjpeg.src=DS+'/stream'},1000)},2000)};

// ─── Status poll ───
let currentPrompt='';
async function poll(){try{
  const r=await fetch('/api/stream_status');const d=await r.json();
  document.getElementById('info').textContent=(d.fps||0)+' FPS';
  // Show prompt when it changes
  if(d.prompt&&d.prompt!==currentPrompt){
    currentPrompt=d.prompt;const el=document.getElementById('prompt-display');
    el.textContent=currentPrompt;el.classList.add('show');
    setTimeout(()=>el.classList.remove('show'),4000);
  }
}catch{}}
setInterval(poll,2000);poll();

// ─── Keyboard controls ───
document.addEventListener('keydown',e=>{
  if(e.key==='f')document.documentElement.requestFullscreen().catch(()=>{});
  if(e.key===' '||e.key==='e'){fxMode=(fxMode+1)%fxModes.length;
    document.getElementById('fx-label').textContent=fxModes[fxMode]==='none'?'':'FX: '+fxModes[fxMode]}
  // Audio toggle with 'a'
  if(e.key==='a')toggleAudio();
});

// ─── Audio reactive (fullscreen) ───
let audioCtx=null,analyser=null,audioActive=false;
function toggleAudio(){
  if(audioActive){audioActive=false;if(audioCtx)audioCtx.close();audioCtx=null;return}
  navigator.mediaDevices.getUserMedia({audio:true}).then(stream=>{
    audioCtx=new AudioContext();analyser=audioCtx.createAnalyser();
    analyser.fftSize=256;analyser.smoothingTimeConstant=0.8;
    audioCtx.createMediaStreamSource(stream).connect(analyser);
    audioActive=true;setInterval(()=>{
      if(!analyser)return;const data=new Uint8Array(analyser.frequencyBinCount);
      analyser.getByteFrequencyData(data);
      const avg=(arr)=>arr.reduce((a,b)=>a+b,0)/arr.length/255;
      const bass=avg(data.slice(0,8)),mid=avg(data.slice(8,40)),treble=avg(data.slice(40,80));
      fetch('/api/audio',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({bass,mid,treble,beat:bass>0.6})}).catch(()=>{})
    },100)
  }).catch(()=>{})
}
</script></body></html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5001, workers=1)
