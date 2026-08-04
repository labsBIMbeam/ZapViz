# ZapViz

Lightning-powered real-time AI art installation for parties.

Guests scan a QR code, pay sats with a prompt, and watch their idea evolve live on a big screen at 30-60fps via StreamDiffusion.

## How It Works

1. Screen shows QR code (LNURLp) -- "Zap a prompt, see it live!"
2. Guest scans with any Lightning wallet, types a prompt, pays (e.g. 100 sats)
3. ZapViz polls LNbits, picks up the payment + prompt comment
4. LLM (Ollama/Groq) transforms the raw prompt into a visual scene description
5. Optionally generates a high-quality seed image via FLUX (fal.ai / Together.ai)
6. Seed image + prompt are sent to StreamDiffusion (GPU Docker container)
7. StreamDiffusion runs continuous img2img at 30-60fps, streamed as MJPEG
8. The art evolves on the party screen with feedback loops, noise, and auto-drift

## Architecture

```
Guest Phone                LNbits
  scan QR  ──────────────>  (Lightning)
  pay sats <──────────────
                               │ poll every 10s
                               v
                         ZapViz Controller ──> Ollama / Groq
                          (FastAPI :5001)       (prompt enhancement)
                               │
                    ┌──────────┼──────────┐
                    v          v          v
              fal.ai /    StreamDiffusion  Fullscreen
              Together    (Docker :7860)   Browser Display
              (seed img)   img2img MJPEG   (party screen)
```

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/ZapViz.git
cd ZapViz
uv sync                        # or: pip install -r requirements.txt
cp .env.example .env           # fill in your keys
```

Start the StreamDiffusion Docker container (requires NVIDIA GPU + WSL2 on Windows):

```bash
docker run -d --name streamdiff --gpus all -p 7860:7860 \
  -e HF_HOME=/cache -e HF_HUB_OFFLINE=1 -e ACCEL=tensorrt -e MODEL=KBlueLeaf/kohaku-v2.1 \
  -e VAE=madebyollin/taesd -e STEPS=22,32,45 \
  -v ./hf-cache:/cache \
  -v ./stream_server.py:/streamdiffusion/stream_server.py \
  -w /streamdiffusion \
  streamdiffusion:latest \
  bash -c "pip install 'numpy<2' 'cuda-python<12.4' fastapi uvicorn -q && python stream_server.py"
```

Then run the controller:

```bash
uv run python prototype.py
# Open http://localhost:5001
```

## Configuration

All settings live in `.env`. Key variables:

| Variable | Default | Description |
|---|---|---|
| `PORT` | `5001` | Controller web UI port |
| `HOST_SECRET` | `changeme` | Admin secret |
| `STREAM_URL` | `http://localhost:7860` | StreamDiffusion container URL |
| `LNBITS_URL` | -- | Your LNbits instance URL |
| `LNBITS_API_KEY` | -- | LNbits invoice/read key |
| `LNBITS_LNURLP` | -- | LNURLp string for QR code |
| `MIN_SATS` | `100` | Minimum payment to trigger a zap |
| `DISPLAY_DURATION` | `60` | Seconds per prompt on screen |
| `STREAM_INTERVAL` | `0.5` | Stream polling interval (seconds) |
| `STYLES` | `bitcoin,arc2,neon,brutalist` | Available style presets |
| `PROMPT_BACKEND` | `ollama` | Prompt enhancement: `ollama`, `groq`, or `none` |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API URL |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Ollama model for prompt enhancement |
| `GROQ_API_KEY` | -- | Groq API key (free tier: 30 req/min) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `SEED_BACKEND` | `none` | Seed image generation: `fal`, `together`, or `none` |
| `FAL_API_KEY` | -- | fal.ai API key (~$0.003/image with Schnell) |
| `FAL_MODEL` | `schnell` | fal.ai model: `schnell` or `pro` |
| `TOGETHER_API_KEY` | -- | Together.ai API key (free tier available) |

## Features

- **Lightning payments** -- LNbits polling with LNURLp, prompt-as-comment
- **LLM prompt enhancement** -- raw user input transformed into rich visual prompts (Ollama or Groq)
- **Seed image generation** -- optional high-quality FLUX seed via fal.ai or Together.ai
- **Real-time streaming** -- StreamDiffusion img2img at 30-60fps, served as MJPEG
- **Feedback loop** -- output feeds back as input, art continuously evolves
- **Per-frame noise** -- pixel shifts, brightness pulses, and random noise for organic feel
- **Auto-drift mode** -- LLM generates new 4-word party prompts every 30s with smooth feedback oscillation
- **Gallery** -- frames saved with EXIF metadata, replayable from the UI
- **Docker model switching** -- swap SD 1.5 models from the dashboard (rebuilds TensorRT)
- **Base image upload** -- upload custom seed images or select from test images

## Models

StreamDiffusion model presets (SD 1.5, all fit in 12GB VRAM with TensorRT):

| Preset | Model | Notes |
|---|---|---|
| `kohaku` | KBlueLeaf/kohaku-v2.1 | Recommended default |
| `dreamshaper` | Lykon/dreamshaper-8 | Stylized output |
| `realistic5` | SG161222/Realistic_Vision_V5.1_noVAE | Photorealistic |
| `realistic6` | SG161222/Realistic_Vision_V6.0_B1_noVAE | Photorealistic v6 |
| `sdturbo` | stabilityai/sd-turbo | Fastest, no LoRA needed |

## Pages

- `/` -- Control dashboard (prompt input, sliders, gallery, Docker controls, payment feed)
- `/fullscreen` -- Party display (MJPEG stream, fullscreen button, QR overlay)
- `/beamer` -- Beamer output (same as fullscreen, intended for projector)

## API

Key endpoints on the controller (`localhost:5001`):

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/zap` | Send a prompt (main entry point) |
| `POST` | `/api/paid` | LNbits webhook (payment + memo) |
| `GET` | `/api/qr` | QR code PNG for the LNURLp link |
| `GET` | `/api/payments` | Recent payment feed + totals |
| `POST` | `/api/feed` | Direct control: feedback, noise, guidance, delta |
| `POST` | `/api/drift` | Enable/disable auto-drift mode |
| `GET` | `/api/gallery` | Gallery entries with metadata |
| `POST` | `/api/replay` | Replay a gallery image as base + prompt |
| `GET` | `/api/stream_status` | StreamDiffusion pipeline status + FPS |
| `GET` | `/api/models` | Available model presets |
| `POST` | `/api/docker/switch_model` | Recreate container with a different model |
| `GET` | `/stream` | Proxied MJPEG stream |
| `GET` | `/frame` | Single JPEG frame |

## Requirements

- **GPU**: NVIDIA with 12GB+ VRAM (RTX 3060+ / RTX 4080+)
- **Docker** + NVIDIA Container Toolkit (WSL2 on Windows)
- **Python 3.12+**
- **LNbits** instance with LNURLp extension
- **Ollama** (optional, for prompt enhancement)
- **fal.ai** or **Together.ai** account (optional, for FLUX seed images)

## 600B Context

ZapViz was born for the 600 parties -- one window of the 600 Billion ecosystem:

- **Same LNbits** -- party tickets (LNbits Events extension) and zap prompts run on the same
  instance, `lnbits.600.wtf`.
- **Physical twin** -- the zap→art loop on the party screen mirrors the zap→growth loop of
  [PalaceOfCulture](https://github.com/600-000-000-000/PalaceOfCulture), where locked sats grow
  into world objects.
- **Reference contract** -- the `POST /api/paid` webhook (payment + memo) doubles as the
  reference for the in-game sats shop.

## License

MIT
