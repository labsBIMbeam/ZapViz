# ZapViz ⚡🎨

**Pay-to-Prompt: Lightning-powered real-time AI art installation.**

Guests at a party scan a QR code, pay a Lightning invoice with a prompt as memo, and watch their prompt come alive on a big screen — transformed in real-time at 60fps via StreamDiffusion.

## How it works

```
┌──────────────┐    scan QR     ┌──────────────┐
│  Guest Phone  │ ────────────→ │  LNbits       │
│  (any wallet) │ ←──────────── │  (Lightning)  │
│               │  pay invoice  │               │
└──────────────┘                └──────┬───────┘
                                       │ webhook
                                       ▼
                                ┌──────────────┐
                                │  ZapViz       │
                                │  Controller   │
                                │  (FastAPI)    │
                                └──────┬───────┘
                                       │
                          ┌────────────┼────────────┐
                          ▼            ▼            ▼
                   ┌───────────┐ ┌──────────┐ ┌──────────┐
                   │ Image Gen │ │ Stream   │ │ Party    │
                   │ (DALL-E / │ │ Diffusion│ │ Display  │
                   │  local)   │ │ (GPU)    │ │ (Browser)│
                   └───────────┘ └──────────┘ └──────────┘
```

### Party Flow

1. **Screen shows QR code** — "Zap a prompt, see it live!"
2. **Guest scans QR** — LNURLp pay link with comment field
3. **Guest enters prompt + pays** — e.g. 100 sats minimum
4. **Webhook fires** — LNbits notifies ZapViz controller
5. **Image generated** — from the prompt (DALL-E, local SD, or any backend)
6. **StreamDiffusion transforms** — 60fps real-time variations on the party screen
7. **30-60 seconds later** — back to QR code, next guest

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Payment | LNbits + LNURLp | Lightning invoices with prompt-as-memo |
| Controller | Python 3.12+ / FastAPI | Orchestration, webhooks, state machine |
| Image Gen | DALL-E 3 (swappable) | Initial image from prompt |
| Real-time | StreamDiffusion (Docker + GPU) | 60fps img2img transformation |
| Display | Vanilla HTML/JS | Fullscreen party screen |
| Network | Tailscale | Secure connection between services |

## Architecture

### ZapViz Controller (FastAPI)

```
POST /api/paid        ← LNbits webhook (payment + prompt)
GET  /api/status      → current state (idle/generating/streaming)
WS   /api/ws          → push updates to party display
GET  /                → party display UI (static)
```

### Image Generation (pluggable)

Generators implement a simple interface:

```python
class ImageGenerator(Protocol):
    async def generate(self, prompt: str) -> Image.Image: ...
```

Available backends:
- **DALL-E 3** — OpenAI API, best quality (~$0.04/image)
- **Local SD** — free, needs GPU sharing with StreamDiffusion
- Easy to add more

### StreamDiffusion (Docker)

- Runs as GPU-accelerated Docker container in WSL2
- Receives generated image as img2img input
- Transforms at 60fps using SD-Turbo + xformers
- Streams output as MJPEG to party display

## Project Structure

```
zapviz/
├── main.py              # FastAPI controller
├── config.py            # Settings (LNbits URL, API keys, ports)
├── generators/
│   ├── base.py          # Generator interface
│   ├── dalle.py         # OpenAI DALL-E backend
│   └── local.py         # Local SD backend (future)
├── stream_client.py     # StreamDiffusion WebSocket client
├── static/
│   ├── index.html       # Party display UI
│   ├── app.js           # WebSocket + state machine
│   └── style.css        # Fullscreen styling
├── pyproject.toml
├── .env                 # API keys (gitignored)
└── .gitignore
```

## Requirements

### Hardware
- **GPU**: NVIDIA RTX 4080+ (12GB VRAM minimum)
- **OS**: Windows 11 with WSL2 or Linux

### Software
- Docker Engine + NVIDIA Container Toolkit
- Python 3.12+
- LNbits instance with LNURLp extension
- Lightning node (or hosted wallet)

### StreamDiffusion Setup

StreamDiffusion runs as a Docker container with GPU passthrough:

```bash
# Build (one-time, ~15 min)
cd /path/to/StreamDiffusion
sudo docker build -t streamdiffusion:latest .

# Run img2img demo
sudo docker run --rm --gpus all -p 7860:7860 \
  -e HF_HOME=/cache \
  -v ./hf-cache:/cache \
  -w /streamdiffusion/demo/realtime-img2img \
  streamdiffusion:latest \
  bash -c "pip install 'numpy<2' markdown2 && python main.py --acceleration xformers"
```

After WSL restart, regenerate CDI:
```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml && sudo service docker restart
```

## Setup

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/ZapViz.git
cd ZapViz

# Install dependencies
uv sync

# Configure
cp .env.example .env
# Edit .env with your LNbits URL, API keys, etc.

# Run
uv run python main.py
```

## Configuration

```env
# .env
LNBITS_URL=https://your-lnbits-instance
LNBITS_API_KEY=your-api-key
OPENAI_API_KEY=sk-...          # for DALL-E backend
STREAMDIFFUSION_URL=http://localhost:7860
MIN_SATS=100                   # minimum payment
DISPLAY_DURATION=45            # seconds per prompt
```

## License

MIT
