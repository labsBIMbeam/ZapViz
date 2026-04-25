# Vast.ai StreamDiffusionV2

This is the first remote target for StreamDiffusionV2. Use Vast.ai for the V2
renderer and keep the laptop on ZapViz WebUI, audio, show control, and fullscreen.

## Hardware Target

Use a verified on-demand instance with:

- GPU VRAM: 48 GiB minimum for serious testing; 80 GiB is preferred.
- Disk: 100 GiB minimum for image layers, models, logs, and cache.
- Direct ports: expose container port `7860`.
- Good network: the first model download is about 22 GiB for the core profile.

The local RTX 4080 Laptop GPU failed at 12 GiB VRAM while moving the V2 pipeline
to CUDA, so do not spend more time trying that path for the web demo. A 24 GiB
GPU may still be tight; use A6000, RTX 6000 Ada, L40S, A100, or H100 first.

## Startup Time And Cost Control

Keep code, model data, and runtime state separate:

- Docker image: StreamDiffusionV2 code, dependencies, entrypoint.
- Model volume: Wan 1.3B, DMD checkpoint, TAEHV, and Hugging Face cache.
- Runtime: logs and temporary files.

The first cold start has to pull the Docker image and download the core model
profile. Expect roughly 20-30 GiB of model data and budget 15-45 minutes,
depending on host network and Hugging Face speed.

Subsequent starts should skip model download and only load the model into GPU.
Expect a few minutes instead of a full setup, assuming the model directory is
still present.

Vast.ai storage behavior matters:

- Container storage survives stop/reboot, but is deleted when the instance is
  destroyed and still costs storage while stopped.
- Vast volumes survive instance destruction and are mounted at `/data`, but are
  tied to the same physical machine.
- The onstart script automatically uses `/data/StreamDiffusionV2` when `/data`
  exists; otherwise it falls back to `/workspace/StreamDiffusionV2`.

For short experiments, keep the instance stopped instead of destroyed if the
host is good. For repeatable testing on the same Vast machine, create a volume.
If the host is unreliable, destroy it and accept one fresh model download on the
next machine.

## Image

Build and push the image before creating the instance:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\publish_streamdiffusionv2_image.ps1 `
  -TargetImage ghcr.io/YOUR_ORG/zapviz-streamdiffusionv2:latest `
  -Build `
  -Push
```

If the registry is private, configure Vast.ai image credentials. For first tests,
a public temporary image is simpler.

## Instance Shape

Use the JSON template in `deploy/vastai/create_instance.example.json` and replace
`ghcr.io/YOUR_ORG/zapviz-streamdiffusionv2:latest`.

The template uses `jupyter_direct` because it gives us SSH/Jupyter access for
debugging. Vast.ai replaces the image entrypoint for SSH/Jupyter runtypes, so the
template uses:

```text
onstart: vastai-streamdiffusionv2-onstart
```

That script is copied into the Docker image and does three things:

- downloads models if missing, preferring `/data/StreamDiffusionV2` when a
  Vast volume is mounted
- starts the V2 demo on port `7860`
- writes logs, preferring `/data/logs` when a Vast volume is mounted

## API Create Flow

Search for offers:

```bash
curl -X POST "https://console.vast.ai/api/v0/bundles/" \
  -H "Authorization: Bearer $VAST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "gpu_ram": {"gte": 24000},
    "num_gpus": {"gte": 1},
    "reliability": {"gte": 0.99},
    "verified": {"eq": true},
    "rentable": {"eq": true},
    "type": "ondemand",
    "limit": 5
  }'
```

Create the instance:

```bash
curl -X PUT "https://console.vast.ai/api/v0/asks/OFFER_ID/" \
  -H "Authorization: Bearer $VAST_API_KEY" \
  -H "Content-Type: application/json" \
  -d @deploy/vastai/create_instance.example.json
```

Then open the mapped public port for internal `7860` in the Vast.ai console.

## Verify

Inside the instance:

```bash
tail -f /data/logs/streamdiffusionv2_setup.log || \
  tail -f /workspace/logs/streamdiffusionv2_setup.log
tail -f /data/logs/streamdiffusionv2.log || tail -f /workspace/logs/streamdiffusionv2.log
curl -I http://127.0.0.1:7860
nvidia-smi
```

From the laptop:

```bash
curl -I http://VAST_PUBLIC_HOST:VAST_MAPPED_PORT
```

Only after this works should ZapViz point its V2 adapter at the Vast endpoint.
