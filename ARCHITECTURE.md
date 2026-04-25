# ZapViz Architecture

ZapViz is split into three runtime concerns:

- LNbits extension: validates payments and calls the Visual API.
- Visual Server: owns SQLite state, media jobs, stream control, and renderer events.
- Renderer laptop: displays the stream, plays audio-reactive overlays, and later blends video drops.

## Current Build Strategy

Finish the Web UI, show control, fullscreen renderer, and postprocessing first. StreamDiffusion V1
is good enough as the build renderer because it already runs locally and exposes the simple stream
API we need. Treat V2, remote GPUs, and video API calls as later pipeline optimizations once the
operator UI and show flow are stable.

## Direct Zap API

LNbits posts paid zaps to the Visual Server:

```http
POST /api/zaps
Authorization: Bearer <VISUAL_API_SECRET>
Content-Type: application/json
```

```json
{
  "payment_hash": "lnbits-payment-hash",
  "sats": 1000,
  "memo": "neon tiger cathedral",
  "paid_at": 1770000000,
  "sender": "optional"
}
```

The endpoint is idempotent by `payment_hash`. It writes to SQLite first, returns `202`, and a
background worker processes pending events with the current stream server.

Local smoke test:

```bash
curl -X POST http://localhost:5001/api/zaps \
  -H "Authorization: Bearer changeme" \
  -H "Content-Type: application/json" \
  -d '{"payment_hash":"test-1","sats":100,"memo":"neon tiger cathedral"}'
```

Inspect state:

```bash
curl http://localhost:5001/api/show/state
curl -H "Authorization: Bearer changeme" http://localhost:5001/api/zaps
curl -H "Authorization: Bearer changeme" http://localhost:5001/api/media_jobs
```

## Renderer API

- `GET /api/show/state`: recent zap events, media jobs, and renderer status.
- `WS /ws/show`: live event envelopes such as `zap_queued`, `zap_processing`, and `zap_streaming`.
- `GET /stream`: proxied current StreamDiffusion MJPEG stream.
- `GET /frame`: current StreamDiffusion frame.

## Media Pipeline

Current implementation:

1. `/api/zaps` writes `zap_events`.
2. Visual worker claims the oldest pending event.
3. Worker calls the existing `zap()` path.
4. Existing path transforms the prompt, optionally creates a seed image, sends image + prompt to
   the current `stream_server.py`, and stages feedback/noise.
5. Worker records a `stream_seed` job and emits renderer events.

Future adapters:

- `streamdiffusion_v2`: replace only the stream backend behind the same stream API.
- `video_api`: create a `video_clip` media job, poll provider completion, then emit a renderer
  event for the laptop to crossfade the clip over the live stream.
- `mock`: local laptop test mode with static media and no paid external calls.
