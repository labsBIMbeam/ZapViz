"""ZapViz Stream Server — real-time img2img MJPEG streaming via StreamDiffusion."""

import asyncio
import base64
import io
import math
import os
import queue
import sys
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from PIL import Image, ImageEnhance

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from utils.wrapper import StreamDiffusionWrapper


@asynccontextmanager
async def lifespan(app):
    """Initialize pipeline and start the prep/GPU/encode pipeline threads."""
    init_wrapper()
    for target in (prep_loop, gpu_loop, encode_loop):
        threading.Thread(target=target, daemon=True).start()
    print(f"[stream] MJPEG stream at http://0.0.0.0:7860/stream")
    yield


app = FastAPI(title="ZapViz Stream", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ─── State ───

current_prompt = os.environ.get("PROMPT", "bitcoin orange cyberpunk cathedral, digital art")
negative_prompt = os.environ.get(
    "NEG_PROMPT",
    "text, letters, words, typography, logo, watermark, signature, blurry, low quality, "
    "deformed, artifacts, noise",
)
base_image: Image.Image | None = None
current_frame: Image.Image | None = None
latest_jpeg: bytes = b""
latest_frame_id = 0
frame_lock = threading.Lock()
wrapper: StreamDiffusionWrapper | None = None
fps_value = 0
feedback_strength = float(os.environ.get("FEEDBACK", "0.7"))
noise_strength = float(os.environ.get("NOISE", "0.0"))
guidance_scale = float(os.environ.get("GUIDANCE", "1.0"))
delta = float(os.environ.get("DELTA", "0.5"))
prompt_dirty = False
# Frame pacing. 0 = run flat out. A cap the GPU can always meet trades peak fps for
# an even cadence and idle time between frames, which keeps the laptop cooler and
# stops the throttle spiral. It can never raise fps above what the hardware delivers.
target_fps = float(os.environ.get("TARGET_FPS", "0"))


def create_base_image() -> Image.Image:
    """Pure black fallback."""
    return Image.new("RGB", (512, 512), (0, 0, 0))


def init_wrapper():
    """Initialize StreamDiffusion wrapper in img2img mode."""
    global wrapper, base_image, current_frame

    print("[stream] Initializing img2img pipeline...")
    print(f"[stream] Prompt: {current_prompt}")

    accel = os.environ.get("ACCEL", "tensorrt")
    steps = [int(x) for x in os.environ.get("STEPS", "22,32,45").split(",")]
    cfg = os.environ.get("CFG_TYPE", "none")
    model = os.environ.get("MODEL", "KBlueLeaf/kohaku-v2.1")
    vae = os.environ.get("VAE", "madebyollin/taesd")
    print(f"[stream] Model: {model}, Accel: {accel}, Steps: {steps}, CFG: {cfg}")

    vae_kwargs = {}
    if vae and vae != "default":
        vae_kwargs["vae_id"] = vae
        vae_kwargs["use_tiny_vae"] = True
    else:
        vae_kwargs["use_tiny_vae"] = False

    lora = os.environ.get("LORA", "latent-consistency/lcm-lora-sdv1-5")
    if lora.lower() == "none":
        lora = ""
    lora_kwargs = {"lcm_lora_id": lora} if lora else {}
    print(f"[stream] LoRA: {lora or 'none'}")

    wrapper = StreamDiffusionWrapper(
        mode="img2img",
        model_id_or_path=model,
        device=torch.device("cuda"),
        dtype=torch.float16,
        acceleration=accel,
        t_index_list=steps,
        warmup=int(os.environ.get("WARMUP", "10")),
        use_safety_checker=False,
        cfg_type=cfg,
        **lora_kwargs,
        **vae_kwargs,
    )

    base_image = create_base_image()
    current_frame = base_image.copy()

    wrapper.prepare(
        prompt=current_prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=50,
        guidance_scale=guidance_scale,
        delta=delta,
    )
    print("[stream] Pipeline ready")


# ─── Generation pipeline ───
#
# Three stages in separate threads so the GPU never waits on CPU work:
#   prep_loop   — blend base + newest output, apply noise, one frame ahead
#   gpu_loop    — StreamDiffusion inference (the only wrapper owner)
#   encode_loop — JPEG encoding, off the critical path
# Feedback intentionally trails by one frame (prep uses the newest *completed*
# output while the GPU renders the next one) — invisible in a drifting loop,
# and it is what lets prep and inference overlap. NumPy/PIL/CUDA all release
# the GIL, so the stages genuinely run in parallel.

input_q: queue.Queue = queue.Queue(maxsize=1)   # blocking put = one frame ahead, no stale buildup
encode_q: queue.Queue = queue.Queue(maxsize=2)  # drop-oldest if the encoder ever falls behind


def apply_noise(img: Image.Image, strength: float) -> Image.Image:
    """Pixel shift + brightness pulse + additive noise in a few int16 passes (no float64)."""
    pulse = 1.0 + strength * 2.0 * math.sin(time.time() * 1.5)
    img = ImageEnhance.Brightness(img).enhance(pulse)

    max_shift = max(1, int(strength * 80))
    dx = np.random.randint(-max_shift, max_shift + 1)
    dy = np.random.randint(-max_shift, max_shift + 1)
    arr = np.asarray(img, dtype=np.int16)
    if dx or dy:
        arr = np.roll(arr, (dy, dx), axis=(0, 1))

    amp = int(strength * 255)
    if amp:
        arr = arr + np.random.randint(-amp, amp + 1, arr.shape, dtype=np.int16)
    np.clip(arr, 0, 255, out=arr)
    return Image.fromarray(arr.astype(np.uint8))


def prep_loop():
    """Build the next input frame from the newest completed output."""
    while True:
        try:
            frame = current_frame
            if wrapper is None or frame is None:
                time.sleep(0.05)
                continue

            if feedback_strength < 1.0 and base_image is not None:
                input_img = Image.blend(base_image, frame, feedback_strength)
            else:
                input_img = frame

            if noise_strength > 0:
                input_img = apply_noise(input_img, noise_strength)

            input_q.put(input_img)
        except Exception as e:
            print(f"[stream] prep error: {e}")
            time.sleep(0.1)


def gpu_loop():
    """Run StreamDiffusion on prepped frames; owns the wrapper and prompt changes."""
    global current_frame, fps_value, prompt_dirty

    frame_count = 0
    last_fps_time = time.time()

    while True:
        try:
            if wrapper is None:
                time.sleep(0.1)
                continue

            # Re-prepare if prompt/guidance/delta changed
            if prompt_dirty:
                wrapper.prepare(
                    prompt=current_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=50,
                    guidance_scale=guidance_scale,
                    delta=delta,
                )
                prompt_dirty = False
                # Warmup frames to flush stale latents
                warmup_img = current_frame if current_frame is not None else base_image
                if warmup_img is not None:
                    for _ in range(3):
                        try:
                            wrapper(image=warmup_img)
                        except Exception:
                            break
                print(f"[stream] Prompt updated: {current_prompt}")

            input_img = input_q.get()
            started = time.time()
            output = wrapper(image=input_img)
            current_frame = output

            if encode_q.full():
                try:
                    encode_q.get_nowait()
                except queue.Empty:
                    pass
            encode_q.put(output)

            frame_count += 1
            now = time.time()
            if now - last_fps_time >= 1.0:
                fps_value = frame_count
                frame_count = 0
                last_fps_time = now

            # Pace to the target: sleep only the leftover budget, so a GPU that is
            # already slower than the target is never delayed further.
            if target_fps > 0:
                leftover = (1.0 / target_fps) - (time.time() - started)
                if leftover > 0:
                    time.sleep(leftover)

        except Exception as e:
            print(f"[stream] gpu error: {e}")
            time.sleep(0.1)


def encode_loop():
    """JPEG-encode finished frames for /frame and /stream."""
    global latest_jpeg, latest_frame_id

    while True:
        try:
            output = encode_q.get()
            buf = io.BytesIO()
            output.save(buf, format="JPEG", quality=75)
            with frame_lock:
                latest_jpeg = buf.getvalue()
                latest_frame_id += 1
        except Exception as e:
            print(f"[stream] encode error: {e}")
            time.sleep(0.1)


# ─── Routes ───

@app.get("/stream")
async def mjpeg_stream():
    """MJPEG video stream."""
    async def generate():
        last_sent_id = -1
        while True:
            with frame_lock:
                frame = latest_jpeg
                frame_id = latest_frame_id
            if frame and frame_id != last_sent_id:
                last_sent_id = frame_id
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                    + frame + b"\r\n"
                )
            else:
                await asyncio.sleep(0.01)
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/frame")
async def single_frame():
    """Single JPEG frame."""
    with frame_lock:
        frame = latest_jpeg
    if not frame:
        return JSONResponse({"error": "no frame"}, status_code=503)
    return Response(content=frame, media_type="image/jpeg")


@app.post("/api/prompt")
async def update_prompt(data: dict):
    global current_prompt, prompt_dirty
    current_prompt = data.get("prompt", current_prompt)
    prompt_dirty = True
    return {"status": "ok", "prompt": current_prompt}


@app.post("/api/image")
async def update_base_image(data: dict):
    global base_image, current_frame
    b64 = data.get("image_base64", "")
    if b64:
        img_bytes = base64.b64decode(b64)
        base_image = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((512, 512))
        current_frame = base_image.copy()
        return {"status": "ok"}
    return {"status": "error", "reason": "no image_base64"}


@app.post("/api/feedback")
async def update_feedback(data: dict):
    global feedback_strength
    feedback_strength = max(0.0, min(1.0, float(data.get("strength", 0.7))))
    return {"status": "ok", "feedback": feedback_strength}


@app.post("/api/noise")
async def update_noise(data: dict):
    global noise_strength
    noise_strength = max(0.0, min(0.1, float(data.get("strength", 0.0))))
    return {"status": "ok", "noise": noise_strength}


@app.post("/api/guidance")
async def update_guidance(data: dict):
    global guidance_scale, prompt_dirty
    guidance_scale = max(0.5, min(5.0, float(data.get("scale", 1.0))))
    prompt_dirty = True
    return {"status": "ok", "guidance_scale": guidance_scale}


@app.post("/api/delta")
async def update_delta(data: dict):
    global delta, prompt_dirty
    delta = max(0.0, min(3.0, float(data.get("delta", 0.5))))
    prompt_dirty = True
    return {"status": "ok", "delta": delta}


@app.post("/api/negative")
async def update_negative(data: dict):
    global negative_prompt, prompt_dirty
    negative_prompt = data.get("prompt", "")
    prompt_dirty = True
    return {"status": "ok", "negative_prompt": negative_prompt}


@app.post("/api/target_fps")
async def update_target_fps(data: dict):
    """Cap the generation rate. 0 = uncapped."""
    global target_fps
    target_fps = max(0.0, min(60.0, float(data.get("fps", 0))))
    return {"status": "ok", "target_fps": target_fps}


@app.post("/api/reset")
async def reset_frame():
    global current_frame
    if base_image is not None:
        current_frame = base_image.copy()
        return {"status": "ok"}
    return {"status": "error", "reason": "no base image"}


@app.get("/api/status")
async def status():
    return {
        "fps": fps_value,
        "target_fps": target_fps,
        "prompt": current_prompt,
        "negative_prompt": negative_prompt,
        "feedback": feedback_strength,
        "noise": noise_strength,
        "guidance_scale": guidance_scale,
        "delta": delta,
        "ready": wrapper is not None,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, workers=1)
