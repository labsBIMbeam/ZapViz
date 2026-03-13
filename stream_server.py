"""ZapViz Stream Server — real-time img2img MJPEG streaming via StreamDiffusion."""

import asyncio
import base64
import io
import math
import os
import sys
import threading
import time

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from utils.wrapper import StreamDiffusionWrapper

app = FastAPI(title="ZapViz Stream")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global State ───

current_prompt = os.environ.get("PROMPT", "bitcoin orange cyberpunk cathedral, digital art")
base_image: Image.Image | None = None
current_frame: Image.Image | None = None
latest_jpeg: bytes = b""
frame_lock = threading.Lock()
wrapper: StreamDiffusionWrapper | None = None
fps_value = 0
feedback_strength = float(os.environ.get("FEEDBACK", "0.4"))  # 0=always base, 1=full feedback
noise_strength = float(os.environ.get("NOISE", "0.05"))  # per-frame noise to prevent convergence
prompt_dirty = False


def create_base_image() -> Image.Image:
    """Create a default base image — dark gradient with noise."""
    w, h = 512, 512
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    # Dark bitcoin-orange gradient
    for y in range(h):
        r = int(30 + 40 * (y / h))
        g = int(10 + 20 * (y / h))
        b = int(5 + 10 * (y / h))
        arr[y, :] = [r, g, b]
    # Add noise
    noise = np.random.randint(0, 25, (h, w, 3), dtype=np.uint8)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def init_wrapper():
    """Initialize StreamDiffusion wrapper in img2img mode."""
    global wrapper, base_image, current_frame

    print(f"[stream] Initializing img2img pipeline...")
    print(f"[stream] Prompt: {current_prompt}")
    print(f"[stream] Feedback: {feedback_strength}")

    accel = os.environ.get("ACCEL", "tensorrt")
    steps = [int(x) for x in os.environ.get("STEPS", "32").split(",")]
    print(f"[stream] Acceleration: {accel}, steps: {steps}")

    wrapper = StreamDiffusionWrapper(
        mode="img2img",
        model_id_or_path=os.environ.get("MODEL", "KBlueLeaf/kohaku-v2.1"),
        lcm_lora_id=os.environ.get("LORA", "latent-consistency/lcm-lora-sdv1-5"),
        vae_id=os.environ.get("VAE", "madebyollin/taesd"),
        device=torch.device("cuda"),
        dtype=torch.float16,
        acceleration=accel,
        t_index_list=steps,
        warmup=10,
        use_safety_checker=False,
        cfg_type="none",
    )

    base_image = create_base_image()
    current_frame = base_image.copy()

    wrapper.prepare(
        prompt=current_prompt,
        num_inference_steps=50,
    )
    print("[stream] Pipeline ready")


def generation_loop():
    """Generate frames as fast as possible in a dedicated thread."""
    global latest_jpeg, current_frame, fps_value, prompt_dirty

    frame_count = 0
    last_fps_time = time.time()

    while True:
        try:
            if wrapper is None:
                time.sleep(0.1)
                continue

            # Re-prepare if prompt changed
            if prompt_dirty:
                wrapper.prepare(prompt=current_prompt, num_inference_steps=50)
                prompt_dirty = False
                print(f"[stream] Prompt updated: {current_prompt}")

            # Blend previous output with base image (feedback loop)
            if feedback_strength < 1.0 and base_image is not None:
                input_img = Image.blend(base_image, current_frame, feedback_strength)
            else:
                input_img = current_frame

            # Per-frame perturbation to prevent convergence
            if noise_strength > 0:
                # 1) Spatial drift — shift image by a few random pixels
                max_shift = max(1, int(noise_strength * 80))  # 0.03 → ~2px, 0.1 → 8px
                dx = np.random.randint(-max_shift, max_shift + 1)
                dy = np.random.randint(-max_shift, max_shift + 1)
                arr = np.array(input_img)
                arr = np.roll(arr, dx, axis=1)
                arr = np.roll(arr, dy, axis=0)

                # 2) Time-based color pulse — slow sine wave on brightness
                t = time.time()
                pulse = 1.0 + noise_strength * 2.0 * math.sin(t * 1.5)
                arr = np.clip(arr.astype(np.float32) * pulse, 0, 255)

                # 3) Per-pixel noise on top
                noise = np.random.randint(
                    -int(noise_strength * 255),
                    int(noise_strength * 255) + 1,
                    (512, 512, 3),
                    dtype=np.int16,
                )
                arr = np.clip(arr.astype(np.int16) + noise, 0, 255)
                input_img = Image.fromarray(arr.astype(np.uint8))

            # Generate next frame
            output = wrapper(image=input_img)
            current_frame = output

            # Encode to JPEG
            buf = io.BytesIO()
            output.save(buf, format="JPEG", quality=75)
            jpeg_bytes = buf.getvalue()

            with frame_lock:
                latest_jpeg = jpeg_bytes

            frame_count += 1
            now = time.time()
            if now - last_fps_time >= 1.0:
                fps_value = frame_count
                frame_count = 0
                last_fps_time = now

        except Exception as e:
            print(f"[stream] Generation error: {e}")
            time.sleep(0.1)


# ─── Routes ───


@app.get("/stream")
async def mjpeg_stream():
    """MJPEG video stream — use as <img src='/stream'>."""
    async def generate():
        while True:
            with frame_lock:
                frame = latest_jpeg
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                    + frame
                    + b"\r\n"
                )
            await asyncio.sleep(0.02)  # ~50fps cap for MJPEG delivery

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/frame")
async def single_frame():
    """Get a single JPEG frame."""
    with frame_lock:
        frame = latest_jpeg
    if not frame:
        return JSONResponse({"error": "no frame"}, status_code=503)
    return StreamingResponse(io.BytesIO(frame), media_type="image/jpeg")


@app.post("/api/prompt")
async def update_prompt(data: dict):
    """Update the generation prompt."""
    global current_prompt, prompt_dirty
    current_prompt = data.get("prompt", current_prompt)
    prompt_dirty = True
    return {"status": "ok", "prompt": current_prompt}


@app.post("/api/image")
async def update_base_image(data: dict):
    """Set a new base image (base64 encoded)."""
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
    """Set feedback strength (0.0 = always base image, 1.0 = full feedback loop)."""
    global feedback_strength
    feedback_strength = max(0.0, min(1.0, float(data.get("strength", 0.85))))
    return {"status": "ok", "feedback": feedback_strength}


@app.post("/api/noise")
async def update_noise(data: dict):
    """Set per-frame noise strength (0.0 = none, 0.1 = heavy)."""
    global noise_strength
    noise_strength = max(0.0, min(0.1, float(data.get("strength", 0.03))))
    return {"status": "ok", "noise": noise_strength}


@app.get("/api/status")
async def status():
    """Current stream status."""
    return {
        "fps": fps_value,
        "prompt": current_prompt,
        "feedback": feedback_strength,
        "noise": noise_strength,
        "ready": wrapper is not None,
    }


@app.on_event("startup")
async def startup():
    """Initialize pipeline and start generation thread."""
    init_wrapper()
    thread = threading.Thread(target=generation_loop, daemon=True)
    thread.start()
    print(f"[stream] MJPEG stream at http://0.0.0.0:7860/stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, workers=1)
