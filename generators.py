"""ZapViz seed image generators — API and local LLM-scene based image generation."""

import io
import json
import logging
import re

import httpx
from PIL import Image, ImageChops, ImageColor, ImageDraw, ImageFilter

from codex_llm import run_codex

logger = logging.getLogger(__name__)


SEED_STYLE_SUFFIX = (
    ", clean digital comic art, realistic proportions, "
    "smooth shading, bold colors, clear outlines, simple background"
)


async def generate_seed_fal(prompt: str, api_key: str, model: str = "schnell") -> bytes | None:
    """Generate a seed image via fal.ai FLUX. Returns JPEG bytes or None on failure."""
    model_map = {
        "schnell": "fal-ai/flux/schnell",
        "pro": "fal-ai/flux/pro",
    }
    endpoint = model_map.get(model, "fal-ai/flux/schnell")
    seed_prompt = prompt + SEED_STYLE_SUFFIX

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                f"https://fal.run/{endpoint}",
                headers={
                    "Authorization": f"Key {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "prompt": seed_prompt,
                    "image_size": "square",
                    "num_images": 1,
                    "enable_safety_checker": False,
                },
            )
            if resp.status_code != 200:
                logger.warning("fal.ai returned %s: %s", resp.status_code, resp.text[:200])
                return None

            data = resp.json()
            image_url = data.get("images", [{}])[0].get("url")
            if not image_url:
                logger.warning("fal.ai response missing image URL: %s", data)
                return None

            img_resp = await client.get(image_url, timeout=10)
            if img_resp.status_code == 200:
                logger.info(
                    "Seed image generated via fal.ai (%s), %d bytes", model, len(img_resp.content)
                )
                return img_resp.content

    except httpx.TimeoutException:
        logger.warning("fal.ai timed out for prompt: %s", prompt[:80])
    except Exception:
        logger.exception("fal.ai seed generation failed")

    return None


async def generate_seed_together(prompt: str, api_key: str) -> bytes | None:
    """Generate a seed image via Together.ai FLUX Schnell. Returns JPEG bytes or None."""
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                "https://api.together.xyz/v1/images/generations",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "black-forest-labs/FLUX.1-schnell-Free",
                    "prompt": prompt,
                    "width": 1024,
                    "height": 1024,
                    "n": 1,
                    "response_format": "url",
                },
            )
            if resp.status_code != 200:
                logger.warning("Together.ai returned %s: %s", resp.status_code, resp.text[:200])
                return None

            data = resp.json()
            image_url = data.get("data", [{}])[0].get("url")
            if not image_url:
                logger.warning("Together.ai response missing image URL")
                return None

            img_resp = await client.get(image_url, timeout=10)
            if img_resp.status_code == 200:
                logger.info("Seed image generated via Together.ai, %d bytes", len(img_resp.content))
                return img_resp.content

    except httpx.TimeoutException:
        logger.warning("Together.ai timed out for prompt: %s", prompt[:80])
    except Exception:
        logger.exception("Together.ai seed generation failed")

    return None


# ─── LLM scene seeds (Codex CLI / Ollama) — simple bold shapes, no API costs ───

SCENE_SYSTEM = """Turn the party prompt into a SIMPLE flat 2D scene as JSON. Rules:
1. Output ONLY JSON, no explanations, exactly this schema:
{"bg":["#0a0a2e","#ff6600"],"shapes":[{"type":"circle","cx":256,"cy":170,"r":90,"color":"#ffd700","glow":true},{"type":"rect","x":40,"y":300,"w":430,"h":212,"color":"#1a1a4e"},{"type":"poly","points":[[0,512],[160,260],[320,512]],"color":"#2d1b69"}]}
2. Canvas is 512x512. "bg" = two hex colors, vertical gradient top to bottom.
3. Max 8 shapes: big bold silhouettes only (sun, mountains, buildings, palm, pyramid).
4. Vivid saturated hex colors, strong contrast against the background.
5. NO tiny details, NO text, NO faces. Simple poster style. "glow" only on 1-2 light sources."""

MAX_SHAPES = 12
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def extract_scene_json(text: str) -> dict | None:
    """Extract the last valid scene-spec JSON object from noisy LLM output."""
    decoder = json.JSONDecoder()
    spec = None
    for match in re.finditer(r"\{", text):
        try:
            candidate, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(candidate, dict) and isinstance(candidate.get("shapes"), list):
            spec = candidate
    return spec


def _color(value, fallback: str = "#888888") -> str:
    return value if isinstance(value, str) and _HEX_RE.match(value) else fallback


def render_scene(spec: dict, size: int = 512) -> bytes:
    """Rasterize a scene spec into JPEG bytes with Pillow. Tolerates junk fields."""
    bg = spec.get("bg") or []
    top = ImageColor.getrgb(_color(bg[0] if len(bg) > 0 else None, "#101030"))
    bottom = ImageColor.getrgb(_color(bg[1] if len(bg) > 1 else None, "#402060"))
    img = Image.new("RGB", (size, size))
    for y in range(size):
        t = y / (size - 1)
        row = tuple(round(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        img.paste(row, (0, y, size, y + 1))

    scale = size / 512  # specs are authored on a 512 canvas
    draw = ImageDraw.Draw(img)
    for shape in spec.get("shapes", [])[:MAX_SHAPES]:
        if not isinstance(shape, dict):
            continue
        color = _color(shape.get("color"))
        try:
            kind = shape.get("type")
            if kind == "circle":
                cx, cy, r = (float(shape[k]) * scale for k in ("cx", "cy", "r"))
                bbox = [cx - r, cy - r, cx + r, cy + r]
                if shape.get("glow"):
                    _draw_glow(img, bbox, color)
                    draw = ImageDraw.Draw(img)
                draw.ellipse(bbox, fill=color)
            elif kind == "rect":
                x, y, w, h = (float(shape[k]) * scale for k in ("x", "y", "w", "h"))
                draw.rectangle([x, y, x + w, y + h], fill=color)
            elif kind == "poly":
                pts = [(float(px) * scale, float(py) * scale) for px, py in shape["points"]]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=color)
        except (KeyError, TypeError, ValueError):
            continue

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=92)
    return out.getvalue()


def _draw_glow(img: Image.Image, bbox: list[float], color: str) -> None:
    """Screen-blend a soft blurred halo behind a light-source shape."""
    halo = Image.new("RGB", img.size, "#000000")
    hd = ImageDraw.Draw(halo)
    pad = (bbox[2] - bbox[0]) * 0.35
    hd.ellipse([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad], fill=color)
    halo = halo.filter(ImageFilter.GaussianBlur(radius=max(2.0, (bbox[2] - bbox[0]) * 0.25)))
    img.paste(ImageChops.screen(img, halo), (0, 0))


async def generate_seed_codex(prompt: str, codex_cmd: str, codex_model: str = "") -> bytes | None:
    """Generate a simple scene seed via Codex CLI (no API cost). Returns JPEG bytes or None."""
    answer = await run_codex(
        f"{SCENE_SYSTEM}\n\nParty prompt: {prompt}", codex_cmd=codex_cmd, model=codex_model
    )
    if not answer:
        return None
    spec = extract_scene_json(answer)
    if not spec:
        logger.warning("Codex scene output had no valid spec: %s", answer[:150])
        return None
    logger.info("Seed scene generated via Codex CLI (%d shapes)", len(spec.get("shapes", [])))
    return render_scene(spec)


async def generate_seed_scene_ollama(prompt: str, url: str, model: str) -> bytes | None:
    """Generate a simple scene seed via local Ollama (format=json). Returns JPEG bytes or None."""
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{url}/api/generate",
                json={
                    "model": model,
                    "system": SCENE_SYSTEM,
                    "prompt": f"Party prompt: {prompt}",
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.7, "num_predict": 500},
                },
            )
            spec = extract_scene_json(r.json().get("response", ""))
            if not spec:
                logger.warning("Ollama scene output had no valid spec")
                return None
            logger.info("Seed scene generated via Ollama (%d shapes)", len(spec.get("shapes", [])))
            return render_scene(spec)
    except Exception:
        logger.exception("Ollama scene generation failed")
    return None


async def generate_seed_image(
    prompt: str,
    backend: str = "none",
    fal_api_key: str = "",
    together_api_key: str = "",
    fal_model: str = "schnell",
    codex_cmd: str = "codex",
    codex_model: str = "",
    ollama_url: str = "",
    ollama_model: str = "",
) -> bytes | None:
    """Generate a seed image using the configured backend.

    Returns JPEG/PNG bytes or None (caller should fall back to black base).
    Backend "codex" falls back to the local Ollama scene generator when the CLI
    is missing or not logged in, so seeds keep working mid-party.
    """
    if backend == "fal" and fal_api_key:
        return await generate_seed_fal(prompt, fal_api_key, model=fal_model)
    elif backend == "together" and together_api_key:
        return await generate_seed_together(prompt, together_api_key)
    elif backend == "codex":
        seed = await generate_seed_codex(prompt, codex_cmd, codex_model)
        if seed is None and ollama_url:
            logger.info("Codex seed failed — falling back to Ollama scene")
            seed = await generate_seed_scene_ollama(prompt, ollama_url, ollama_model)
        return seed
    elif backend == "scene":
        return await generate_seed_scene_ollama(prompt, ollama_url, ollama_model)
    elif backend == "none":
        return None
    else:
        logger.warning("Seed backend '%s' configured but no API key provided", backend)
        return None
