"""ZapViz seed image generators — API-based high-quality image generation."""

import logging

import httpx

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
                logger.info("Seed image generated via fal.ai (%s), %d bytes", model, len(img_resp.content))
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


async def generate_seed_image(
    prompt: str,
    backend: str = "none",
    fal_api_key: str = "",
    together_api_key: str = "",
    fal_model: str = "schnell",
) -> bytes | None:
    """Generate a high-quality seed image using the configured backend.

    Returns JPEG/PNG bytes or None (caller should fall back to black base).
    """
    if backend == "fal" and fal_api_key:
        return await generate_seed_fal(prompt, fal_api_key, model=fal_model)
    elif backend == "together" and together_api_key:
        return await generate_seed_together(prompt, together_api_key)
    elif backend == "none":
        return None
    else:
        logger.warning("Seed backend '%s' configured but no API key provided", backend)
        return None
