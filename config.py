"""ZapViz configuration from environment variables."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)


@dataclass
class Settings:
    """Application settings loaded from .env."""

    port: int = int(os.getenv("PORT", "5001"))
    host_secret: str = os.getenv("HOST_SECRET", "changeme")
    stream_url: str = os.getenv("STREAM_URL", "http://localhost:7860")
    auto_start_sd: bool = os.getenv("AUTO_START_SD", "true").lower() == "true"
    visual_api_secret: str = os.getenv("VISUAL_API_SECRET", os.getenv("HOST_SECRET", "changeme"))
    visual_db_path: str = os.getenv("VISUAL_DB_PATH", "zapviz.sqlite")
    video_backend: str = os.getenv("VIDEO_BACKEND", "none")  # none | fal | runway | mock
    lnbits_url: str = os.getenv("LNBITS_URL", "")
    lnbits_api_key: str = os.getenv("LNBITS_API_KEY", "")
    lnbits_lnurlp: str = os.getenv("LNBITS_LNURLP", "")
    lnbits_poll_enabled: bool = os.getenv("LNBITS_POLL_ENABLED", "false").lower() == "true"
    min_sats: int = int(os.getenv("MIN_SATS", "100"))
    display_duration: int = int(os.getenv("DISPLAY_DURATION", "60"))
    stream_interval: float = float(os.getenv("STREAM_INTERVAL", "0.1"))
    # Generation rate cap passed to the stream container. 0 = uncapped.
    target_fps: float = float(os.getenv("TARGET_FPS", "0"))
    styles: list[str] | None = None

    # Seed image generation
    seed_backend: str = os.getenv("SEED_BACKEND", "none")  # fal | together | codex | scene | none
    fal_api_key: str = os.getenv("FAL_API_KEY", "")
    fal_model: str = os.getenv("FAL_MODEL", "schnell")  # schnell | pro
    together_api_key: str = os.getenv("TOGETHER_API_KEY", "")

    # Codex CLI (subscription-covered local LLM for prompts + scene seeds)
    codex_cmd: str = os.getenv("CODEX_CMD", "codex")
    codex_model: str = os.getenv("CODEX_MODEL", "")  # empty = CLI default

    # Prompt enhancement
    prompt_backend: str = os.getenv("PROMPT_BACKEND", "fal")  # fal | ollama | groq | codex | none
    fal_llm_model: str = os.getenv("FAL_LLM_MODEL", "google/gemini-2.5-flash")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Docker paths (WSL mounts)
    docker_hf_cache: str = os.getenv("DOCKER_HF_CACHE", "/mnt/g/Tools/StreamDiffusion/hf-cache")
    docker_stream_server: str = os.getenv(
        "DOCKER_STREAM_SERVER", "/mnt/g/Github/ZapViz/stream_server.py"
    )
    docker_engines_cache: str = os.getenv(
        "DOCKER_ENGINES_CACHE", "/mnt/g/Tools/StreamDiffusion/engines"
    )

    def __post_init__(self):
        """Parse comma-separated styles from env."""
        styles_env = os.getenv("STYLES", "bitcoin,arc2,neon,brutalist")
        self.styles = [s.strip() for s in styles_env.split(",")]


settings = Settings()
