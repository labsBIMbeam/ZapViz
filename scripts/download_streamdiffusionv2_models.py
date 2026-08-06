"""Download StreamDiffusionV2 model files into a portable /models layout."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from urllib.request import urlretrieve

from huggingface_hub import snapshot_download


LOGGER = logging.getLogger(__name__)
TAEHV_URL = "https://github.com/madebyollin/taehv/raw/main/taew2_1.pth"


def download_snapshot(repo_id: str, local_dir: Path, include: list[str] | None = None) -> None:
    """Download a Hugging Face snapshot into local_dir."""
    LOGGER.info("Downloading %s -> %s", repo_id, local_dir)
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        allow_patterns=include,
        resume_download=True,
    )


def download_taehv(ckpt_dir: Path) -> None:
    """Download the optional TAEHV decoder checkpoint."""
    target = ckpt_dir / "taew2_1.pth"
    if target.exists():
        LOGGER.info("TAEHV already exists: %s", target)
        return
    LOGGER.info("Downloading TAEHV -> %s", target)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    urlretrieve(TAEHV_URL, target)


def download_core(models_root: Path) -> None:
    """Download the local/default 1.3B StreamDiffusionV2 model set."""
    wan_models = models_root / "wan_models"
    ckpts = models_root / "ckpts"
    download_snapshot(
        "Wan-AI/Wan2.1-T2V-1.3B",
        wan_models / "Wan2.1-T2V-1.3B",
    )
    download_snapshot(
        "jerryfeng/StreamDiffusionV2",
        ckpts,
        include=["wan_causal_dmd_v2v/*"],
    )
    download_taehv(ckpts)


def download_quality14b(models_root: Path) -> None:
    """Download the large 14B model set for remote GPUs."""
    wan_models = models_root / "wan_models"
    ckpts = models_root / "ckpts"
    download_snapshot(
        "Wan-AI/Wan2.1-T2V-14B",
        wan_models / "Wan2.1-T2V-14B",
    )
    download_snapshot(
        "jerryfeng/StreamDiffusionV2",
        ckpts,
        include=["wan_causal_dmd_v2v_14b/*"],
    )
    download_taehv(ckpts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path("/models"),
        help="Root with wan_models/ and ckpts/ subdirectories.",
    )
    parser.add_argument(
        "--profile",
        choices=["core", "quality14b", "all"],
        default="core",
        help="core is the local 1.3B set; quality14b adds the remote 14B set.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    args.models_root.mkdir(parents=True, exist_ok=True)

    if args.profile in {"core", "all"}:
        download_core(args.models_root)
    if args.profile in {"quality14b", "all"}:
        download_quality14b(args.models_root)


if __name__ == "__main__":
    main()
