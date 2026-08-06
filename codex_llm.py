"""Codex CLI bridge — use OpenAI Codex CLI as a local LLM (subscription-covered, no API key).

Both prompt enhancement and seed scene generation shell out to `codex exec`.
The prompt goes in via stdin (immune to Windows cmd argv mangling) and the answer
comes back via --output-last-message, so no log-format parsing is needed.
"""

import asyncio
import logging
import shutil
import tempfile
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

_WORKDIR = Path(tempfile.gettempdir()) / "zapviz-codex"


def _codex_argv(codex_cmd: str, out_file: Path, model: str = "") -> list[str] | None:
    """Resolve the codex executable and build the exec argv. None if not installed."""
    exe = shutil.which(codex_cmd)
    if not exe:
        return None
    argv = [
        exe,
        "exec",
        "--skip-git-repo-check",
        "--ephemeral",
        "--color",
        "never",
        "-s",
        "read-only",
        "-o",
        str(out_file),
    ]
    if model:
        argv += ["-m", model]
    argv.append("-")  # read the prompt from stdin
    # npm shims on Windows are .cmd batch files — they need cmd.exe to run
    if exe.lower().endswith((".cmd", ".bat")):
        argv = ["cmd", "/c", *argv]
    return argv


async def run_codex(
    prompt: str, codex_cmd: str = "codex", model: str = "", timeout: float = 90
) -> str | None:
    """Run `codex exec` non-interactively and return the agent's final message, or None."""
    _WORKDIR.mkdir(exist_ok=True)
    out_file = _WORKDIR / f"answer-{uuid.uuid4().hex}.txt"
    argv = _codex_argv(codex_cmd, out_file, model)
    if argv is None:
        logger.warning("Codex CLI '%s' not found on PATH", codex_cmd)
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=_WORKDIR,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(
            proc.communicate(input=prompt.encode("utf-8")), timeout=timeout
        )
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace")[-300:]
            logger.warning("Codex CLI exited %s: %s", proc.returncode, err.strip())
            return None
        answer = out_file.read_text(encoding="utf-8").strip()
        return answer or None
    except TimeoutError:
        proc.kill()
        logger.warning("Codex CLI timed out after %.0fs", timeout)
        return None
    except OSError as e:
        logger.warning("Codex CLI failed to run: %s", e)
        return None
    finally:
        out_file.unlink(missing_ok=True)
