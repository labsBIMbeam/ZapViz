#!/usr/bin/env python3
"""zapviz-gpt-builder — Assemble codebase into a ChatGPT prompt, parse response into files."""

import argparse
import difflib
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent

# Files to include in the prompt
INCLUDE = [
    "main.py",
    "config.py",
    "state.py",
    "static/index.html",
    "pyproject.toml",
    ".env.example",
]

# Always skip these
EXCLUDE = {".venv", "__pycache__", ".git", "node_modules", ".ruff_cache", "models", "hf-cache"}

MAX_CHARS = 80_000


def collect_files() -> dict[str, str]:
    """Collect relevant project files for the prompt."""
    files: dict[str, str] = {}

    for pattern in INCLUDE:
        path = PROJECT_ROOT / pattern
        if path.is_file():
            try:
                files[pattern] = path.read_text(encoding="utf-8")
            except Exception as e:
                print(f"  skip {pattern}: {e}")
        elif path.is_dir():
            for f in sorted(path.rglob("*")):
                if f.is_file() and not any(ex in f.parts for ex in EXCLUDE):
                    rel = str(f.relative_to(PROJECT_ROOT))
                    try:
                        files[rel] = f.read_text(encoding="utf-8")
                    except Exception:
                        pass

    return files


def build_prompt(task: str, files: dict[str, str]) -> str:
    """Build structured prompt for ChatGPT."""
    parts = [
        "=== ZAPVIZ BUILD REQUEST ===",
        f"Task: {task}",
        "Constraints: Python 3.12, uv, FastAPI, vanilla HTML/JS. Keep it minimal.",
        "",
        "=== CURRENT CODEBASE ===",
    ]

    for path, content in files.items():
        parts.append(f"\n[FILE: {path}]")
        parts.append(content)

    parts.append("\n=== OUTPUT FORMAT ===")
    parts.append("Return ONLY changed/new files in this exact format:")
    parts.append("[FILE: path/to/file.py]")
    parts.append("...complete file content...")
    parts.append("")
    parts.append("Include the COMPLETE file content for each changed file, not just diffs.")
    parts.append("Only include files that actually changed.")

    prompt = "\n".join(parts)

    if len(prompt) > MAX_CHARS:
        print(f"  Warning: {len(prompt):,} chars (limit: {MAX_CHARS:,})")

    return prompt


def parse_response(response: str) -> dict[str, str]:
    """Parse [FILE: path] blocks from ChatGPT response."""
    # Strip markdown code fences
    cleaned = re.sub(r"```\w*\n", "", response)
    cleaned = cleaned.replace("```", "")

    pattern = r"\[FILE:\s*(.+?)\]\s*\n(.*?)(?=\[FILE:|$)"
    matches = re.findall(pattern, cleaned, re.DOTALL)

    files: dict[str, str] = {}
    for path, content in matches:
        files[path.strip()] = content.strip() + "\n"

    return files


def show_diff(path: str, old: str | None, new: str) -> str:
    """Generate unified diff between old and new content."""
    old_lines = (old or "").splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    return "".join(difflib.unified_diff(old_lines, new_lines, f"a/{path}", f"b/{path}"))


def main():
    """Run the builder: collect → prompt → clipboard → parse → apply."""
    parser = argparse.ArgumentParser(description="ZapViz GPT Builder")
    parser.add_argument("task", help="Task description for ChatGPT")
    parser.add_argument("--no-clipboard", action="store_true", help="Print prompt to stdout")
    args = parser.parse_args()

    print(f"\n⚡ zapviz-gpt-builder")
    print(f"  Task: {args.task}\n")

    # 1. Collect
    print("  Collecting files...")
    files = collect_files()
    print(f"  {len(files)} files:")
    for path in files:
        print(f"    {path} ({len(files[path]):,} chars)")

    # 2. Build prompt
    prompt = build_prompt(args.task, files)
    print(f"\n  Prompt: {len(prompt):,} chars")

    # 3. Copy to clipboard
    if args.no_clipboard:
        print("\n" + prompt)
        return

    try:
        import pyperclip

        pyperclip.copy(prompt)
        print("  Copied to clipboard.")
    except ImportError:
        print("  pyperclip not installed — run: uv add pyperclip")
        print("  Use --no-clipboard to print instead.")
        return

    # 4. Wait for response
    print("\n  Paste into ChatGPT, copy the response, then press Enter.")
    input("  Press Enter when response is in clipboard... ")

    try:
        import pyperclip

        response = pyperclip.paste()
    except ImportError:
        print("  pyperclip required")
        return

    # 5. Parse
    parsed = parse_response(response)

    if not parsed:
        print("  No [FILE: ...] blocks found in response.")
        return

    # 6. Show changes
    print(f"\n  {len(parsed)} changed files:")
    diffs: dict[str, str] = {}
    for path, new_content in parsed.items():
        full_path = PROJECT_ROOT / path
        old_content = full_path.read_text(encoding="utf-8") if full_path.exists() else None

        added = len(new_content.splitlines())
        removed = len(old_content.splitlines()) if old_content else 0
        status = "M" if old_content else "A"

        print(f"    {status} {path}  (+{added} / -{removed})")
        diffs[path] = show_diff(path, old_content, new_content)

    # 7. Confirm
    while True:
        choice = input("\n  Apply? [y/N/diff] ").strip().lower()

        if choice == "diff":
            for path, diff in diffs.items():
                if diff:
                    print(f"\n--- {path} ---")
                    print(diff)
                else:
                    print(f"\n--- {path} (new file) ---")
            continue

        if choice == "y":
            for path, content in parsed.items():
                full_path = PROJECT_ROOT / path
                full_path.parent.mkdir(parents=True, exist_ok=True)
                full_path.write_text(content, encoding="utf-8")
                print(f"  wrote {path}")
            print(f"\n  Done — {len(parsed)} files written.")
            break

        print("  Aborted.")
        break


if __name__ == "__main__":
    main()
