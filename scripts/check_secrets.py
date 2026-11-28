"""Minimal secret scanner (stdlib only). Prints file:line:kind, NEVER the matched value.

Usage:  python scripts/check_secrets.py [paths...]      (default: project root)
Exit 1 if anything is found. Used as a pre-commit hook and in tests (AT-13).
It also flags any file containing the current value of IAEDU_API_KEY, if that variable is set.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "models", "results", "out", "__pycache__", ".pytest_cache", "node_modules"}
SKIP_FILES = {".env"}  # git-ignored on purpose; scanning it would only report the expected secret
MAX_BYTES = 2_000_000
PATTERNS = {
    "sk-style key": re.compile(r"\bsk-[A-Za-z0-9][A-Za-z0-9_-]{19,}"),
    "huggingface token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "aws access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "bearer token": re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}"),
    "assigned secret": re.compile(
        r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*['\"]?(?!\s*$)(?!<)(?!\$\{)[A-Za-z0-9_\-./+=]{16,}"),
}


def iter_files(paths: list[Path]):
    for p in paths:
        if p.is_file():
            yield p
            continue
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for f in filenames:
                if f not in SKIP_FILES:
                    yield Path(dirpath) / f


def scan(paths: list[Path]) -> list[tuple[str, int, str]]:
    live = os.environ.get("IAEDU_API_KEY") or ""
    hits = []
    for f in iter_files(paths):
        try:
            if f.stat().st_size > MAX_BYTES:
                continue
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for kind, rx in PATTERNS.items():
                if rx.search(line):
                    hits.append((str(f), n, kind))
            if live and len(live) >= 8 and live in line:
                hits.append((str(f), n, "current IAEDU_API_KEY value"))
    return hits


def main(argv: list[str]) -> int:
    paths = [Path(a) for a in argv] or [ROOT]
    hits = scan(paths)
    for f, n, kind in hits:
        print(f"{f}:{n}: possible secret ({kind})")
    if not hits:
        print("check_secrets: no secrets found")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
