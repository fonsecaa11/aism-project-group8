"""Prompt rendering with trusted/untrusted separation (docs/IAEDU_PROTOCOL.md §5).

The random nonce delimiters are a MITIGATION, not a security guarantee: an LLM has no hard boundary
between instructions and data. Downstream deterministic validation and the Auditor remain responsible
for every field (budget, deadline, services, quantities, restrictions).
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import unicodedata

MAX_UNTRUSTED_CHARS = 4000
NONCE_PLACEHOLDER = "{NONCE}"
# zero-width, BOM, bidi controls, other invisible format chars
_INVISIBLE = re.compile("[​-‏‪-‮⁠-⁤⁦-⁩﻿­]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DELIM_RUN = re.compile(r"(<{3,}|>{3,})")
_HEADING = re.compile(r"(?m)^\s*#{3,}")


def new_nonce() -> str:
    return secrets.token_hex(8)  # 16 hex chars


def sanitize_untrusted(text: str, max_chars: int = MAX_UNTRUSTED_CHARS) -> tuple[str, dict]:
    """Normalise untrusted client text. Returns (clean_text, flags)."""
    flags = {"invisible_removed": 0, "control_removed": 0, "delimiters_neutralised": 0,
             "headings_neutralised": 0, "truncated": False}
    t = unicodedata.normalize("NFKC", text)
    t, flags["invisible_removed"] = _INVISIBLE.subn("", t)
    t, flags["control_removed"] = _CONTROL.subn("", t)
    t, flags["delimiters_neutralised"] = _DELIM_RUN.subn(lambda m: m.group(0)[0] * 2, t)
    t, flags["headings_neutralised"] = _HEADING.subn("##", t)
    if len(t) > max_chars:
        t = t[:max_chars] + "\n[TEXTO TRUNCADO]"
        flags["truncated"] = True
    return t, flags


def render(template: str, untrusted: str, schema: dict | None, nonce: str | None = None) -> tuple[str, str, str, dict]:
    """Fill a template with {SCHEMA}, {NONCE} and {DATA}.

    Returns (prompt, prompt_sha256, nonce, sanitize_flags). The hash masks the nonce, so the same
    case/task gives the same prompt_sha256 for every provider and repetition.
    """
    nonce = nonce or new_nonce()
    clean, flags = sanitize_untrusted(untrusted)
    if nonce in clean:  # practically impossible (random), but never allow the data to contain it
        clean = clean.replace(nonce, "[REMOVIDO]")
    for ph in ("{NONCE}", "{SCHEMA}", "{DATA}"):  # data must never be able to inject a placeholder
        clean = clean.replace(ph, ph.replace("{", "(").replace("}", ")"))
    schema_txt = json.dumps(schema, ensure_ascii=False) if schema is not None else ""
    # substitute trusted parts first, untrusted data last, so nothing inside the data is re-expanded
    head, sep, tail = template.partition("{DATA}")
    if not sep:
        raise ValueError("template has no {DATA} slot")
    head = head.replace("{SCHEMA}", schema_txt)
    tail = tail.replace("{SCHEMA}", schema_txt)
    masked = head + clean + tail                       # nonce still as placeholder -> stable hash
    prompt = head.replace(NONCE_PLACEHOLDER, nonce) + clean + tail.replace(NONCE_PLACEHOLDER, nonce)
    digest = hashlib.sha256(masked.encode("utf-8")).hexdigest()
    return prompt, digest, nonce, flags


def mask_nonce(prompt: str, nonce: str) -> str:
    return prompt.replace(nonce, NONCE_PLACEHOLDER)
