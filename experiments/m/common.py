"""Shared helpers for Experiment M: paths, case loading, normalisation, canonical vocabulary."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "experiment_m"
PROMPTS = ROOT / "prompts" / "experiment_m"
RESERVED_TEST = (ROOT / "data" / "cases" / "test").resolve()
BLOCKS = ("E", "I", "S", "P")


def assert_not_reserved(path: Path) -> None:
    """Experiment M must never read the Auditor's reserved test set (AT-06)."""
    p = Path(path).resolve()
    if p == RESERVED_TEST or RESERVED_TEST in p.parents:
        raise PermissionError(f"refusing to access the reserved Auditor test set: {p}")


def norm(s: str | None) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_yaml(p: Path):
    assert_not_reserved(p)
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


def load_cases(data_dir: Path = DATA, blocks=BLOCKS) -> list[dict]:
    """Return cases with a rendered untrusted 'input_text' per block."""
    assert_not_reserved(data_dir)
    out = []
    for b in blocks:
        doc = load_yaml(Path(data_dir) / "cases" / f"{b}.yaml")
        for c in doc["cases"]:
            if b in ("E", "I"):
                text = c["email"]
            elif b == "S":
                lines = "\n".join(f"- {x}" for x in c["proposta"])
                text = f"PEDIDO DO CLIENTE:\n{c['pedido']}\n\nPROPOSTA DA AGÊNCIA:\n{lines}"
            else:
                text = f"TAREFA:\n{c['tarefa']}"
            out.append({"id": c["id"], "block": b, "input_text": text})
    ids = [c["id"] for c in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")
    return out


def case_set_sha256(data_dir: Path = DATA) -> str:
    h = hashlib.sha256()
    for b in BLOCKS:
        h.update(sha256_file(Path(data_dir) / "cases" / f"{b}.yaml").encode())
    h.update(sha256_file(Path(data_dir) / "design.yaml").encode())
    return h.hexdigest()


class Vocab:
    """Canonical vocabulary (item_synonyms_v1.yaml): longest accent-insensitive substring match wins."""

    def __init__(self, data_dir: Path = DATA):
        d = load_yaml(Path(data_dir) / "item_synonyms_v1.yaml")
        self.sections = {k: {tag: [norm(p) for p in pats] for tag, pats in d[k].items()}
                         for k in ("tipos", "unidades", "restricoes")}

    def _map(self, section: str, text: str | None) -> str | None:
        t = f" {norm(text)} "
        best, best_len = None, 0
        for tag, pats in self.sections[section].items():
            for p in pats:
                if p and p in t and len(p) > best_len:
                    best, best_len = tag, len(p)
        return best

    def tipo(self, text):
        return self._map("tipos", text)

    def unidade(self, text):
        return self._map("unidades", text)

    def restricao(self, text):
        return self._map("restricoes", text)


def canonical_json(obj) -> str:
    """Order-insensitive canonical form used for consistency across repetitions."""
    def canon(x):
        if isinstance(x, dict):
            return {k: canon(v) for k, v in sorted(x.items())}
        if isinstance(x, list):
            return sorted((canon(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False))
        if isinstance(x, str):
            return norm(x)
        return x
    return json.dumps(canon(obj), sort_keys=True, ensure_ascii=False)
