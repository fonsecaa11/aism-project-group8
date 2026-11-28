"""Download pinned models from Hugging Face and verify SHA-256.

Reads models.lock.json (repo, revision, file list with expected sha256).
Use --resolve to (re)build the lock from the HF API for the given revisions.
Only the Python standard library is used so it runs on any host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "models.lock.json"
MODELS = ROOT / "models"
API = "https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
URL = "https://huggingface.co/{repo}/resolve/{rev}/{path}"
UA = {"User-Agent": "soloops-m0/0.1"}

# What to fetch per model (everything else in the repo is ignored).
SPEC = {
    "qwen3-1.7b-q4km": {"repo": "ggml-org/Qwen3-1.7B-GGUF",
                        "revision": "daeb8e2d528a760970442092f6bf1e55c3b659eb",
                        "include": ["Qwen3-1.7B-Q4_K_M.gguf", "LICENSE", "README.md"]},
    "qwen3-4b-q4km": {"repo": "ggml-org/Qwen3-4B-GGUF",
                      "revision": "2f3b082b1356a6123f7ed71e65aea340da25d53c",
                      "include": ["Qwen3-4B-Q4_K_M.gguf", "LICENSE", "README.md"]},
    "serafim-100m": {"repo": "PORTULAN/serafim-100m-portuguese-pt-sentence-encoder",
                     "revision": "e7a455266e3436f89d9509364ffb1a01fd9df999", "include": "st"},
    "serafim-100m-ir": {"repo": "PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir",
                        "revision": "f27c45d197ea6541dd071b1d992ec91776ee76bd", "include": "st"},
    "multilingual-e5-small": {"repo": "intfloat/multilingual-e5-small",
                              "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3", "include": "st"},
}
ST_EXCLUDE_PREFIX = ("eval/", ".eval_results/", "onnx/", "openvino/")
ST_EXCLUDE = {"pytorch_model.bin", ".gitattributes", "train-config.yaml"}


def _json(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def resolve() -> None:
    lock = {"schema": 1, "models": {}}
    for name, spec in SPEC.items():
        meta = _json(API.format(repo=spec["repo"], rev=spec["revision"]))
        assert meta["sha"] == spec["revision"], (name, meta["sha"])
        files = []
        for s in meta["siblings"]:
            p = s["rfilename"]
            if spec["include"] == "st":
                if p.startswith(ST_EXCLUDE_PREFIX) or p in ST_EXCLUDE or (p == "README.md" and s.get("size", 0) > 100_000):
                    continue
            elif p not in spec["include"]:
                continue
            files.append({"path": p, "size": s.get("size"),
                          "sha256": (s.get("lfs") or {}).get("sha256")})  # None for small git files: filled on download
        lock["models"][name] = {"repo": spec["repo"], "revision": spec["revision"],
                                "license": (meta.get("cardData") or {}).get("license"),
                                "last_modified": meta.get("lastModified"), "files": files}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {LOCK}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(only: list[str] | None) -> int:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    bad = 0
    for name, m in lock["models"].items():
        if only and name not in only:
            continue
        for f in m["files"]:
            dest = MODELS / name / f["path"]
            if not (dest.exists() and dest.stat().st_size == f["size"]):
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".part")
                url = URL.format(repo=m["repo"], rev=m["revision"], path=f["path"])
                print(f"GET {name}/{f['path']} ({f['size']} B)", flush=True)
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, tmp.open("wb") as out:
                    while chunk := r.read(1 << 20):
                        out.write(chunk)
                tmp.replace(dest)
            digest = sha256(dest)
            if f["sha256"] is None:
                f["sha256"] = digest  # small git-tracked file: pin what we got at this revision
            elif digest != f["sha256"]:
                print(f"SHA-256 MISMATCH {name}/{f['path']}", file=sys.stderr)
                bad += 1
                continue
            print(f"ok  {name}/{f['path']} {digest[:12]}", flush=True)
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolve", action="store_true", help="rebuild models.lock.json from the HF API")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.resolve:
        resolve()
    sys.exit(1 if download(a.only) else 0)
