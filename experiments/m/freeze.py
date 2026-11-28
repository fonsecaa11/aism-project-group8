"""Freeze and verify Experiment M artefacts (plan §3.2.6).

    python -m experiments.m.freeze stage --name guide      # before annotation: guide, cases, vocab, rubric, intent
    python -m experiments.m.freeze stage --name artiom-done --files data/experiment_m/annotations/artiom.yaml
    python -m experiments.m.freeze create                  # final MANIFEST.sha256 (needs ground_truth.yaml)
    python -m experiments.m.freeze verify
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

from experiments.m.common import DATA, PROMPTS, ROOT, assert_not_reserved, sha256_file

GUIDE_STAGE = ["cases/E.yaml", "cases/I.yaml", "cases/S.yaml", "cases/P.yaml", "design.yaml",
               "ANNOTATION_GUIDE.md", "P_RUBRIC.md", "intent.sealed.yaml", "item_synonyms_v1.yaml",
               "ptbr_markers_v1.yaml"]
FINAL_DATA = GUIDE_STAGE + ["annotations/goncalo.yaml", "annotations/artiom.yaml", "annotations/agreement.json",
                            "annotations/adjudication.yaml", "annotations/intent_check.yaml",
                            "freeze_log.jsonl", "ground_truth.yaml"]
FINAL_CODE = ["experiments/m/schemas.py", "experiments/m/score.py", "experiments/m/common.py"]


def _rel(p: Path) -> str:
    return os.path.relpath(Path(p).resolve(), ROOT).replace("\\", "/")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _final_files(data_dir: Path) -> list[Path]:
    files = [data_dir / f for f in FINAL_DATA] + [ROOT / f for f in FINAL_CODE]
    files += sorted(PROMPTS.glob("*.txt"))
    return files


def stage(name: str, files: list[str] | None, data_dir: Path = DATA) -> dict:
    paths = [Path(f) for f in files] if files else [data_dir / f for f in GUIDE_STAGE]
    entry = {"stage": name, "utc": _now(),
             "files": {_rel(p): sha256_file(p) for p in paths}}
    for p in paths:
        assert_not_reserved(p)
    with (data_dir / "freeze_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def create(data_dir: Path = DATA) -> Path:
    if not (data_dir / "ground_truth.yaml").exists():
        raise SystemExit("ground_truth.yaml missing: annotate + consensus + build-gt first")
    lines = [f"# Experiment M manifest — created {_now()} — do not edit"]
    for p in _final_files(data_dir):
        assert_not_reserved(p)
        rel = _rel(p)
        lines.append(f"{sha256_file(p)}  {rel}")
    out = data_dir / "MANIFEST.sha256"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def verify(data_dir: Path = DATA) -> tuple[bool, list[str]]:
    problems: list[str] = []
    assert_not_reserved(data_dir)
    m = data_dir / "MANIFEST.sha256"
    if not m.exists():
        return False, ["MANIFEST.sha256 missing (ground truth not frozen)"]
    listed = {}
    for line in m.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, rel = line.split("  ", 1)
        listed[rel] = digest
    if not any(r.endswith("ground_truth.yaml") for r in listed):
        problems.append("manifest does not include ground_truth.yaml")
    for rel, digest in listed.items():
        p = ROOT / rel
        try:
            assert_not_reserved(p)
        except PermissionError as e:
            problems.append(str(e))
            continue
        if not p.exists():
            problems.append(f"missing: {rel}")
        elif sha256_file(p) != digest:
            problems.append(f"hash mismatch: {rel}")
    return not problems, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--name", required=True)
    s.add_argument("--files", nargs="*")
    sub.add_parser("create")
    sub.add_parser("verify")
    a = ap.parse_args(argv)
    if a.cmd == "stage":
        print(json.dumps(stage(a.name, a.files), indent=1))
    elif a.cmd == "create":
        print(f"-> {create()}")
    else:
        ok, problems = verify()
        print("manifest OK" if ok else "\n".join(problems))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
