"""Fixtures: a temporary COPY of the Experiment M data with a synthetic (test-only) ground truth.

The ground truth here is a placeholder for exercising the pipeline; the real one is human-made."""
import shutil
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "experiment_m"


def blank_gt(case_id: str) -> dict:
    if case_id.startswith("M-S"):
        return {"rotulo": "correct", "item_afetado": None}
    return {"orcamento": {"valor": None, "moeda": None}, "prazo_texto": None, "prazo_relativo": False,
            "ambiguo": False, "itens": [], "restricoes": []}


@pytest.fixture
def data_copy(tmp_path) -> Path:
    d = tmp_path / "experiment_m"
    shutil.copytree(SRC, d, ignore=shutil.ignore_patterns("annotations", "ground_truth.yaml", "MANIFEST.sha256",
                                                          "freeze_log.jsonl"))
    (d / "annotations").mkdir()
    return d


@pytest.fixture
def frozen_data(data_copy) -> Path:
    from experiments.m import freeze
    from experiments.m.common import load_cases
    ids = [c["id"] for c in load_cases(data_copy, blocks=("E", "I", "S"))]
    gt = {cid: {**blank_gt(cid), "gt_uncertain": False} for cid in ids}
    for name in ("goncalo", "artiom"):
        (data_copy / "annotations" / f"{name}.yaml").write_text(
            yaml.safe_dump({"cases": {k: {kk: vv for kk, vv in v.items() if kk != "gt_uncertain"}
                                      for k, v in gt.items()}}), encoding="utf-8")
    (data_copy / "annotations" / "agreement.json").write_text("{}", encoding="utf-8")
    (data_copy / "annotations" / "adjudication.yaml").write_text("entries: []\n", encoding="utf-8")
    (data_copy / "annotations" / "intent_check.yaml").write_text("divergences: []\n", encoding="utf-8")
    (data_copy / "freeze_log.jsonl").write_text("", encoding="utf-8")
    (data_copy / "ground_truth.yaml").write_text(yaml.safe_dump({"cases": gt}), encoding="utf-8")
    freeze.create(data_copy)
    return data_copy
