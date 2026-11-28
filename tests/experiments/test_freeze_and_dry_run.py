"""AT-06 (runner guards) and AT-10 (end-to-end dry run with FakeProvider, no model calls)."""
import json

import pandas as pd
import pytest

from experiments.m import freeze
from experiments.m.analyze import analyze
from experiments.m.common import RESERVED_TEST, assert_not_reserved
from experiments.m.run import build_schedule, run
from experiments.m.score import score_run


def test_runner_refuses_without_manifest(data_copy, tmp_path):
    assert run("x", ["G"], ["E"], dry_run=True, data_dir=data_copy, results_root=tmp_path / "r") == 2
    assert not (tmp_path / "r" / "x").exists()


def test_runner_refuses_on_hash_mismatch(frozen_data, tmp_path):
    p = frozen_data / "ground_truth.yaml"
    p.write_text(p.read_text(encoding="utf-8") + "\n# edited after freeze\n", encoding="utf-8")
    ok, problems = freeze.verify(frozen_data)
    assert not ok and any("ground_truth.yaml" in x for x in problems)
    assert run("x", ["G"], ["E"], dry_run=True, data_dir=frozen_data, results_root=tmp_path / "r") == 2


def test_reserved_test_set_is_refused():
    with pytest.raises(PermissionError):
        assert_not_reserved(RESERVED_TEST / "anything.yaml")


def test_schedule_lp_only_on_E_and_three_reps():
    cases = [{"id": "M-E01", "block": "E"}, {"id": "M-S01", "block": "S"}]
    s = build_schedule(cases, ["G", "Lg", "Lp"])
    assert len(s) == 3 * 3 + 2 * 3
    assert all(x["case"]["block"] == "E" for x in s if x["arm"] == "Lp")


def test_dry_run_end_to_end(frozen_data, tmp_path):
    root = tmp_path / "results"
    assert run("dry", ["G", "Lg", "Lp"], ["E", "I", "S", "P"], dry_run=True, data_dir=frozen_data,
               results_root=root) == 0
    run_dir = root / "dry"
    recs = [json.loads(l) for l in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [r for r in recs if r.get("schema") == "m-call/1"]
    assert len(calls) == 76 * 2 * 3 + 30 * 3          # G+Lg on all cases, Lp on E, 3 reps
    # resume: a second invocation makes no new calls
    assert run("dry", ["G", "Lg", "Lp"], ["E", "I", "S", "P"], dry_run=True, data_dir=frozen_data,
               results_root=root) == 0
    recs2 = (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(recs2) == len(recs)
    scores = score_run(run_dir, frozen_data)
    assert len(scores["exec"]) == 76 * 2 * 3 + 30 * 3
    assert set(scores["case"].groupby(["case_id", "arm"]).size()) == {1}
    out = analyze(run_dir)
    assert set(out["primary"]) == {"P1", "P2", "P3"}
    assert out["unit"] == "case" and "injection_by_category" in out["descriptive"]
    assert (run_dir / "analysis.json").exists() and (run_dir / "latency_boxplot.png").exists()
    assert pd.read_csv(run_dir / "reliability_attempts.csv").shape[0] == len(calls)
