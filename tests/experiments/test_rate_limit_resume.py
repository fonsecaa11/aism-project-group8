"""AT-17 (exec-v2): a rate-limited execution gets no final marker (it is run again later), exit code 4,
and the reclassification overlay is used by the analysis without touching the original records."""
import json

import pandas as pd

from experiments.m.analyze import apply_operational_overlay
from experiments.m.run import FakeProvider, run
from soloops.llm.base import LLMResult, StopRun
from tests.llm.test_iaedu_rate_limit import RL_LINES


class RateLimitedAfter(FakeProvider):
    def __init__(self, arm, n_ok):
        super().__init__(arm)
        self.n_ok = n_ok

    def generate(self, req):
        if self.n_ok == 0:
            a = LLMResult(provider="fake", model_expected="fake", model_reported=None, attempt=1,
                          status="unavailable", error_type="rate_limited", error="Rate limit reached (429)",
                          http_status=200, ts_start="t", ts_end="t", total_s=2.8, raw_lines=RL_LINES)
            raise StopRun("rate_limited: Rate limit reached (429)", [a])
        self.n_ok -= 1
        return super().generate(req)


def _lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def test_rate_limit_exit_4_and_no_final_marker(frozen_data, tmp_path):
    root = tmp_path / "r"
    code = run("rl", ["G"], ["E"], data_dir=frozen_data, results_root=root,
               providers={"G": RateLimitedAfter("G", 2)}, iaedu_overrides={"max_requests": 5})
    assert code == 4
    recs = _lines(root / "rl" / "calls.jsonl")
    finals = [r for r in recs if r.get("schema") == "m-final/1"]
    calls = [r for r in recs if r.get("schema") == "m-call/1"]
    assert len(finals) == 2 and len(calls) == 3 and calls[-1]["error_type"] == "rate_limited"
    assert (root / "rl" / calls[-1]["raw_ref"]).exists()
    inv = _lines(root / "rl" / "invocations.jsonl")[0]
    assert inv["iaedu_overrides"] == {"max_requests": 5} and inv["exec_version"] == "exec-v2"
    # resume with a working provider: the rate-limited execution is run again; nothing is rewritten
    assert run("rl", ["G"], ["E"], data_dir=frozen_data, results_root=root,
               providers={"G": RateLimitedAfter("G", 10**6)}) == 0
    recs2 = _lines(root / "rl" / "calls.jsonl")
    assert recs2[:len(recs)] == recs
    assert len([r for r in recs2 if r.get("schema") == "m-final/1"]) == 90
    rerun = [r for r in recs2[len(recs):] if r.get("schema") == "m-call/1" and r["call_id"].endswith("-s2")]
    assert len(rerun) == 1 and rerun[0]["status"] == "ok"


def test_overlay_reclassifies_reliability_only(tmp_path):
    att = pd.DataFrame([{"case_id": "M-E01", "arm": "G", "rep": 1, "attempt": a, "is_repair": False,
                         "ts_start": f"t{a}", "status": "failure", "error_type": "protocol_error"} for a in (1, 2, 3)])
    ex = pd.DataFrame([{"case_id": "M-E01", "arm": "G", "rep": 1, "any_ok": False}])
    (tmp_path / "reclassification.jsonl").write_text("".join(json.dumps(
        {"call_id": f"c{a}", "case_id": "M-E01", "arm": "G", "rep": 1, "attempt": a, "is_repair": False,
         "ts_start": f"t{a}", "reclassified_error_type": "rate_limited"}) + "\n" for a in (1, 2, 3)), encoding="utf-8")
    new, info = apply_operational_overlay(tmp_path, att, ex)
    assert list(new.error_type) == ["rate_limited"] * 3 and list(att.error_type) == ["protocol_error"] * 3
    assert info["unresolved_operational_executions"] == ["M-E01 G r1"] and info["quality_metrics_final"] is False
