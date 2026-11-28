"""AT-16 (exec-v2): re-running an execution never reuses a call_id nor overwrites raw events; a reopen
marker after the final marker makes the execution pending again."""
import json

from soloops.llm.base import LLMResult
from soloops.llm.recording import Recorder
from tests.llm.test_recording import CTX


def att(attempt, status="ok", raw=("x",)):
    return LLMResult(provider="iaedu", model_expected="gpt-5.5", model_reported="gpt-5.5", attempt=attempt,
                     status=status, ts_start="t0", ts_end="t1", total_s=1.0, text="{}", raw_lines=list(raw))


def test_rerun_gets_new_call_ids_and_keeps_raw(tmp_path):
    r = Recorder(tmp_path)
    first = r.write(att(1, "failure", raw=["old"]), CTX, {"valid": None, "errors": [], "parsed": None})
    r2 = Recorder(tmp_path)                                   # new process (resume)
    second = r2.write(att(1, raw=["new"]), CTX, {"valid": True, "errors": [], "parsed": {}})
    third = r2.write(att(1, raw=["newer"]), CTX, {"valid": True, "errors": [], "parsed": {}})
    assert first["call_id"] != second["call_id"] and second["call_id"].endswith("-s2")
    assert third["call_id"].endswith("-s3")
    assert (tmp_path / first["raw_ref"]).read_text(encoding="utf-8") == "old\n"
    assert (tmp_path / second["raw_ref"]).read_text(encoding="utf-8") == "new\n"


def test_reopen_marker_makes_execution_pending(tmp_path):
    r = Recorder(tmp_path)
    key = ("M-E01", "extract", "G", 1)
    r.mark_final(CTX)
    assert key in r.completed()
    r.mark_reopen(CTX, reason="rate_limited", decision_ref="test", call_ids=["c1"])
    assert key not in r.completed()
    r.mark_final(CTX)
    assert key in r.completed()
    kinds = [json.loads(l)["schema"] for l in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert kinds == ["m-final/1", "m-reopen/1", "m-final/1"]               # append-only
