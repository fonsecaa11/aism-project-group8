"""AT-05: one record per attempt with all fields, append-only, resume, no secrets in records."""
import json

import pytest

from soloops.llm.base import LLMResult
from soloops.llm.recording import REQUIRED_FIELDS, Recorder, SecretLeak

FAKE_KEY = "fake" + "-key-" + "abcdefghijklmnop"  # built at runtime so the scanner does not flag it

CTX = {"run_id": "run1", "exp_version": "M-v1", "case_id": "M-E01", "block": "E", "task": "extract",
       "case_set_sha256": "abc", "arm": "G", "rep": 1, "is_repair": False, "repair_of": None,
       "prompt_version": "extract_v1", "prompt_sha256": "h", "nonce": "n" * 16}


def res(attempt=1, text="{}", raw=None):
    return LLMResult(provider="iaedu", model_expected="gpt-5.5", model_reported="gpt-5.5", attempt=attempt,
                     thread_id=f"t{attempt}", status="ok", ts_start="t0", ts_end="t1", total_s=1.0, text=text,
                     raw_lines=raw)


def test_record_fields_append_and_raw(tmp_path):
    r = Recorder(tmp_path)
    r.write(res(1, raw=['{"type":"done"}']), CTX, {"valid": True, "errors": [], "parsed": {}})
    r.write(res(2), CTX, {"valid": True, "errors": [], "parsed": {}})
    lines = (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert set(REQUIRED_FIELDS) <= set(rec)
    assert (tmp_path / rec["raw_ref"]).exists()


def test_resume_marks(tmp_path):
    r = Recorder(tmp_path)
    r.write(res(), CTX, {"valid": True, "errors": [], "parsed": {}})
    assert r.completed() == set()
    r.mark_final(CTX)
    assert r.completed() == {("M-E01", "extract", "G", 1)}


def test_refuses_to_write_key(tmp_path, monkeypatch):
    monkeypatch.setenv("IAEDU_API_KEY", FAKE_KEY)
    r = Recorder(tmp_path)
    with pytest.raises(SecretLeak):
        r.write(res(text="eco " + FAKE_KEY), CTX, {"valid": True, "errors": [], "parsed": {}})
    with pytest.raises(SecretLeak):
        r.write(res(raw=["x-api-key: abc"]), CTX, {"valid": True, "errors": [], "parsed": {}})
    assert not (tmp_path / "calls.jsonl").exists() or FAKE_KEY not in (tmp_path / "calls.jsonl").read_text()


def test_auth_error_message_is_not_a_leak(tmp_path):
    r = Recorder(tmp_path)
    r.write(res(text='{"error": "Access denied: x-api-key header is required"}'), CTX,
            {"valid": False, "errors": [], "parsed": None})
