"""AT-15 (exec-v2): IAedu rate limit, in-stream (HTTP 200) or HTTP 429, stops the run immediately.

Format observed in run m1 on 2026-11-22 (docs/EXPERIMENT_M_INCIDENT_01.md), anonymised."""
import json

import pytest

from soloops.llm.base import StopRun
from soloops.llm.iaedu import _HttpResponse, parse_stream
from tests.llm.test_iaedu_provider import REQ, err, make, ok

RID = "00000000-0000-0000-0000-000000000002"
RL_LINES = [json.dumps({"run_id": RID, "type": "start", "content": "Processing"}),
            json.dumps({"run_id": RID, "type": "error", "content": "Rate limit reached (429)", "messageId": "None"}),
            json.dumps({"run_id": RID, "type": "done", "content": RID, "messageId": "None"})]


def rl():
    return _HttpResponse(200, {}, RL_LINES, 0.4)


def test_parser_in_stream_rate_limit_is_rate_limited():
    r = parse_stream(RL_LINES)
    assert not r["ok"] and r["error_type"] == "rate_limited"
    assert r["info"].error_event == "Rate limit reached (429)" and r["info"].unknown_events == 0


def test_parser_other_error_event_keeps_protocol_error_and_content():
    lines = [RL_LINES[0], json.dumps({"run_id": RID, "type": "error", "content": "Internal failure"}), RL_LINES[2]]
    r = parse_stream(lines)
    assert r["error_type"] == "protocol_error" and r["info"].error_event == "Internal failure"


def test_number_429_inside_other_text_is_not_a_rate_limit():
    lines = [RL_LINES[0], json.dumps({"run_id": RID, "type": "error", "content": "code A4290"}), RL_LINES[2]]
    assert parse_stream(lines)["error_type"] == "protocol_error"


def test_in_stream_rate_limit_stops_without_retry(tmp_path, monkeypatch):
    p, tr, clock = make(tmp_path, [rl(), ok(), ok()], monkeypatch)
    with pytest.raises(StopRun) as e:
        p.generate(REQ)
    assert e.value.reason.startswith("rate_limited") and len(tr.calls) == 1       # no retry
    a = e.value.attempts
    assert len(a) == 1 and a[0].error_type == "rate_limited" and a[0].http_status == 200
    assert a[0].status == "unavailable" and a[0].error == "Rate limit reached (429)"
    assert a[0].raw_lines == RL_LINES                                              # raw events kept
    assert 600.0 not in clock.sleeps                                               # no breaker pause
    with pytest.raises(StopRun) as e2:                                             # halted: no new request
        p.generate(REQ)
    assert e2.value.reason.startswith("halted: rate_limited") and len(tr.calls) == 1


def test_http_429_also_stops(tmp_path, monkeypatch):
    p, tr, _ = make(tmp_path, [err(429, "42"), ok()], monkeypatch)
    with pytest.raises(StopRun) as e:
        p.generate(REQ)
    assert e.value.reason.startswith("rate_limited") and len(tr.calls) == 1


def test_request_cap(tmp_path, monkeypatch):
    p, tr, _ = make(tmp_path, [ok()] * 5, monkeypatch, max_requests=2)
    p.generate(REQ)
    p.generate(REQ)
    with pytest.raises(StopRun) as e:
        p.generate(REQ)
    assert e.value.reason.startswith("request_cap") and len(tr.calls) == 2
    assert json.loads((tmp_path / "b.json").read_text())["2026-11-23"] == 2          # cap checked before budget
