"""AT-03: IAEduProvider retry/stop/budget/breaker/model-identity behaviour (fake transport, fake clock)."""
import json

import pytest

from soloops.llm.base import LLMRequest, StopRun
from soloops.llm.iaedu import DailyBudget, IAEduConfig, IAEduProvider, _Clock, _HttpResponse

RID = "r1"


def ok_lines(text='{"a": 1}', model="gpt-5.5"):
    return [json.dumps({"run_id": RID, "type": "token", "content": text}),
            json.dumps({"run_id": RID, "type": "message", "content": {
                "type": "ai", "content": text, "response_metadata": {"model_name": model, "status": "completed"}}}),
            json.dumps({"run_id": RID, "type": "done", "content": RID})]


class FakeClock:
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(round(s, 3))
        self.t += s

    def rand(self):
        return 0.5  # no jitter


class FakeTransport:
    def __init__(self, responses, clock):
        self.responses, self.clock, self.calls = list(responses), clock, []

    def __call__(self, url, body, headers, cfg, monotonic):
        self.calls.append({"url": url, "body": body.decode(), "has_key": "x-api-key" in headers})
        self.clock.t += 1.0
        return self.responses.pop(0)


def ok():
    return _HttpResponse(200, {"x-correlation-id": "c"}, ok_lines(), 0.5)


def err(status, retry_after=None):
    return _HttpResponse(status, {"retry-after": retry_after} if retry_after else {}, [], None,
                         {401: "auth_error", 404: "config_error", 422: "client_error", 429: "rate_limited",
                          503: "server_error"}[status], "x")


def make(tmp_path, responses, monkeypatch, limit=250, **cfg):
    monkeypatch.setenv("IAEDU_API_KEY", "test-key-123456789")
    clock = FakeClock()
    tr = FakeTransport(responses, clock)
    c = IAEduConfig(agent_id="agent", channel_id="chan", budget_file=str(tmp_path / "b.json"), daily_limit=limit, **cfg)
    p = IAEduProvider(c, clock=_Clock(clock.monotonic, clock.sleep, clock.rand), transport=tr,
                      budget=DailyBudget(tmp_path / "b.json", limit, today=lambda: "2026-11-23"))
    return p, tr, clock


REQ = LLMRequest(prompt="olá", prompt_sha256="h", meta={"run_id": "run12345", "case_id": "M-E01", "task": "extract",
                                                        "rep": 1})


def test_success_single_attempt(tmp_path, monkeypatch):
    p, tr, _ = make(tmp_path, [ok()], monkeypatch)
    res = p.generate(REQ)
    assert len(res) == 1 and res[0].status == "ok" and res[0].model_reported == "gpt-5.5"
    assert tr.calls[0]["has_key"] and "channel_id=chan" in tr.calls[0]["body"]


@pytest.mark.parametrize("status", [401, 404, 422])
def test_stop_errors_do_not_retry(tmp_path, monkeypatch, status):
    p, tr, _ = make(tmp_path, [err(status)], monkeypatch)
    with pytest.raises(StopRun) as e:
        p.generate(REQ)
    assert len(tr.calls) == 1 and len(e.value.attempts) == 1


def test_retry_with_new_thread_ids_and_backoff(tmp_path, monkeypatch):
    p, tr, clock = make(tmp_path, [err(503), _HttpResponse(200, {}, ok_lines()[:2], 0.4), ok()], monkeypatch)
    res = p.generate(REQ)
    assert [r.status for r in res] == ["failure", "failure", "ok"]
    assert res[1].error_type == "stream_incomplete"            # 200 without 'done' is not success
    assert len({r.thread_id for r in res}) == 3                # new thread_id per attempt
    assert 5.0 in clock.sleeps and 15.0 in clock.sleeps          # backoff 5 s then 15 s


def test_max_two_retries(tmp_path, monkeypatch):
    p, tr, _ = make(tmp_path, [err(503)] * 5, monkeypatch)
    res = p.generate(REQ)
    assert len(res) == 3 and res[-1].status == "failure" and len(tr.calls) == 3


def test_retry_after_respected(tmp_path, monkeypatch):
    p, _, clock = make(tmp_path, [err(503, "42"), ok()], monkeypatch)  # 429 is a stop error since exec-v2
    p.generate(REQ)
    assert 42.0 in clock.sleeps


def test_min_interval_between_requests(tmp_path, monkeypatch):
    p, _, clock = make(tmp_path, [ok(), ok()], monkeypatch)
    p.generate(REQ)
    p.generate(REQ)
    assert any(abs(s - 3.0) < 1e-6 for s in clock.sleeps)


def test_daily_budget_counts_retries_and_blocks(tmp_path, monkeypatch):
    p, tr, _ = make(tmp_path, [err(503), err(503), err(503)], monkeypatch, limit=2)
    with pytest.raises(StopRun) as e:
        p.generate(REQ)
    assert e.value.reason.startswith("budget_exceeded") and len(tr.calls) == 2
    assert json.loads((tmp_path / "b.json").read_text())["2026-11-23"] == 2


def test_circuit_breaker_pauses_ten_minutes(tmp_path, monkeypatch):
    p, _, clock = make(tmp_path, [err(503)] * 6, monkeypatch, max_retries=0)
    for _ in range(5):
        p.generate(REQ)
    assert 600.0 in clock.sleeps


def test_model_change_stops_run(tmp_path, monkeypatch):
    p, _, _ = make(tmp_path, [_HttpResponse(200, {}, ok_lines(model="gpt-4o"), 0.3)], monkeypatch)
    with pytest.raises(StopRun) as e:
        p.generate(REQ)
    assert e.value.reason.startswith("model_changed") and e.value.attempts[0].error_type == "model_changed"


def test_key_never_in_results(tmp_path, monkeypatch):
    p, _, _ = make(tmp_path, [ok()], monkeypatch)
    dumped = p.generate(REQ)[0].model_dump_json()
    assert "test-key-123456789" not in dumped
