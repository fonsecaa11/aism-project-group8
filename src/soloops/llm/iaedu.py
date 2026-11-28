"""IAedu provider (HTTP streaming), implementing docs/IAEDU_PROTOCOL.md.

Security: the API key is read from the IAEDU_API_KEY environment variable only, is sent only in the
`x-api-key` header, and is never logged, recorded or included in exception messages.
"""
from __future__ import annotations

import datetime as dt
import http.client
import json
import os
import random
import re
import socket
import ssl
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlencode, urlsplit

from soloops.llm.base import (RETRYABLE_ERRORS, STOP_ERRORS, LLMRequest, LLMResult, ProviderCaps, StopRun,
                              StreamInfo)

MAX_BAD_LINES = 3
# In-stream rate limit, observed 2026-11-22 with HTTP 200:
#   {"type": "error", "content": "Rate limit reached (429)"}   (docs/EXPERIMENT_M_INCIDENT_01.md)
RATE_LIMIT_RX = re.compile(r"rate[\s_-]*limit|\b429\b", re.IGNORECASE)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# ----------------------------------------------------------------------------------- stream parsing
def parse_stream(lines: list[str]) -> dict:
    """Pure parser for the IAedu event stream (one JSON object per line, optional 'data:' prefix).

    Returns dict(ok, error_type, text, model, run_id, info: StreamInfo, status_field)."""
    info = StreamInfo()
    tokens: list[str] = []
    final_text = model = status_field = None
    run_ids: set[str] = set()
    saw_message = False
    for line in lines:
        payload = line[5:].strip() if line.startswith("data:") else line.strip()
        if not payload:
            continue
        try:
            ev = json.loads(payload)
            if not isinstance(ev, dict):
                raise ValueError
        except ValueError:
            info.bad_lines += 1
            continue
        t = ev.get("type")
        info.events[str(t)] = info.events.get(str(t), 0) + 1
        if ev.get("run_id"):
            run_ids.add(ev["run_id"])
        if t == "token":
            if isinstance(ev.get("content"), str):
                tokens.append(ev["content"])
        elif t == "message":
            c = ev.get("content")
            if isinstance(c, dict):
                saw_message = True
                final_text = c.get("content") if isinstance(c.get("content"), str) else None
                md = c.get("response_metadata") or {}
                model = md.get("model_name") or md.get("model")
                status_field = md.get("status")
        elif t == "done":
            info.done = True
        elif t == "error":
            c = ev.get("content")
            info.error_event = (c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))[:300]
        elif t != "start":
            info.unknown_events += 1
    streamed = "".join(tokens)
    info.mismatch = saw_message and final_text is not None and streamed != final_text
    error = None
    if info.error_event is not None and RATE_LIMIT_RX.search(info.error_event):
        error = "rate_limited"            # takes precedence: HTTP 200 does not mean the request was served
    elif info.error_event is not None:
        error = "protocol_error"          # other in-stream errors: unchanged classification, content kept
    elif info.bad_lines > MAX_BAD_LINES or len(run_ids) > 1:
        error = "protocol_error"
    elif not info.done:
        error = "stream_incomplete"
    elif not saw_message or final_text is None:
        error = "protocol_error"
    elif status_field is not None and status_field != "completed":
        error = "protocol_error"
    return {"ok": error is None, "error_type": error, "text": final_text if final_text is not None else streamed,
            "model": model, "run_id": next(iter(run_ids)) if len(run_ids) == 1 else None, "info": info,
            "status_field": status_field}


def classify_http(status: int) -> str | None:
    if status == 200:
        return None
    if status in (401, 403):
        return "auth_error"
    if status == 404:
        return "config_error"
    if status in (400, 411, 413, 415, 422):
        return "client_error"
    if status == 429:
        return "rate_limited"
    if status >= 500:
        return "server_error"
    return "client_error"


# ----------------------------------------------------------------------------------- budget
class DailyBudget:
    """Hard daily cap on HTTP requests (includes retries and repairs). Persisted across processes."""

    def __init__(self, path: Path, limit: int, today: Callable[[], str] | None = None):
        self.path, self.limit = Path(path), limit
        self.today = today or (lambda: dt.date.today().isoformat())

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def used(self) -> int:
        return int(self._load().get(self.today(), 0))

    def consume(self) -> None:
        data = self._load()
        day = self.today()
        if int(data.get(day, 0)) >= self.limit:
            raise StopRun(f"budget_exceeded: daily limit of {self.limit} requests reached for {day}")
        data[day] = int(data.get(day, 0)) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------------- provider
@dataclass
class IAEduConfig:
    base_url: str = "https://api.iaedu.pt"
    agent_id: str = ""
    channel_id: str = ""
    url_template: str = "{base}/agent-chat//api/v1/agent/{agent}/stream"  # kept as provided ('//' verified)
    expected_model: str = "gpt-5.5"
    connect_timeout_s: float = 10.0
    first_event_timeout_s: float = 30.0
    idle_timeout_s: float = 30.0
    total_timeout_s: float = 180.0
    min_interval_s: float = 3.0
    max_retries: int = 2
    backoff_s: tuple[float, ...] = (5.0, 15.0)
    jitter: float = 0.2
    breaker_failures: int = 5
    breaker_pause_s: float = 600.0
    breaker_max_pauses: int = 3
    daily_limit: int = 250
    max_requests: int | None = None   # hard cap on HTTP requests for this provider instance (controlled tests)
    budget_file: str = "results/experiment_m/iaedu_budget.json"
    user_agent: str = "soloops/0.1 (experiment-m)"

    @classmethod
    def from_env(cls, **overrides) -> "IAEduConfig":
        cfg = cls(base_url=os.environ.get("IAEDU_BASE_URL", cls.base_url),
                  agent_id=os.environ.get("IAEDU_AGENT_ID", ""), channel_id=os.environ.get("IAEDU_CHANNEL_ID", ""))
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class _Clock:
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    rand: Callable[[], float] = random.random


@dataclass
class _HttpResponse:
    status: int
    headers: dict
    lines: list[str]
    first_event_s: float | None
    error_type: str | None = None
    error: str | None = None


def http_stream_post(url: str, body: bytes, headers: dict, cfg: IAEduConfig, monotonic) -> _HttpResponse:
    """POST and read the response line by line with connect / first-event / idle / total timeouts."""
    parts = urlsplit(url)
    path = parts.path + (f"?{parts.query}" if parts.query else "")
    conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    kwargs = {"context": ssl.create_default_context()} if parts.scheme == "https" else {}
    conn = conn_cls(parts.hostname, parts.port, timeout=cfg.connect_timeout_s, **kwargs)
    t0 = monotonic()
    lines: list[str] = []
    try:
        try:
            conn.connect()
        except (OSError, socket.timeout) as e:
            return _HttpResponse(0, {}, [], None, "connect_error", type(e).__name__)
        conn.sock.settimeout(cfg.first_event_timeout_s)
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
        except (socket.timeout, TimeoutError):
            return _HttpResponse(0, {}, [], None, "first_event_timeout", "no response headers")
        except OSError as e:
            return _HttpResponse(0, {}, [], None, "connect_error", type(e).__name__)
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            err_body = resp.read(2000).decode("utf-8", errors="replace")
            return _HttpResponse(resp.status, hdrs, [], None, classify_http(resp.status), err_body)
        first = None
        while True:
            if monotonic() - t0 > cfg.total_timeout_s:
                return _HttpResponse(200, hdrs, lines, first, "total_timeout", "total time exceeded")
            try:
                raw = resp.readline()
            except (socket.timeout, TimeoutError):
                kind = "first_event_timeout" if first is None else "idle_timeout"
                return _HttpResponse(200, hdrs, lines, first, kind, "read timed out")
            except OSError as e:
                return _HttpResponse(200, hdrs, lines, first, "stream_incomplete", type(e).__name__)
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.strip():
                if first is None:
                    first = monotonic() - t0
                    conn.sock.settimeout(cfg.idle_timeout_s)
            lines.append(line)
        return _HttpResponse(200, hdrs, lines, first)
    finally:
        conn.close()


class IAEduProvider:
    name = "iaedu"
    caps = ProviderCaps(grammar_json=False, seed=False, temperature=False, server_state=True, model_select=False)

    def __init__(self, cfg: IAEduConfig, *, clock: _Clock | None = None, transport=http_stream_post,
                 budget: DailyBudget | None = None):
        if not cfg.agent_id or not cfg.channel_id:
            raise ValueError("IAedu agent_id and channel_id are required (IAEDU_AGENT_ID / IAEDU_CHANNEL_ID)")
        self.cfg, self.clock, self.transport = cfg, clock or _Clock(), transport
        self.budget = budget or DailyBudget(Path(cfg.budget_file), cfg.daily_limit)
        self._last_end: float | None = None
        self._consecutive_failures = 0
        self._pauses = 0
        self._requests = 0
        self._halted: str | None = None   # set by any stop error: no further request is ever sent

    # -- helpers
    @staticmethod
    def _key() -> str:
        k = os.environ.get("IAEDU_API_KEY", "")
        if not k:
            raise StopRun("auth_error: IAEDU_API_KEY is not set")
        return k

    def thread_id(self, meta: dict, attempt: int) -> str:
        run8 = str(meta.get("run_id", "norun"))[:8]
        parts = [run8, str(meta.get("case_id", "nocase")), str(meta.get("task", "task"))]
        rep = meta.get("rep", 0)
        tag = "x" if meta.get("is_repair") else "a"
        return f"soloops-m-{'-'.join(parts)}-r{rep}-{tag}{attempt}-{uuid.uuid4().hex[:12]}"

    def _respect_interval(self) -> None:
        if self._last_end is not None:
            wait = self.cfg.min_interval_s - (self.clock.monotonic() - self._last_end)
            if wait > 0:
                self.clock.sleep(wait)

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        base = self.cfg.backoff_s[min(attempt - 1, len(self.cfg.backoff_s) - 1)]
        delay = base * (1 + self.cfg.jitter * (2 * self.clock.rand() - 1))
        try:
            if retry_after is not None:
                delay = max(delay, float(retry_after))
        except ValueError:
            pass
        return delay

    def _register_outcome(self, ok: bool) -> None:
        if ok:
            self._consecutive_failures = 0
            return
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.cfg.breaker_failures:
            self._pauses += 1
            if self._pauses > self.cfg.breaker_max_pauses:
                raise StopRun("circuit breaker: too many pauses")
            self.clock.sleep(self.cfg.breaker_pause_s)
            self._consecutive_failures = 0

    # -- main
    def generate(self, req: LLMRequest) -> list[LLMResult]:
        if self._halted:
            raise StopRun(f"halted: {self._halted}")
        attempts: list[LLMResult] = []
        url = self.cfg.url_template.format(base=self.cfg.base_url.rstrip("/"), agent=self.cfg.agent_id)
        for attempt in range(1, self.cfg.max_retries + 2):
            tid = self.thread_id(req.meta, attempt)
            body = urlencode({"message": req.prompt, "thread_id": tid, "channel_id": self.cfg.channel_id,
                              "user_info": "{}"}).encode("utf-8")
            headers = {"Content-Type": "application/x-www-form-urlencoded", "User-Agent": self.cfg.user_agent,
                       "Content-Length": str(len(body)), "x-api-key": self._key()}
            if self.cfg.max_requests is not None and self._requests >= self.cfg.max_requests:
                raise StopRun(f"request_cap: {self.cfg.max_requests} requests sent in this invocation", attempts)
            self._respect_interval()
            try:
                self.budget.consume()  # counts every HTTP request, including retries and repairs
            except StopRun as e:
                raise StopRun(e.reason, attempts) from None
            ts0, t0 = now_iso(), self.clock.monotonic()
            self._requests += 1
            resp = self.transport(url, body, headers, self.cfg, self.clock.monotonic)
            del headers  # never kept
            total = self.clock.monotonic() - t0
            self._last_end = self.clock.monotonic()
            parsed = parse_stream(resp.lines) if resp.status == 200 else None
            error_type = resp.error_type or (parsed["error_type"] if parsed else None)
            model = parsed["model"] if parsed else None
            if error_type is None and model != self.cfg.expected_model:
                error_type = "model_changed"
            res = LLMResult(
                provider="iaedu", model_expected=self.cfg.expected_model, model_reported=model, attempt=attempt,
                thread_id=tid, status="ok" if error_type is None else
                ("unavailable" if error_type in STOP_ERRORS else "failure"),
                error_type=error_type,
                error=(resp.error or (parsed["info"].error_event if parsed else None) or "")[:500] or None,
                http_status=resp.status or None,
                ts_start=ts0, ts_end=now_iso(), ttft_s=round(resp.first_event_s, 3) if resp.first_event_s else None,
                total_s=round(total, 3), text=parsed["text"] if parsed else None,
                stream=parsed["info"] if parsed else None, correlation_id=resp.headers.get("x-correlation-id"),
                run_id_remote=parsed["run_id"] if parsed else None, raw_lines=resp.lines,
                params={"temperature": None, "seed": None, "max_tokens": None, "grammar": False})
            attempts.append(res)
            if error_type is None:
                self._register_outcome(True)
                return attempts
            if error_type in STOP_ERRORS:
                self._halted = error_type
                raise StopRun(f"{error_type}: {res.error or ''}"[:200], attempts)
            try:
                self._register_outcome(False)
            except StopRun as e:
                raise StopRun(e.reason, attempts) from None
            if error_type not in RETRYABLE_ERRORS or attempt > self.cfg.max_retries:
                return attempts
            self.clock.sleep(self._backoff(attempt, resp.headers.get("retry-after")))
        return attempts
