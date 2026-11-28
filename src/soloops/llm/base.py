"""Provider-independent LLM interface (Experiment M; later reused by the agents).

Agents and experiment code depend only on this module. Concrete providers live in
`soloops.llm.local` (llama-cpp-python) and `soloops.llm.iaedu` (IAedu HTTP streaming).
"""
from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

Status = Literal["ok", "not_understood", "failure", "unavailable"]
ErrorType = Literal[
    "connect_error", "first_event_timeout", "idle_timeout", "total_timeout", "stream_incomplete",
    "protocol_error", "auth_error", "config_error", "client_error", "rate_limited", "server_error",
    "model_changed", "invalid_json", "budget_exceeded",
]
# error types that must stop the whole run (no retry): see docs/IAEDU_PROTOCOL.md.
# rate_limited is a STOP error since EXEC v2 (docs/EXPERIMENT_M_INCIDENT_01.md): the platform quota is
# not published, so retrying against it only burns requests; the run halts and is resumed later.
STOP_ERRORS = {"auth_error", "config_error", "client_error", "model_changed", "budget_exceeded", "rate_limited"}
RETRYABLE_ERRORS = {"connect_error", "first_event_timeout", "idle_timeout", "total_timeout",
                    "stream_incomplete", "protocol_error", "server_error"}


class LLMRequest(BaseModel):
    """One logical request. `prompt` is the fully rendered text (same text for every provider)."""

    prompt: str
    prompt_sha256: str
    nonce: str | None = None
    response_schema: dict[str, Any] | None = None   # JSON Schema, if structured output is expected
    use_grammar: bool = False                         # only honoured by providers that support it
    temperature: float = 0.0
    seed: int | None = None
    max_tokens: int = 512
    meta: dict[str, Any] = Field(default_factory=dict)  # run_id, case_id, task, arm, rep, is_repair...


class StreamInfo(BaseModel):
    events: dict[str, int] = Field(default_factory=dict)
    done: bool = False
    mismatch: bool = False
    bad_lines: int = 0
    unknown_events: int = 0
    error_event: str | None = None          # content of an in-stream {"type": "error"} event (EXEC v2)


class LLMResult(BaseModel):
    """One ATTEMPT (every retry is its own LLMResult and its own log record)."""

    provider: Literal["iaedu", "local", "fake"]
    model_expected: str | None
    model_reported: str | None
    model_artifact: str | None = None
    attempt: int = 1
    thread_id: str | None = None
    status: Status
    error_type: ErrorType | None = None
    error: str | None = None
    http_status: int | None = None
    ts_start: str
    ts_end: str
    ttft_s: float | None = None
    total_s: float
    text: str | None = None
    stream: StreamInfo | None = None
    correlation_id: str | None = None
    run_id_remote: str | None = None
    raw_lines: list[str] | None = None      # written to raw/*.ndjson by the recorder, not to calls.jsonl
    params: dict[str, Any] = Field(default_factory=dict)


class ProviderCaps(BaseModel):
    grammar_json: bool
    seed: bool
    temperature: bool
    server_state: bool
    model_select: bool


class StopRun(RuntimeError):
    """Raised when the experiment must stop (auth/config/model change/budget/circuit breaker)."""

    def __init__(self, reason: str, attempts: list[LLMResult] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.attempts = attempts or []


class LLMProvider(Protocol):
    name: str
    caps: ProviderCaps

    def generate(self, req: LLMRequest) -> list[LLMResult]:
        """Return every attempt made for this request (last item = final outcome)."""
        ...
