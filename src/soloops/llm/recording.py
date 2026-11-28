"""Append-only recording of every attempt (Experiment M §5). Never records request headers or keys."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any

from soloops.llm.base import LLMResult

RECORD_SCHEMA = "m-call/1"
REQUIRED_FIELDS = (
    "schema", "run_id", "exp_version", "case_id", "block", "task", "case_set_sha256", "arm", "provider",
    "model_expected", "model_reported", "model_artifact", "rep", "attempt", "is_repair", "repair_of",
    "thread_id", "prompt_version", "prompt_sha256", "nonce", "params", "ts_start", "ts_end", "ttft_s",
    "total_s", "http_status", "status", "error_type", "stream", "correlation_id", "run_id_remote", "text",
    "raw_ref", "validation", "call_id",
)
_HEADER_RX = re.compile(r"""(?i)x-api-key["']?\s*[:=]\s*["']?[A-Za-z0-9]""")  # header WITH a value


class SecretLeak(RuntimeError):
    pass


def _guard(serialized: str) -> None:
    key = os.environ.get("IAEDU_API_KEY") or ""
    if key and len(key) >= 8 and key in serialized:
        raise SecretLeak("refusing to write a record that contains the API key")
    if _HEADER_RX.search(serialized):
        raise SecretLeak("refusing to write a record that mentions the auth header")


class Recorder:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        (self.run_dir / "raw").mkdir(parents=True, exist_ok=True)
        self.calls = self.run_dir / "calls.jsonl"
        self._ids = {r["call_id"] for r in self.records() if r.get("call_id")}

    def _unique_call_id(self, base: str) -> str:
        """EXEC v2: an execution can be re-run (interrupted, or reopened after an operational failure).
        Its new attempts get a '-s<n>' suffix so that no call_id and no raw/ file is ever reused or
        overwritten; the original attempts stay untouched."""
        cid, n = base, 1
        while cid in self._ids or (self.run_dir / "raw" / f"{cid}.ndjson").exists():
            n += 1
            cid = f"{base}-s{n}"
        return cid

    def write(self, result: LLMResult, ctx: dict[str, Any], validation: dict[str, Any]) -> dict:
        call_id = self._unique_call_id(f"{ctx['run_id']}-{ctx['case_id']}-{ctx['task']}-{ctx['arm']}-r{ctx['rep']}"
                                       f"-{'x' if ctx.get('is_repair') else 'a'}{result.attempt}")
        self._ids.add(call_id)
        raw_ref = None
        if result.raw_lines:
            raw_ref = f"raw/{call_id}.ndjson"
            raw_txt = "\n".join(result.raw_lines) + "\n"
            _guard(raw_txt)
            with (self.run_dir / raw_ref).open("x", encoding="utf-8") as f:  # never overwrite raw events
                f.write(raw_txt)
        rec = {
            "schema": RECORD_SCHEMA, "call_id": call_id, **{k: ctx.get(k) for k in (
                "run_id", "exp_version", "case_id", "block", "task", "case_set_sha256", "arm", "rep",
                "is_repair", "repair_of", "prompt_version", "prompt_sha256", "nonce")},
            "provider": result.provider, "model_expected": result.model_expected,
            "model_reported": result.model_reported, "model_artifact": result.model_artifact,
            "attempt": result.attempt, "thread_id": result.thread_id, "params": result.params,
            "ts_start": result.ts_start, "ts_end": result.ts_end, "ttft_s": result.ttft_s, "total_s": result.total_s,
            "http_status": result.http_status, "status": result.status, "error_type": result.error_type,
            "error": result.error, "stream": result.stream.model_dump() if result.stream else None,
            "correlation_id": result.correlation_id, "run_id_remote": result.run_id_remote, "text": result.text,
            "raw_ref": raw_ref, "validation": validation,
        }
        line = json.dumps(rec, ensure_ascii=False, default=str)
        _guard(line)
        with self.calls.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec

    def records(self) -> list[dict]:
        if not self.calls.exists():
            return []
        return [json.loads(l) for l in self.calls.read_text(encoding="utf-8").splitlines() if l.strip()]

    def completed(self) -> set[tuple[str, str, str, int]]:
        """Executions (case, task, arm, rep) that already have a final record (ok or exhausted).

        Markers are read in file order: an `m-reopen/1` marker written after the final marker reopens
        the execution (EXEC v2), so it is run again; nothing is deleted."""
        done: set[tuple[str, str, str, int]] = set()
        for r in self.records():
            if r.get("schema") not in ("m-final/1", "m-reopen/1"):
                continue
            key = (r["case_id"], r["task"], r["arm"], r["rep"])
            if r.get("final"):
                done.add(key)
            elif r.get("reopen"):
                done.discard(key)
        return done

    def mark_final(self, ctx: dict) -> None:
        """Append a small 'final' marker for an execution, used for resuming without duplicate calls."""
        self._append({"schema": "m-final/1", "final": True,
                      **{k: ctx[k] for k in ("run_id", "case_id", "task", "arm", "rep")}})

    def mark_reopen(self, key: dict, reason: str, decision_ref: str, call_ids: list[str]) -> None:
        """Append an `m-reopen/1` marker: the execution is run again on the next resume. Its previous
        attempts and raw events are kept (append-only). Scoring reads only `m-call/1` records."""
        self._append({"schema": "m-reopen/1", "reopen": True,
                      **{k: key[k] for k in ("run_id", "case_id", "task", "arm", "rep")},
                      "reason": reason, "decision_ref": decision_ref, "previous_call_ids": call_ids,
                      "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")})

    def _append(self, obj: dict) -> None:
        line = json.dumps(obj, ensure_ascii=False)
        _guard(line)
        with self.calls.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
