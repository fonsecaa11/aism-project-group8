"""Operational reclassification of IAedu attempts and reopening of affected executions (EXEC v2).

Context: docs/EXPERIMENT_M_INCIDENT_01.md. In run m1 the IAedu platform returned
`{"type": "error", "content": "Rate limit reached (429)"}` inside an HTTP 200 stream; the exec-v1 provider
recorded these attempts as `protocol_error`. This tool never calls a model and never edits or deletes
existing records:

    python -m experiments.m.reclassify status --run-id m1      # read-only: state of the G executions
    python -m experiments.m.reclassify apply  --run-id m1 --decision-ref "<who/when>"

`apply` appends:
  * one `m-reclass/1` entry per attempt to <run_dir>/reclassification.jsonl (operational overlay: the
    original record keeps its original `error_type`; the evidence is the raw event file and its SHA-256);
  * one `m-reopen/1` marker to calls.jsonl for each FINAL execution whose attempts were all rate limited,
    so the runner runs it again on the next resume (the old attempts stay; new ones get new call_ids).
Scoring (frozen) reads only `m-call/1` records; analysis applies the overlay to the reliability report.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from experiments.m.common import DATA, ROOT, load_cases
from experiments.m.run import build_schedule
from experiments.m.schemas import TASKS
from soloops.llm.iaedu import parse_stream
from soloops.llm.recording import Recorder

OVERLAY = "reclassification.jsonl"
RULE = "in-stream {'type': 'error'} event matching RATE_LIMIT_RX (exec-v2 parser) -> rate_limited (operational)"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_overlay(run_dir: Path) -> dict[str, dict]:
    p = Path(run_dir) / OVERLAY
    if not p.exists():
        return {}
    return {d["call_id"]: d for d in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}


def effective_error_type(rec: dict, overlay: dict[str, dict]) -> str | None:
    o = overlay.get(rec.get("call_id"))
    return o["reclassified_error_type"] if o else rec.get("error_type")


def scan(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    rec = Recorder(run_dir)
    records = rec.records()
    overlay = load_overlay(run_dir)
    calls = [r for r in records if r.get("schema") == "m-call/1" and r["arm"] == "G"]
    candidates = []
    for r in calls:
        if r["status"] == "ok" or not r.get("raw_ref") or r["call_id"] in overlay:
            continue
        if r.get("error_type") == "rate_limited":
            continue
        raw_path = run_dir / r["raw_ref"]
        raw = raw_path.read_bytes()
        parsed = parse_stream(raw.decode("utf-8").splitlines())
        if parsed["error_type"] == "rate_limited":
            candidates.append({"record": r, "raw_sha256": hashlib.sha256(raw).hexdigest(),
                               "error_event": parsed["info"].error_event})
    pending_overlay = {c["record"]["call_id"]: {"reclassified_error_type": "rate_limited"} for c in candidates}
    eff = {**overlay, **pending_overlay}

    done = rec.completed()
    reopened = {(r["case_id"], r["task"], r["arm"], r["rep"]) for r in records if r.get("schema") == "m-reopen/1"}
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    for r in calls:
        by_key[(r["case_id"], r["task"], r["arm"], r["rep"])].append(r)
    sched = [(s["case"]["id"], TASKS[s["case"]["block"]][0], "G", s["rep"])
             for s in build_schedule(load_cases(DATA), ["G"])]
    state: dict[str, list] = defaultdict(list)
    for key in sched:
        atts = by_key.get(key, [])
        has_ok = any(a["status"] == "ok" for a in atts)
        all_rl = bool(atts) and all(effective_error_type(a, eff) == "rate_limited" for a in atts
                                    if a["status"] != "ok")
        if key in done:
            if has_ok:
                state["completed_ok"].append(key)
            elif all_rl:
                state["final_failed_rate_limited"].append(key)
            else:
                state["final_failed_other"].append(key)
        elif key in reopened:
            state["reopened_after_rate_limit"].append(key)
        elif atts:
            state["interrupted" if not has_ok else "interrupted_after_ok"].append(key)
        else:
            state["never_started"].append(key)
    return {"candidates": candidates, "state": state, "by_key": by_key, "schedule_size": len(sched),
            "overlay_existing": len(overlay)}


def _fmt(key: tuple) -> str:
    return f"{key[0]} {key[2]} r{key[3]}"


def cmd_status(run_dir: Path) -> int:
    s = scan(run_dir)
    print(f"G executions in schedule: {s['schedule_size']}")
    print(f"attempts to reclassify (not yet applied): {len(s['candidates'])}; already in overlay: "
          f"{s['overlay_existing']}")
    for name in ("completed_ok", "final_failed_rate_limited", "final_failed_other", "reopened_after_rate_limit",
                 "interrupted", "interrupted_after_ok", "never_started"):
        keys = s["state"].get(name, [])
        detail = "" if name in ("completed_ok", "never_started") else ": " + ", ".join(map(_fmt, sorted(keys)))
        print(f"  {name}: {len(keys)}{detail}")
    pending = sum(len(s["state"].get(n, [])) for n in ("final_failed_rate_limited", "reopened_after_rate_limit",
                                                         "interrupted", "interrupted_after_ok", "never_started"))
    print(f"G executions to run on resume (after apply): {pending}")
    return 0


def cmd_apply(run_dir: Path, decision_ref: str) -> int:
    run_dir = Path(run_dir)
    s = scan(run_dir)
    rec = Recorder(run_dir)
    with (run_dir / OVERLAY).open("a", encoding="utf-8") as f:
        for c in s["candidates"]:
            r = c["record"]
            f.write(json.dumps({
                "schema": "m-reclass/1", "call_id": r["call_id"], "case_id": r["case_id"], "block": r["block"],
                "task": r["task"], "arm": r["arm"], "rep": r["rep"], "attempt": r["attempt"],
                "is_repair": r["is_repair"], "ts_start": r["ts_start"], "http_status": r["http_status"],
                "original_status": r["status"], "original_error_type": r["error_type"],
                "reclassified_error_type": "rate_limited", "category": "operational",
                "counts_as_quality_error": False,
                "evidence": {"raw_ref": r["raw_ref"], "raw_sha256": c["raw_sha256"], "error_event": c["error_event"]},
                "rule": RULE, "decision_ref": decision_ref, "ts": _now()}, ensure_ascii=False) + "\n")
    reopened = []
    for key in s["state"].get("final_failed_rate_limited", []):
        case_id, task, arm, rep = key
        atts = s["by_key"][key]
        rec.mark_reopen({"run_id": atts[0]["run_id"], "case_id": case_id, "task": task, "arm": arm, "rep": rep},
                        reason="operational failure: all attempts rate_limited (IAedu quota); not a quality error",
                        decision_ref=decision_ref, call_ids=[a["call_id"] for a in atts])
        reopened.append(key)
    print(f"reclassified attempts appended: {len(s['candidates'])}")
    print(f"executions reopened: {len(reopened)}: " + ", ".join(map(_fmt, reopened)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["status", "apply"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--decision-ref", default=None)
    a = ap.parse_args(argv)
    run_dir = ROOT / "results" / "experiment_m" / a.run_id
    if a.command == "status":
        return cmd_status(run_dir)
    if not a.decision_ref:
        ap.error("apply requires --decision-ref")
    return cmd_apply(run_dir, a.decision_ref)


if __name__ == "__main__":
    sys.exit(main())
