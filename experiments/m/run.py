"""Experiment M runner (plan §3.4, §5). Refuses to run unless the ground truth is frozen.

    python -m experiments.m.run --run-id <id>                 # all arms, all blocks, 3 reps
    python -m experiments.m.run --run-id <id> --arms Lg Lp    # local arms only (no network needed)
    python -m experiments.m.run --run-id dry --dry-run        # FakeProvider, no model calls (AT-10)
    python -m experiments.m.run --run-id m1 --arms G --max-iaedu-requests 5   # controlled test (EXEC v2)

Resumable: executions that already have a final marker are skipped, so a stop (budget, breaker,
interruption) never duplicates requests. An execution stopped by a StopRun gets no final marker and is
run again on the next resume (its earlier attempts are kept). Exit codes: 0 done, 2 stopped (see message),
3 daily budget, 4 IAedu rate limit (EXEC v2: no retry, no further IAedu request), 5 --max-iaedu-requests
reached. Every invocation is appended to <run_dir>/invocations.jsonl.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import random
import re
import sys
import uuid
from pathlib import Path

from pydantic import ValidationError

from experiments.m import freeze
from experiments.m.common import DATA, PROMPTS, ROOT, assert_not_reserved, case_set_sha256, load_cases, sha256_file
from experiments.m.schemas import TASKS
from soloops.llm.base import LLMRequest, LLMResult, StopRun
from soloops.llm.iaedu import now_iso
from soloops.llm.prompting import render
from soloops.llm.recording import Recorder

EXP_VERSION = "M-v1"
EXEC_VERSION = "exec-v2"   # docs/EXPERIMENT_M_INCIDENT_01.md (rate limit handling); data/scoring unchanged
EXEC_MANIFEST = DATA / "EXEC_MANIFEST.sha256"
REPS = 3
ORDER_SEED = 20261122
ARMS = ("G", "Lg", "Lp")
LP_BLOCKS = ("E",)                                     # decision 2: Lp only on the 30 extraction cases
LOCAL_GGUF = "models/qwen3-4b-q4km/Qwen3-4B-Q4_K_M.gguf"
LOCAL_SHA = "ab27b9bfa375a178d6cba48f3ad892b94b7739659dcc7aae8058ce0ffed6b328"
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def strip_fences(s: str | None) -> str:
    return _FENCE.sub("", (s or "").strip()).strip()


def validate(text: str | None, model) -> dict:
    if model is None:
        ok = bool((text or "").strip())
        return {"valid": ok, "errors": [] if ok else ["empty text"], "parsed": None}
    try:
        return {"valid": True, "errors": [], "parsed": model.model_validate_json(strip_fences(text)).model_dump()}
    except ValidationError as e:
        return {"valid": False, "errors": [f"{'/'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()][:10],
                "parsed": None}


class FakeProvider:
    """Deterministic stand-in for --dry-run and tests: never calls a model."""
    name = "fake"

    def __init__(self, arm: str):
        self.arm = arm

    def generate(self, req: LLMRequest) -> list[LLMResult]:
        task = req.meta.get("task")
        if task == "extract":
            text = json.dumps({"itens": [], "restricoes": [], "orcamento_valor": None, "orcamento_moeda": None,
                               "prazo_texto": None, "prazo_relativo": False, "ambiguo": False, "ambiguidades": []})
        elif task == "judge":
            text = json.dumps({"rotulo": "correct", "item_afetado": None, "justificacao": "teste"})
        else:
            text = "Texto de teste em português de Portugal."
        ts = now_iso()
        return [LLMResult(provider="fake", model_expected="fake", model_reported="fake", attempt=1,
                          thread_id=f"fake-{uuid.uuid4().hex[:8]}", status="ok", ts_start=ts, ts_end=ts,
                          ttft_s=0.01, total_s=0.02, text=text, params={"grammar": req.use_grammar})]


def build_schedule(cases: list[dict], arms: list[str], reps: int = REPS, seed: int = ORDER_SEED) -> list[dict]:
    sched = [{"case": c, "arm": arm, "rep": r} for c in cases for arm in arms for r in range(1, reps + 1)
             if not (arm == "Lp" and c["block"] not in LP_BLOCKS)]
    random.Random(seed).shuffle(sched)  # interleaves arms and cases (plan §3.4 "Ordem")
    return sched


def make_providers(arms: list[str], dry_run: bool, iaedu_overrides: dict | None = None) -> dict:
    if dry_run:
        return {a: FakeProvider(a) for a in arms}
    providers: dict = {}
    if "G" in arms:
        from soloops.llm.iaedu import IAEduConfig, IAEduProvider
        providers["G"] = IAEduProvider(IAEduConfig.from_env(
            budget_file=str(ROOT / "results" / "experiment_m" / "iaedu_budget.json"), **(iaedu_overrides or {})))
    if {"Lg", "Lp"} & set(arms):
        from soloops.llm.local import LocalLLMProvider
        local = LocalLLMProvider(ROOT / LOCAL_GGUF, LOCAL_SHA)
        for a in ("Lg", "Lp"):
            if a in arms:
                providers[a] = local
    return providers


def exit_code(reason: str) -> int:
    if reason.startswith("budget_exceeded"):
        return 3
    if reason.startswith("rate_limited") or reason.startswith("halted: rate_limited"):
        return 4
    if reason.startswith("request_cap"):
        return 5
    return 2


def run(run_id: str, arms: list[str], blocks: list[str], dry_run: bool = False, data_dir: Path = DATA,
        results_root: Path = ROOT / "results" / "experiment_m", reps: int = REPS, providers: dict | None = None,
        iaedu_overrides: dict | None = None) -> int:
    assert_not_reserved(data_dir)
    ok, problems = freeze.verify(data_dir)
    if not ok:
        print("REFUSING TO RUN — ground truth not frozen / manifest invalid:\n  " + "\n  ".join(problems))
        return 2
    cases = load_cases(data_dir, blocks=tuple(blocks))
    case_hash = case_set_sha256(data_dir)
    run_dir = Path(results_root) / run_id
    rec = Recorder(run_dir)
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps({
            "run_id": run_id, "exp_version": EXP_VERSION, "created_utc": now_iso(), "arms": arms, "blocks": blocks,
            "reps": reps, "order_seed": ORDER_SEED, "case_set_sha256": case_hash,
            "data_manifest_sha256": sha256_file(data_dir / "MANIFEST.sha256"),
            "models_lock_sha256": sha256_file(ROOT / "models.lock.json") if (ROOT / "models.lock.json").exists() else None,
            "prompts_sha256": {p.name: sha256_file(p) for p in sorted(PROMPTS.glob("*.txt"))},
            "python": platform.python_version(), "dry_run": dry_run,
            "iaedu": {"agent_id": os.environ.get("IAEDU_AGENT_ID"), "expected_model": "gpt-5.5",
                      "daily_limit": 250, "min_interval_s": 3, "max_retries": 2, "breaker": "5 failures -> 10 min"},
        }, indent=2), encoding="utf-8")
    done = rec.completed()
    inv = {"schema": "m-invocation/1", "ts_utc": now_iso(), "run_id": run_id, "arms": arms, "blocks": blocks,
           "dry_run": dry_run, "iaedu_overrides": iaedu_overrides or {}, "exec_version": EXEC_VERSION,
           "exec_manifest_sha256": sha256_file(EXEC_MANIFEST) if EXEC_MANIFEST.exists() else None}
    with (run_dir / "invocations.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(inv) + "\n")
    providers = providers or make_providers(arms, dry_run, iaedu_overrides)
    sched = [s for s in build_schedule(cases, arms, reps) if (s["case"]["id"], TASKS[s["case"]["block"]][0],
                                                              s["arm"], s["rep"]) not in done]
    print(f"{len(sched)} executions to run ({len(done)} already done)")
    for i, s in enumerate(sched, 1):
        c, arm, rep = s["case"], s["arm"], s["rep"]
        task, tpl_name, schema_model = TASKS[c["block"]]
        schema = schema_model.model_json_schema() if schema_model else None
        template = (PROMPTS / tpl_name).read_text(encoding="utf-8")
        prompt, phash, nonce, _ = render(template, c["input_text"], schema)
        ctx = {"run_id": run_id, "exp_version": EXP_VERSION, "case_id": c["id"], "block": c["block"], "task": task,
               "case_set_sha256": case_hash, "arm": arm, "rep": rep, "is_repair": False, "repair_of": None,
               "prompt_version": tpl_name.removesuffix(".txt"), "prompt_sha256": phash, "nonce": nonce}
        req = LLMRequest(prompt=prompt, prompt_sha256=phash, nonce=nonce, response_schema=schema,
                         use_grammar=(arm == "Lg" and schema is not None), seed=1000 + rep, max_tokens=512,
                         meta={k: ctx[k] for k in ("run_id", "case_id", "task", "rep")})
        try:
            attempts = providers[arm].generate(req)
        except StopRun as e:
            for a in e.attempts:
                rec.write(a, ctx, {"valid": None, "errors": [], "parsed": None})
            print(f"STOPPED at {c['id']} {arm} r{rep}: {e.reason}")
            return exit_code(e.reason)
        last_rec = None
        for a in attempts:
            v = validate(a.text, schema_model) if a.status == "ok" else {"valid": None, "errors": [], "parsed": None}
            last_rec = rec.write(a, ctx, v)
        final = attempts[-1]
        if final.status == "ok" and schema_model is not None and not last_rec["validation"]["valid"]:
            # one JSON repair, identical for every arm (plan §3.4)
            rtpl = (PROMPTS / "repair_v1.txt").read_text(encoding="utf-8")
            masked_task = prompt.replace(nonce, "{NONCE}")
            rtpl = rtpl.replace("{TASK}", masked_task).replace(
                "{ERRORS}", "; ".join(last_rec["validation"]["errors"])[:600])
            rprompt, rhash, rnonce, _ = render(rtpl, final.text or "", None)
            rctx = {**ctx, "is_repair": True, "repair_of": last_rec["call_id"], "prompt_version": "repair_v1",
                    "prompt_sha256": rhash, "nonce": rnonce}
            rreq = LLMRequest(prompt=rprompt, prompt_sha256=rhash, nonce=rnonce, response_schema=schema,
                              use_grammar=(arm == "Lg"), seed=2000 + rep, max_tokens=512,
                              meta={**req.meta, "is_repair": True})
            try:
                rattempts = providers[arm].generate(rreq)
            except StopRun as e:
                for a in e.attempts:
                    rec.write(a, rctx, {"valid": None, "errors": [], "parsed": None})
                print(f"STOPPED during repair at {c['id']} {arm} r{rep}: {e.reason}")
                return exit_code(e.reason)
            for a in rattempts:
                rec.write(a, rctx, validate(a.text, schema_model) if a.status == "ok"
                          else {"valid": None, "errors": [], "parsed": None})
        rec.mark_final(ctx)
        if i % 10 == 0 or i == len(sched):
            print(f"[{i}/{len(sched)}] {dt.datetime.now():%H:%M:%S} last={c['id']} {arm} r{rep} -> {final.status}")
    print(f"done -> {run_dir}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--blocks", nargs="*", default=["E", "I", "S", "P"], choices=["E", "I", "S", "P"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-iaedu-requests", type=int, default=None,
                    help="hard cap on IAedu HTTP requests in this invocation (controlled test / batches)")
    ap.add_argument("--iaedu-min-interval", type=float, default=None,
                    help="seconds between IAedu requests (default 3, IAEduConfig)")
    a = ap.parse_args(argv)
    run_id = a.run_id or uuid.uuid4().hex[:8]
    ov = {}
    if a.max_iaedu_requests is not None:
        ov["max_requests"] = a.max_iaedu_requests
    if a.iaedu_min_interval is not None:
        ov["min_interval_s"] = a.iaedu_min_interval
    return run(run_id, a.arms, a.blocks, dry_run=a.dry_run, iaedu_overrides=ov)


if __name__ == "__main__":
    sys.exit(main())
