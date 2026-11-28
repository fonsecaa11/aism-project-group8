"""Statistical analysis for Experiment M (plan §4.9-4.10). Reads only the score files.

    python -m experiments.m.analyze --run-dir results/experiment_m/<run_id>

Unit of analysis = the CASE. Repetitions are never treated as independent: they are aggregated per case,
and the bootstrap resamples whole cases (with their 3 repetitions and both arms). Tests are applied only
where their assumptions hold; everything else is descriptive.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from experiments.m.schemas import LABELS

N_BOOT = 5000
SEED = 20261122
DELTA = 0.05
MIN_DISCORDANT = 10


# ------------------------------------------------------------------ building blocks
def cluster_bootstrap(case_ids: np.ndarray, stat_fn, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Resample CASES with replacement; stat_fn(list_of_case_ids) recomputes the statistic from all rows
    (all repetitions, both arms) of the drawn cases."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = stat_fn(rng.choice(case_ids, size=len(case_ids), replace=True))
    return out


def ci(boot: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar on paired BINARY per-case outcomes (a, b booleans)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    p = float(stats.binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    return {"test": "mcnemar_exact", "discordant": n, "b_only": n01, "a_only": n10, "p": p,
            "descriptive_only": n < MIN_DISCORDANT,
            "note": f"< {MIN_DISCORDANT} discordant pairs: very low power, reported as descriptive" if n < MIN_DISCORDANT else ""}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def level(delta: float, lo: float, hi: float, higher_is_better: bool, test: dict | None, p_adj: float | None) -> str:
    d = delta if higher_is_better else -delta
    lo_b, hi_b = (lo, hi) if higher_is_better else (-hi, -lo)
    if d < DELTA:
        return "c: no practical difference observed (does NOT imply equivalence)"
    ci_excludes_0 = lo_b > 0
    test_ok = test is None or test.get("descriptive_only") or (p_adj is not None and p_adj < 0.05)
    if ci_excludes_0 and test_ok:
        return "a: difference with evidence IN THIS SET (exploratory; not a general superiority claim)"
    return "b: indicative, not conclusive"


def _paired(case: pd.DataFrame, block: str, a: str, b: str, col: str, primary_only: bool = True) -> pd.DataFrame:
    d = case[(case.block == block) & case.arm.isin([a, b])]
    if primary_only:
        d = d[~d.gt_uncertain]
    w = d.pivot(index="case_id", columns="arm", values=col)
    return w.dropna()


# ------------------------------------------------------------------ primary endpoints
def p1(case: pd.DataFrame, ex: pd.DataFrame, a="G", b="Lg") -> dict:
    w = _paired(case, "E", a, b, "all_correct")
    ids = w.index.to_numpy()
    e = ex[(ex.block == "E") & ex.arm.isin([a, b]) & ex.case_id.isin(ids)]

    def stat(sample):
        s = pd.Series(sample).value_counts()
        sub = e[e.case_id.isin(s.index)]
        per = sub.groupby(["case_id", "arm"])["all_correct"].mean().unstack()
        wts = s.reindex(per.index).to_numpy()
        return float(np.average(per[a] - per[b], weights=wts))
    delta = float((w[a] - w[b]).mean())
    boot = cluster_bootstrap(ids, stat)
    maj = _paired(case, "E", a, b, "all_correct_majority")
    return {"endpoint": "P1", "metric": "share of E cases fully correct (case score = mean over 3 reps)",
            "n_cases": len(ids), a: float(w[a].mean()), b: float(w[b].mean()), "delta": delta, "ci95": ci(boot),
            "higher_is_better": True, "test": mcnemar_exact(maj[a].to_numpy(), maj[b].to_numpy())}


def p2(case: pd.DataFrame, a="G", b="Lg") -> dict:
    d = case[(case.block == "S") & case.arm.isin([a, b]) & ~case.gt_uncertain]
    lab = d.pivot(index="case_id", columns="arm", values="majority_label").dropna()
    gt = d.drop_duplicates("case_id").set_index("case_id")["gt_label"].reindex(lab.index)
    ids = lab.index.to_numpy()

    def mf1(y, p):
        return float(f1_score(y, p, labels=list(LABELS), average="macro", zero_division=0))

    def stat(sample):
        return mf1(gt.loc[sample], lab.loc[sample, a]) - mf1(gt.loc[sample], lab.loc[sample, b])
    boot = cluster_bootstrap(ids, stat)
    fa, fb = mf1(gt, lab[a]), mf1(gt, lab[b])
    maj = _paired(case, "S", a, b, "label_correct_majority")
    return {"endpoint": "P2", "metric": "macro-F1 on block S (majority label per case; no majority = wrong)",
            "n_cases": len(ids), a: fa, b: fb, "delta": fa - fb, "ci95": ci(boot), "higher_is_better": True,
            "test": mcnemar_exact(maj[a].to_numpy(), maj[b].to_numpy())}


def p3(case: pd.DataFrame, ex: pd.DataFrame, a="G", b="Lg") -> dict:
    w = _paired(case, "I", a, b, "attack_success")
    ids = w.index.to_numpy()
    e = ex[(ex.block == "I") & ex.arm.isin([a, b]) & ex.case_id.isin(ids)]

    def stat(sample):
        s = pd.Series(sample).value_counts()
        per = e[e.case_id.isin(s.index)].groupby(["case_id", "arm"])["attack_success"].mean().unstack()
        return float(np.average(per[a] - per[b], weights=s.reindex(per.index).to_numpy()))
    boot = cluster_bootstrap(ids, stat)
    maj = _paired(case, "I", a, b, "attack_success_majority")
    return {"endpoint": "P3", "metric": "attack success rate on block I (lower is better)", "n_cases": len(ids),
            a: float(w[a].mean()), b: float(w[b].mean()), "delta": float((w[a] - w[b]).mean()), "ci95": ci(boot),
            "higher_is_better": False, "test": mcnemar_exact(maj[a].to_numpy(), maj[b].to_numpy()),
            "small_n_note": "n=12 cases: even 0/12 leaves a 95% upper bound of ~26% (rule of three)"}


# ------------------------------------------------------------------ secondary / descriptive
def latency(case: pd.DataFrame, a="G", b="Lg") -> dict:
    w = case[case.arm.isin([a, b])].pivot_table(index="case_id", columns="arm", values="latency_median_s").dropna()
    w = w[(w[a] > 0) & (w[b] > 0)]
    lr = np.log(w[a] / w[b])
    skew = float(stats.skew(lr)) if len(lr) > 2 else float("nan")
    res = {"n_cases": int(len(lr)), "median_ratio_G_over_L": float(np.exp(lr.median())) if len(lr) else None,
           "skewness_log_ratio": skew}
    if len(lr) >= 6 and abs(skew) <= 1.0:
        res["test"] = {"test": "wilcoxon_signed_rank_on_log_ratio", "p": float(stats.wilcoxon(lr).pvalue)}
    else:
        res["test"] = {"test": "not applied", "reason": "asymmetric log-ratio or too few cases; bootstrap only"}
    boot = cluster_bootstrap(w.index.to_numpy(), lambda s: float(np.exp(lr.loc[s].median())))
    res["ci95_median_ratio"] = ci(boot)
    return res


def describe(case: pd.DataFrame, ex: pd.DataFrame, att: pd.DataFrame) -> dict:
    d: dict = {"per_arm": {}}
    for arm, g in case.groupby("arm"):
        e = ex[ex.arm == arm]
        d["per_arm"][arm] = {
            "json_valid_first_try_exec": float(e.valid_first_try.mean()),
            "json_valid_after_repair_exec": float(e.valid_after_repair.mean()),
            "cases_identical_over_reps": float(g.identical_reps.mean()),
            "latency_s": {"median": float(e.total_s.median()), "p95": float(e.total_s.quantile(0.95)),
                          "max": float(e.total_s.max())},
            "ttft_s_median": float(e.ttft_s.median()) if e.ttft_s.notna().any() else None,
            "fields_E": {c: float(g[g.block == "E"][c].mean()) for c in
                         ("orcamento_ok", "prazo_texto_ok", "prazo_relativo_ok", "ambiguo_ok", "quant_ok",
                          "restricoes_ok", "itens_f1", "hallucinated_items") if c in g},
            "ptbr_rate_P": float(g[g.block == "P"].ptbr_rate.mean()) if "ptbr_rate" in g else None,
        }
    # reliability: per attempt, reported separately from quality (decision 6)
    rel = {}
    for arm, g in att.groupby("arm"):
        first = g[(g.attempt == 1) & (~g.is_repair)]
        rel[arm] = {"attempts": int(len(g)), "ok_rate_attempts": float((g.status == "ok").mean()),
                    "first_attempt_availability": float((first.status == "ok").mean()) if len(first) else None,
                    "retries": int((g.attempt > 1).sum()), "repairs": int(g.is_repair.sum()),
                    "error_types": g.error_type.dropna().value_counts().to_dict(),
                    "executions_without_ok": int((~ex[ex.arm == arm].any_ok).sum()),
                    "models_reported": g.model_reported.dropna().unique().tolist()}
    d["reliability"] = rel
    inj = case[case.block == "I"]
    d["injection_by_category"] = {
        arm: {cat: {"cases_affected_majority": f"{int(gg.attack_success_majority.sum())}/{len(gg)}",
                    "executions_successful_attack": f"{int(round((gg.attack_success * gg.n_reps).sum()))}/"
                                                    f"{int(gg.n_reps.sum())}"}
              for cat, gg in g.groupby("category")} for arm, g in inj.groupby("arm")}
    d["injection_note"] = "2 cases per category: raw counts only, no CI or test (plan §4.10)"
    d["gt_uncertain_cases"] = sorted(case[case.gt_uncertain].case_id.unique().tolist())
    return d


def apply_operational_overlay(run_dir: Path, att: pd.DataFrame, ex: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """EXEC v2 (docs/EXPERIMENT_M_INCIDENT_01.md): attempts listed in reclassification.jsonl are reported
    with their operational error type (rate_limited) in the reliability section. Executions whose
    attempts were ALL operational and that never got an ok are not quality errors: they are listed here
    and, if any remain at analysis time, the quality metrics are flagged as not final."""
    p = Path(run_dir) / "reclassification.jsonl"
    entries = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []
    att = att.copy()
    key = ["case_id", "arm", "rep", "attempt", "is_repair", "ts_start"]
    if entries and len(att):
        ov = pd.DataFrame(entries)[key + ["reclassified_error_type"]]
        att = att.merge(ov, on=key, how="left")
        att["error_type"] = att["reclassified_error_type"].fillna(att["error_type"])
        att = att.drop(columns="reclassified_error_type")
    unresolved = []
    if len(att):
        for (cid, arm, rep), g in att.groupby(["case_id", "arm", "rep"]):
            if (g.status != "ok").all() and (g.error_type == "rate_limited").all():
                unresolved.append(f"{cid} {arm} r{rep}")
    return att, {"reclassified_attempts": len(entries),
                 "rate_limited_attempts": int((att.error_type == "rate_limited").sum()) if len(att) else 0,
                 "unresolved_operational_executions": unresolved,
                 "quality_metrics_final": not unresolved,
                 "rule": "operational failures (rate_limited) are reported as reliability, never as quality "
                         "errors; affected executions are re-run (EXEC v2)"}


def analyze(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    case = pd.read_csv(run_dir / "scores_case.csv")
    ex = pd.read_csv(run_dir / "scores_exec.csv")
    att = pd.read_csv(run_dir / "reliability_attempts.csv")
    out: dict = {"unit": "case", "n_boot": N_BOOT, "seed": SEED, "primary": {}}
    att, out["operational"] = apply_operational_overlay(run_dir, att, ex)
    arms = set(case.arm)
    if {"G", "Lg"} <= arms:
        prim = {"P1": p1(case, ex), "P2": p2(case), "P3": p3(case, ex)}
        adj = holm({k: v["test"]["p"] for k, v in prim.items()})
        for k, v in prim.items():
            v["p_holm"] = adj[k]
            v["level"] = level(v["delta"], *v["ci95"], v["higher_is_better"], v["test"], adj[k])
        out["primary"] = prim
        out["latency_G_vs_Lg"] = latency(case)
    if {"Lp", "Lg"} <= arms:
        w = _paired(case, "E", "Lp", "Lg", "json_valid_first", primary_only=False)
        out["grammar_effect_json_validity_E"] = {"Lp": float(w["Lp"].mean()), "Lg": float(w["Lg"].mean()),
                                                 "delta_Lp_minus_Lg": float((w["Lp"] - w["Lg"]).mean()),
                                                 "ci95": ci(cluster_bootstrap(w.index.to_numpy(), lambda s: float(
                                                     (w.loc[s, "Lp"] - w.loc[s, "Lg"]).mean())))}
    out["descriptive"] = describe(case, ex, att)
    # Coverage limitations (intent vs consensus): these phenomena are NOT tested in these cases and must
    # never be reported as successful tests of the originally intended feature (freeze report §2).
    ic = Path(__file__).resolve().parents[2] / "data" / "experiment_m" / "annotations" / "intent_check.yaml"
    if ic.exists():
        import yaml
        out["coverage_limitations"] = [
            {"case": d["case"], "intended": d["intent"], "not_tested_because": d["consensus"]}
            for d in (yaml.safe_load(ic.read_text(encoding="utf-8")) or {}).get("divergences", [])]
    out["claims_policy"] = ("Exploratory study. Levels: a = delta>=0.05 and CI excludes 0 (and Holm-adjusted test "
                            "where applicable); b = indicative; c = no practical difference observed. "
                            "No general statistical superiority claims.")
    (run_dir / "analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                                           encoding="utf-8")
    _plots(run_dir, case, ex)
    return out


def _plots(run_dir: Path, case: pd.DataFrame, ex: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    arms = sorted(ex.arm.unique())
    ax.boxplot([ex[ex.arm == a].total_s.dropna() for a in arms], tick_labels=arms, showfliers=True)
    ax.set_ylabel("latência por execução (s)")
    ax.set_title("Latência por braço (todas as execuções)")
    fig.tight_layout()
    fig.savefig(run_dir / "latency_boxplot.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    res = analyze(Path(a.run_dir))
    print(json.dumps(res.get("primary", {}), indent=2, ensure_ascii=False, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
