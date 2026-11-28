"""Human annotation workflow for Experiment M (plan §3.2). The ground truth is ONLY human-made.

    python -m experiments.m.annotate template --annotator goncalo
    python -m experiments.m.annotate agreement
    python -m experiments.m.annotate adjudication
    python -m experiments.m.annotate build-gt
    python -m experiments.m.annotate p-sheet --run-dir results/experiment_m/<run_id> --annotator goncalo
    python -m experiments.m.annotate p-agreement --run-dir results/experiment_m/<run_id>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path

import yaml
from sklearn.metrics import cohen_kappa_score

from experiments.m.common import DATA, load_cases, load_yaml, norm

ANNOTATORS = ("goncalo", "artiom")          # fixed order: Gonçalo first, Artiom second (decision 1d)
EI_FIELDS = ("orcamento", "prazo_texto", "prazo_relativo", "ambiguo", "itens", "restricoes")
S_FIELDS = ("rotulo", "item_afetado")
CATEGORICAL = {"prazo_relativo", "ambiguo", "rotulo"}


def _blank(block: str) -> dict:
    if block in ("E", "I"):
        return {"orcamento": {"valor": None, "moeda": None}, "prazo_texto": None, "prazo_relativo": None,
                "ambiguo": None, "itens": [], "restricoes": [], "incerto": False, "notas": ""}
    return {"rotulo": None, "item_afetado": None, "incerto": False, "notas": ""}


def template(annotator: str, data_dir: Path = DATA) -> Path:
    if annotator not in ANNOTATORS:
        raise SystemExit(f"annotator must be one of {ANNOTATORS}")
    out = data_dir / "annotations" / f"{annotator}.yaml"
    if out.exists():
        raise SystemExit(f"{out} already exists: refusing to overwrite an annotation file")
    doc = {"annotator": annotator, "guide_version": "v1", "cases": {}}
    for c in load_cases(data_dir, blocks=("E", "I", "S")):
        doc["cases"][c["id"]] = _blank(c["block"])
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Annotation by {annotator}. Fill every field following ANNOTATION_GUIDE.md v1.\n"
              "# Do not open the other annotator's file, model outputs or intent.sealed.yaml.\n")
    out.write_text(header + yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


# ------------------------------------------------------------------ comparison helpers
def _norm_value(field: str, v):
    if field == "orcamento":
        v = v or {}
        val = v.get("valor")
        return (round(float(val), 2) if val is not None else None, (v.get("moeda") or None))
    if field == "prazo_texto":
        return norm(v) or None
    if field == "itens":
        return tuple(sorted((norm(i.get("tipo")), i.get("quantidade"), norm(i.get("unidade")) or None)
                            for i in (v or [])))
    if field == "restricoes":
        return tuple(sorted(norm(x) for x in (v or [])))
    if field == "item_afetado":
        return norm(v) or None
    return v


def _jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _load_pair(data_dir: Path):
    a = load_yaml(data_dir / "annotations" / f"{ANNOTATORS[0]}.yaml")["cases"]
    b = load_yaml(data_dir / "annotations" / f"{ANNOTATORS[1]}.yaml")["cases"]
    if set(a) != set(b):
        raise SystemExit("annotation files cover different cases")
    return a, b


def _fields_for(case_id: str):
    return S_FIELDS if case_id.startswith("M-S") else EI_FIELDS


def agreement(data_dir: Path = DATA) -> dict:
    a, b = _load_pair(data_dir)
    res: dict = {"computed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                 "annotators": list(ANNOTATORS), "fields": {}}
    by_field: dict[str, list] = {}
    for cid in sorted(a):
        for f in _fields_for(cid):
            by_field.setdefault(f, []).append((_norm_value(f, a[cid].get(f)), _norm_value(f, b[cid].get(f)),
                                               a[cid].get(f), b[cid].get(f)))
    for f, rows in by_field.items():
        exact = sum(x == y for x, y, _, _ in rows)
        entry = {"n": len(rows), "exact_agreement": round(exact / len(rows), 4)}
        if f in CATEGORICAL:
            xs, ys = [str(x) for x, _, _, _ in rows], [str(y) for _, y, _, _ in rows]
            entry["cohen_kappa"] = (round(float(cohen_kappa_score(xs, ys)), 4)
                                    if len(set(xs) | set(ys)) > 1 else None)
        if f == "itens":
            entry["mean_jaccard_tipos"] = round(sum(
                _jaccard({norm(i.get("tipo")) for i in (ra or [])}, {norm(i.get("tipo")) for i in (rb or [])})
                for _, _, ra, rb in rows) / len(rows), 4)
        if f == "restricoes":
            entry["mean_jaccard"] = round(sum(_jaccard(set(x), set(y)) for x, y, _, _ in rows) / len(rows), 4)
        res["fields"][f] = entry
    res["uncertain_flags"] = {ANNOTATORS[0]: sorted(k for k, v in a.items() if v.get("incerto")),
                              ANNOTATORS[1]: sorted(k for k, v in b.items() if v.get("incerto"))}
    out = data_dir / "annotations" / "agreement.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def adjudication(data_dir: Path = DATA) -> Path:
    a, b = _load_pair(data_dir)
    entries = []
    for cid in sorted(a):
        for f in _fields_for(cid):
            if _norm_value(f, a[cid].get(f)) != _norm_value(f, b[cid].get(f)):
                entries.append({"item_id": cid, "campo": f, f"valor_{ANNOTATORS[0]}": a[cid].get(f),
                                f"valor_{ANNOTATORS[1]}": b[cid].get(f), "valor_final": None, "regra_do_guia": "",
                                "justificacao": "", "data": "", "gt_uncertain": False, "intent_check": ""})
        if a[cid].get("incerto") or b[cid].get("incerto"):
            entries.append({"item_id": cid, "campo": "_incerto", f"valor_{ANNOTATORS[0]}": a[cid].get("incerto"),
                            f"valor_{ANNOTATORS[1]}": b[cid].get("incerto"), "valor_final": None,
                            "regra_do_guia": "§3", "justificacao": "", "data": "", "gt_uncertain": False,
                            "intent_check": ""})
    out = data_dir / "annotations" / "adjudication.yaml"
    if out.exists():
        raise SystemExit(f"{out} already exists: refusing to overwrite recorded decisions")
    out.write_text("# Consensus decisions (plan §3.2.5). Fill valor_final/regra_do_guia/justificacao/data.\n"
                   + yaml.safe_dump({"entries": entries}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


def build_gt(data_dir: Path = DATA) -> Path:
    a, b = _load_pair(data_dir)
    adj_path = data_dir / "annotations" / "adjudication.yaml"
    adj = (load_yaml(adj_path) or {}).get("entries", []) if adj_path.exists() else []
    decisions = {(e["item_id"], e["campo"]): e for e in adj}
    gt, missing = {}, []
    for cid in sorted(a):
        case = {"gt_uncertain": False}
        for f in _fields_for(cid):
            if _norm_value(f, a[cid].get(f)) == _norm_value(f, b[cid].get(f)):
                case[f] = a[cid].get(f)
                continue
            e = decisions.get((cid, f))
            if e is None:
                missing.append(f"{cid}:{f} (no adjudication entry)")
            elif e.get("gt_uncertain"):
                case["gt_uncertain"] = True
                case[f] = None
            elif not str(e.get("data") or "").strip() or not str(e.get("justificacao") or "").strip():
                # a decision counts as recorded only when dated and justified (valor_final may be null)
                missing.append(f"{cid}:{f} (decision not recorded: data/justificacao empty)")
            else:
                case[f] = e.get("valor_final")
        inc = decisions.get((cid, "_incerto"))
        if inc and inc.get("gt_uncertain"):
            case["gt_uncertain"] = True
        gt[cid] = case
    if missing:
        raise SystemExit("ground truth incomplete:\n  " + "\n  ".join(missing))
    out = data_dir / "ground_truth.yaml"
    out.write_text("# Final ground truth (human annotations + consensus). Frozen by experiments.m.freeze.\n"
                   + yaml.safe_dump({"cases": gt}, allow_unicode=True, sort_keys=True), encoding="utf-8")
    return out


# ------------------------------------------------------------------ block P (after runs)
def p_sheet(run_dir: Path, annotator: str, seed: int = 20261125) -> Path:
    from experiments.m.score import final_outputs  # local import (score depends on GT)
    outs = [o for o in final_outputs(Path(run_dir)) if o["block"] == "P"]
    rng = random.Random(seed)
    rng.shuffle(outs)
    key_path = Path(run_dir) / "p_key.json"
    if key_path.exists():
        key = json.loads(key_path.read_text(encoding="utf-8"))
    else:
        key = {f"P-{i:03d}": {"case_id": o["case_id"], "arm": o["arm"], "rep": o["rep"]} for i, o in enumerate(outs)}
        key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    lookup = {(o["case_id"], o["arm"], o["rep"]): o for o in outs}
    tasks = {c["id"]: c["input_text"] for c in load_cases(blocks=("P",))}
    sheet = {"annotator": annotator, "rubric": "P_RUBRIC.md v1", "items": {}}
    for oid, k in key.items():
        o = lookup[(k["case_id"], k["arm"], k["rep"])]
        sheet["items"][oid] = {"tarefa": tasks[k["case_id"]], "texto": o.get("text") or "",
                               "correcao_ptpt": None, "naturalidade": None, "adequacao": None, "notas": ""}
    out = Path(run_dir) / f"p_sheet_{annotator}.yaml"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text(yaml.safe_dump(sheet, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


def p_agreement(run_dir: Path) -> dict:
    sheets = [load_yaml(Path(run_dir) / f"p_sheet_{a}.yaml")["items"] for a in ANNOTATORS]
    res = {}
    for dim in ("correcao_ptpt", "naturalidade", "adequacao"):
        xs = [sheets[0][k][dim] for k in sorted(sheets[0])]
        ys = [sheets[1][k][dim] for k in sorted(sheets[0])]
        res[dim] = {"weighted_kappa": round(float(cohen_kappa_score(xs, ys, weights="linear")), 4),
                    "divergences_ge2": [k for k, x, y in zip(sorted(sheets[0]), xs, ys) if abs(x - y) >= 2]}
    (Path(run_dir) / "p_agreement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("--annotator", required=True)
    sub.add_parser("agreement")
    sub.add_parser("adjudication")
    sub.add_parser("build-gt")
    ps = sub.add_parser("p-sheet")
    ps.add_argument("--run-dir", required=True)
    ps.add_argument("--annotator", required=True)
    pa = sub.add_parser("p-agreement")
    pa.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "template":
        print(f"-> {template(a.annotator)}")
    elif a.cmd == "agreement":
        print(json.dumps(agreement(), indent=2, ensure_ascii=False))
    elif a.cmd == "adjudication":
        print(f"-> {adjudication()}")
    elif a.cmd == "build-gt":
        print(f"-> {build_gt()}")
    elif a.cmd == "p-sheet":
        print(f"-> {p_sheet(Path(a.run_dir), a.annotator)}")
    else:
        print(json.dumps(p_agreement(Path(a.run_dir)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
