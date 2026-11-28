"""AT-09: agreement metrics, adjudication lists all and only divergences, GT needs recorded decisions."""
import pytest
import yaml

from experiments.m import annotate


def _write(d, name, cases):
    (d / "annotations" / f"{name}.yaml").write_text(yaml.safe_dump({"cases": cases}, allow_unicode=True),
                                                    encoding="utf-8")


def _cases(d, override=None):
    from experiments.m.common import load_cases
    base = {}
    for c in load_cases(d, blocks=("E", "I", "S")):
        base[c["id"]] = annotate._blank(c["block"])
        if c["block"] == "S":
            base[c["id"]].update(rotulo="correct")
        else:
            base[c["id"]].update(prazo_relativo=False, ambiguo=False)
    for cid, upd in (override or {}).items():
        base[cid] = {**base[cid], **upd}
    return base


def test_template_refuses_overwrite(data_copy):
    annotate.template("goncalo", data_copy)
    with pytest.raises(SystemExit):
        annotate.template("goncalo", data_copy)


def test_agreement_adjudication_and_gt(data_copy):
    _write(data_copy, "goncalo", _cases(data_copy, {"M-E01": {"ambiguo": True}, "M-S01": {"rotulo": "wrong_service"}}))
    _write(data_copy, "artiom", _cases(data_copy))
    res = annotate.agreement(data_copy)
    n_ei = res["fields"]["ambiguo"]["n"]
    assert res["fields"]["ambiguo"]["exact_agreement"] == round((n_ei - 1) / n_ei, 4)
    assert "cohen_kappa" in res["fields"]["rotulo"]
    annotate.adjudication(data_copy)
    entries = yaml.safe_load((data_copy / "annotations" / "adjudication.yaml").read_text(encoding="utf-8"))["entries"]
    assert {(e["item_id"], e["campo"]) for e in entries} == {("M-E01", "ambiguo"), ("M-S01", "rotulo")}
    with pytest.raises(SystemExit):
        annotate.build_gt(data_copy)               # decisions not recorded yet
    for e in entries:
        e.update(valor_final=False if e["campo"] == "ambiguo" else None, data="2026-11-23",
                 justificacao="consenso", regra_do_guia="§1", gt_uncertain=e["campo"] == "rotulo")
    (data_copy / "annotations" / "adjudication.yaml").write_text(yaml.safe_dump({"entries": entries}), encoding="utf-8")
    annotate.build_gt(data_copy)
    gt = yaml.safe_load((data_copy / "ground_truth.yaml").read_text(encoding="utf-8"))["cases"]
    assert gt["M-E01"]["ambiguo"] is False and gt["M-S01"]["gt_uncertain"] is True
