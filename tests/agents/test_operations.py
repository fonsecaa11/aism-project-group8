"""Operations agent: deterministic Proposal -> TaskPlan, through the MessageBus. No LLM."""
import ast
import datetime as dt
from decimal import Decimal as D
from pathlib import Path

import pytest
from pydantic import ValidationError

from soloops.agents.operations import (OWNER_REASON, OperationsAgent, OperationsError, build_task_plan,
                                       load_ops_catalog, plan_request)
from soloops.core.bus import MessageBus, read_log
from soloops.core.contracts import (AuditVerdict, ErrorInfo, Finding, Percept, Proposal, ProposalLine, Task,
                                    TaskPlan)
from soloops.core.messages import ACLMessage

CAT = load_ops_catalog()
APPROVE = AuditVerdict(decision="approve", rules_fired=["POLICY-P5"])
SRC = Path(__file__).resolve().parents[2] / "src/soloops/agents/operations.py"


def line(sid, qty, desc=None):
    return ProposalLine(service_id=sid, description=desc or f"Serviço {sid}", quantity=D(qty),
                        unit_price=D("100.00"), line_total=(D(qty) * D("100.00")).quantize(D("0.01")))


def proposal(lines=None):
    lines = [line("WEB-PAG", 5, "Sítio na internet (por página)"), line("WEB-FORM", 1)] if lines is None else lines
    return Proposal(client_id=None, requested_items=[], lines=lines,
                    total=sum((ln.line_total for ln in lines), D("0.00")), client_budget=None,
                    deadline=None, deadline_source_text=None, ambiguities=[])


def raw_request(data, sender="orchestrator", performative="request", content=None):
    return ACLMessage(performative=performative, sender=sender, receiver="operations", conversation_id="C1:ops",
                      in_reply_to=None if performative == "request" else "x",
                      content=content if content is not None else Percept(data=data))


@pytest.fixture
def setup(tmp_path):
    bus = MessageBus(tmp_path / "bus.jsonl")
    return bus, OperationsAgent(bus)


def run(setup, p=None, verdict=APPROVE, msg=None):
    bus, agent = setup
    bus.send(msg or plan_request(p if p is not None else proposal(), verdict, conversation_id="C1:ops"))
    return agent.step()


# ------------------------------------------------------------------ happy path
def test_approved_proposal_produces_valid_task_plan(setup):
    reply = run(setup)
    assert reply.performative == "inform" and reply.sender == "operations" and reply.receiver == "orchestrator"
    assert isinstance(reply.content, TaskPlan)
    assert TaskPlan.model_validate(reply.content.model_dump()) == reply.content


def test_multiple_services_one_task_each_in_order(setup):
    p = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1), line("DES-LOGO", 1), line("WEB-SEO", 1)])
    tasks = run(setup, p).content.tasks
    assert [t.service_id for t in tasks] == ["WEB-PAG", "WEB-FORM", "DES-LOGO", "WEB-SEO"]
    assert [t.task_id for t in tasks] == ["T-01", "T-02", "T-03", "T-04"]


def test_quantity_above_one_multiplies_standard_hours(setup):
    t = run(setup, proposal([line("WEB-PAG", 5)])).content.tasks[0]
    assert t.estimated_hours == D("30")            # 6 h x 5 pages


def test_hours_calculation_exact_with_decimals(setup):
    p = proposal([line("FOT-PROD", 7), line("WEB-ALOJ", 12), line("WEB-LOJA", 1), line("MKT-NEWS", "2")])
    hours = [t.estimated_hours for t in run(setup, p).content.tasks]
    assert hours == [D("3.5"), D("6.0"), D("45"), D("6")]


def test_prices_never_influence_hours():
    p = proposal([ProposalLine(service_id="WEB-FORM", description="x", quantity=D("1"), unit_price=D("9999.00"),
                               line_total=D("9999.00"))])
    assert build_task_plan(p, CAT).tasks[0].estimated_hours == D("4")


def test_description_preserved_as_title(setup):
    t = run(setup, proposal([line("WEB-PAG", 3, "Sítio na internet (por página)")])).content.tasks[0]
    assert t.title == "Sítio na internet (por página)"


# ------------------------------------------------------------------ owner / dates
def test_owner_none_with_reason_and_no_invented_dates(setup):
    for t in run(setup).content.tasks:
        assert t.owner is None and t.owner_unknown_reason == OWNER_REASON
        assert t.start is None and t.due is None and t.depends_on == []


# ------------------------------------------------------------------ rejections and errors
@pytest.mark.parametrize("decision", ["return", "escalate"])
def test_non_approved_proposal_is_refused(setup, decision):
    f = Finding(rule_id="R-COM-01", layer="deterministic", category="calc_error", json_path="$.total",
                severity="blocking", message="x")
    reply = run(setup, verdict=AuditVerdict(decision=decision, findings=[f]))
    assert reply.performative == "refuse" and isinstance(reply.content, Percept)
    assert reply.content.data["reason"] == "proposal_not_approved" and reply.content.data["decision"] == decision


def test_unknown_service_is_failure(setup):
    reply = run(setup, proposal([line("WEB-PAG", 1), line("XXX-FAKE", 1)]))
    assert reply.performative == "failure" and isinstance(reply.content, ErrorInfo)
    assert "XXX-FAKE" in reply.content.detail


def test_empty_plan_proposal_is_failure(setup):
    reply = run(setup, proposal([]))
    assert reply.performative == "failure" and "não tem linhas" in reply.content.detail


def test_build_task_plan_raises_on_empty_and_unknown():
    with pytest.raises(OperationsError):
        build_task_plan(proposal([]), CAT)
    with pytest.raises(OperationsError):
        build_task_plan(proposal([line("NOPE", 1)]), CAT)


def test_incomplete_proposal_is_not_understood(setup):
    raw = proposal().model_dump(mode="json")
    del raw["lines"]
    reply = run(setup, msg=raw_request({"proposal": raw, "audit_verdict": APPROVE.model_dump(mode="json")}))
    assert reply.performative == "not-understood" and reply.content.error_type == "schema_invalid"


def test_missing_percept_keys_is_not_understood(setup):
    reply = run(setup, msg=raw_request({"proposal": {}}))
    assert reply.performative == "not-understood" and "audit_verdict" in reply.content.detail


def test_invalid_verdict_is_not_understood(setup):
    data = {"proposal": proposal().model_dump(mode="json"),
            "audit_verdict": {"kind": "audit_verdict", "decision": "maybe"}}
    assert run(setup, msg=raw_request(data)).performative == "not-understood"


def test_request_without_percept_is_not_understood(setup):
    assert run(setup, msg=raw_request(None, content=proposal())).performative == "not-understood"


def test_only_orchestrator_may_request(setup):
    reply = run(setup, msg=raw_request({}, sender="commercial"))
    assert reply.performative == "not-understood" and reply.receiver == "commercial"


def test_non_request_performative_is_not_understood(setup):
    assert run(setup, msg=raw_request({}, performative="inform")).performative == "not-understood"


def test_contract_rejects_ownerless_task_without_reason():
    with pytest.raises(ValidationError):
        Task(task_id="T-01", service_id="WEB-FORM", title="x", estimated_hours=D("1"), owner=None)


# ------------------------------------------------------------------ bus
def test_bus_roundtrip_threading_and_log(setup, tmp_path):
    bus, agent = setup
    req = bus.send(plan_request(proposal(), APPROVE, conversation_id="C9:ops", attempt=2))
    assert bus.pending("operations") == 1
    reply = agent.step()
    assert bus.pending("operations") == 0
    assert reply.in_reply_to == req.message_id and reply.conversation_id == "C9:ops" and reply.attempt == 2
    assert bus.receive("orchestrator") == reply
    log = read_log(tmp_path / "bus.jsonl")
    assert [m.performative for m in log] == ["request", "inform"]
    assert log[1].content.tasks[0].estimated_hours == D("30")


def test_step_on_empty_queue_returns_none(setup):
    assert setup[1].step() is None


def test_end_to_end_with_auditor(setup):
    from soloops.auditor.agent import AuditorAgent, audit_request
    bus, ops = setup
    p = proposal([ProposalLine(service_id="WEB-PAG", description="Sítio na internet (por página)", quantity=D("5"),
                               unit_price=D("180.00"), line_total=D("900.00")),
                  ProposalLine(service_id="WEB-FORM", description="Formulário de contacto", quantity=D("1"),
                               unit_price=D("150.00"), line_total=D("150.00"))])
    email = "Precisava de um sítio na internet com 5 páginas e um formulário de contacto."
    bus.send(audit_request(p, email, dt.date(2026, 11, 23), conversation_id="C2:audit"))
    verdict_msg = AuditorAgent(bus).step()
    assert verdict_msg.performative == "agree"
    bus.receive("orchestrator")
    bus.send(plan_request(p, verdict_msg.content, conversation_id="C2:ops"))
    assert ops.step().performative == "inform"


def test_operations_has_no_llm_and_does_not_read_prices():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m.startswith(("soloops.llm", "llama_cpp", "soloops.agents.commercial", "soloops.auditor"))
                   for m in mods)
    assert 'row["preco' not in SRC.read_text(encoding="utf-8")


# ------------------------------------------------------------------ regression: meaning of horas_padrao
# horas_padrao is hours PER PRICED UNIT (the same unit as preco_unitario), for unit-priced AND fixed-price
# services: line_total = quantity x preco_unitario, so the work scales with quantity the same way.
def _csv_rows():
    import csv
    path = Path(__file__).resolve().parents[2] / "data/world/servicos.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


ROWS = _csv_rows()
UNIT_PRICED = [r for r in ROWS if r["unidade_preco"].strip()]
FIXED_PRICE = [r for r in ROWS if not r["unidade_preco"].strip()]


def test_catalogue_has_both_kinds_of_service():
    assert UNIT_PRICED and FIXED_PRICE


def test_catalogue_hours_are_proportional_to_price_per_unit():
    """Evidence that horas_padrao is per priced unit: price/hour is ~constant (20-45 EUR/h) across the catalogue,
    e.g. WEB-PAG 180 EUR/page <-> 6 h, FOT-PROD 15 EUR/photo <-> 0.5 h. A whole-service reading would break it."""
    for r in ROWS:
        rate = D(r["preco_unitario"]) / D(r["horas_padrao"])
        assert D("20") <= rate <= D("45"), (r["service_id"], rate)


@pytest.mark.parametrize("row", UNIT_PRICED, ids=lambda r: r["service_id"])
@pytest.mark.parametrize("qty", ["1", "3", "12"])
def test_unit_priced_service_hours_scale_with_quantity(setup, row, qty):
    t = run(setup, proposal([line(row["service_id"], qty)])).content.tasks[0]
    assert t.estimated_hours == D(row["horas_padrao"]) * D(qty)


@pytest.mark.parametrize("row", FIXED_PRICE, ids=lambda r: r["service_id"])
@pytest.mark.parametrize("qty", ["1", "2"])
def test_fixed_price_service_hours_scale_with_quantity(setup, row, qty):
    t = run(setup, proposal([line(row["service_id"], qty)])).content.tasks[0]
    assert t.estimated_hours == D(row["horas_padrao"]) * D(qty)


def test_named_examples_fixed_vs_unit():
    plan = build_task_plan(proposal([line("WEB-LOJA", 1), line("DES-LOGO", 2), line("WEB-PAG", 5),
                                     line("WEB-MAN", 12), line("FOT-PROD", 40)]), CAT)
    assert [t.estimated_hours for t in plan.tasks] == [D("45"), D("20"), D("30"), D("24"), D("20.0")]
