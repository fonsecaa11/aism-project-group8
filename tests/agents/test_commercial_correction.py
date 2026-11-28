"""Commercial agent, correction path (Phase 5.1): previous proposal + Auditor findings -> corrected proposal.

Deterministic: the findings come from the REAL Auditor rules (no LLM anywhere), the correction never calls the
LLM, and every corrected proposal is audited again by the real Auditor."""
import datetime as dt
from decimal import Decimal as D

import pytest

from soloops.agents.commercial import CommercialAgent, load_catalog
from soloops.auditor.policy import decide
from soloops.auditor.rules import audit_proposal
from soloops.auditor.world import load_world
from soloops.core.bus import MessageBus
from soloops.core.contracts import AuditVerdict, ErrorInfo, Finding, Percept, Proposal, ProposalLine, RequestedItem
from soloops.core.messages import ACLMessage

REF = dt.date(2026, 11, 23)
WORLD = load_world()
CAT = {s.service_id: s for s in load_catalog().values()}
EMAIL = ("Bom dia, precisava de um sítio na internet com 5 páginas e um formulário de contacto. "
         "Orçamento máximo 1.200 €. Pronto até 15/12/2026.")


def line(sid, qty, price=None, total=None, desc=None):
    price = CAT[sid].preco_unitario if price is None and sid in CAT else D(price or "100.00")
    total = (D(qty) * price).quantize(D("0.01")) if total is None else D(total)
    return ProposalLine(service_id=sid, description=desc or (CAT[sid].descricao if sid in CAT else sid),
                        quantity=D(qty), unit_price=price, line_total=total)


def proposal(lines, total=None, budget="1200.00", deadline=dt.date(2026, 12, 15), source="15/12/2026",
             ambiguities=(), constraints=(), requested=None, client_id=None):
    total = sum((ln.line_total for ln in lines), D("0.00")) if total is None else D(total)
    requested = [RequestedItem(description="sítio na internet", quantity=D(5), unit="páginas"),
                 RequestedItem(description="formulário de contacto")] if requested is None else requested
    return Proposal(client_id=client_id, requested_items=requested, lines=lines, total=total,
                    client_budget=None if budget is None else D(budget), deadline=deadline,
                    deadline_source_text=source, ambiguities=list(ambiguities), constraints=list(constraints))


def audit(p, email=EMAIL, attempt=1) -> AuditVerdict:
    return decide(audit_proposal(p, email, REF, WORLD), attempt)


class NoLLM:
    """The correction must never reach the LLM: any call is recorded and fails the test."""
    name = "no-llm"

    def __init__(self):
        self.calls = []

    def generate(self, req):
        self.calls.append(req)
        raise AssertionError("the LLM was called during a correction")


def correct(tmp_path, previous: Proposal, findings, email=EMAIL, correction=None):
    bus = MessageBus(tmp_path / "bus.jsonl")
    llm = NoLLM()
    agent = CommercialAgent(bus, llm)
    data = {"email": email, "correction": correction if correction is not None else {
        "previous_attempt": 1, "previous_proposal": previous.model_dump(mode="json"), "audit_message_id": "a1",
        "findings": [f.model_dump(mode="json") for f in findings],
        "rules_fired": list(dict.fromkeys(f.rule_id for f in findings))}}
    req = bus.send(ACLMessage(performative="request", sender="orchestrator", receiver="commercial",
                              conversation_id="CASE-C", attempt=2, content=Percept(data=data)))
    reply = agent.step()
    assert llm.calls == []
    assert reply.in_reply_to == req.message_id and reply.attempt == 2 and reply.conversation_id == "CASE-C"
    return reply


def corrected(tmp_path, previous, email=EMAIL) -> tuple[AuditVerdict, Proposal]:
    """Audit the previous proposal (must be returned), correct it through the bus, return (verdict, new)."""
    v = audit(previous, email)
    assert v.decision == "return", v
    reply = correct(tmp_path, previous, v.findings, email)
    assert reply.performative == "inform" and isinstance(reply.content, Proposal)
    return v, reply.content


def rules(v: AuditVerdict) -> set[tuple[str, str]]:
    return {(f.rule_id, f.category) for f in v.findings}


# ------------------------------------------------------------------ 1. missing service
def test_missing_requested_service_is_added_and_then_approved(tmp_path):
    prev = proposal([line("WEB-PAG", 5)])
    v, new = corrected(tmp_path, prev)
    assert ("R-COM-02", "semantic_missing_item") in rules(v)
    assert [(ln.service_id, ln.quantity, ln.line_total) for ln in new.lines] == [
        ("WEB-PAG", D(5), D("900.00")), ("WEB-FORM", D(1), D("150.00"))]
    assert new.total == D("1050.00") and new.lines[0] == prev.lines[0]
    assert audit(new, attempt=2).decision == "approve"


def test_missing_per_unit_service_takes_the_quantity_from_the_email(tmp_path):
    prev = proposal([line("WEB-FORM", 1)])
    _, new = corrected(tmp_path, prev)
    assert {(ln.service_id, ln.quantity) for ln in new.lines} == {("WEB-FORM", D(1)), ("WEB-PAG", D(5))}
    assert audit(new, attempt=2).decision == "approve"


# ------------------------------------------------------------------ 2. wrong quantity
@pytest.mark.parametrize("email", [EMAIL, EMAIL.replace("5 páginas", "cinco páginas")])
def test_wrong_quantity_is_corrected_from_the_email(tmp_path, email):
    prev = proposal([line("WEB-PAG", 4), line("WEB-FORM", 1)])
    v, new = corrected(tmp_path, prev, email)
    assert ("R-COM-03", "semantic_misread") in rules(v)
    assert (new.lines[0].quantity, new.lines[0].line_total, new.total) == (D(5), D("900.00"), D("1050.00"))
    assert new.lines[1] == prev.lines[1]
    assert audit(new, email, attempt=2).decision == "approve"


# ------------------------------------------------------------------ 3. wrong totals and prices
def test_wrong_total_is_recomputed(tmp_path):
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1)], total="999.00")
    v, new = corrected(tmp_path, prev)
    assert ("R-COM-03", "calc_error") in rules(v)
    assert new.total == D("1050.00") and new.lines == prev.lines
    assert audit(new, attempt=2).decision == "approve"


def test_wrong_unit_price_and_line_total_come_back_from_the_catalogue(tmp_path):
    prev = proposal([line("WEB-PAG", 5, total="850.00"), line("WEB-FORM", 1, price="100.00")], total="950.00")
    _, new = corrected(tmp_path, prev)
    assert [(ln.unit_price, ln.line_total) for ln in new.lines] == [(D("180.00"), D("900.00")),
                                                                    (D("150.00"), D("150.00"))]
    assert new.total == D("1050.00") and audit(new, attempt=2).decision == "approve"


# ------------------------------------------------------------------ 4. valid elements are preserved
def test_valid_elements_of_the_previous_proposal_are_preserved(tmp_path):
    requested = [RequestedItem(description="sítio institucional", quantity=D(5), unit="páginas"),
                 RequestedItem(description="formulário de contacto")]
    prev = proposal([line("WEB-PAG", 4, desc="Sítio institucional (5 páginas)"), line("WEB-FORM", 1)],
                    total="1.00", requested=requested, client_id="CLI-042", constraints=["alojamento em Portugal"])
    _, new = corrected(tmp_path, prev)
    assert new.lines[0].description == "Sítio institucional (5 páginas)"      # only the quantity changed
    assert new.lines[0].quantity == D(5) and new.lines[1] == prev.lines[1]
    keep = ("client_id", "requested_items", "constraints", "client_budget", "deadline", "deadline_source_text",
            "ambiguities", "currency")
    assert {k: getattr(new, k) for k in keep} == {k: getattr(prev, k) for k in keep}


def test_budget_and_deadline_misreads_are_corrected_from_the_email(tmp_path):
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1)], budget="1000.00", deadline=dt.date(2026, 12, 20),
                    source="20/12/2026")
    v, new = corrected(tmp_path, prev)
    assert {("R-COM-04", "semantic_misread"), ("R-COM-05", "invalid_deadline")} <= rules(v)
    assert (new.client_budget, new.deadline) == (D("1200.00"), dt.date(2026, 12, 15))
    assert new.lines == prev.lines and audit(new, attempt=2).decision == "approve"


def test_excluded_service_is_removed(tmp_path):
    email = ("Quero um sítio na internet com 5 páginas, sem formulário de contacto. Orçamento máximo 1.200 €. "
             "Pronto até 15/12/2026.")
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1)])
    v, new = corrected(tmp_path, prev, email)
    assert ("R-COM-02", "semantic_extra_item") in rules(v)
    assert [ln.service_id for ln in new.lines] == ["WEB-PAG"] and new.total == D("900.00")
    assert audit(new, email, attempt=2).decision == "approve"


# ------------------------------------------------------------------ 5. nothing is invented
def forged(sid, excerpt, source="email"):
    return Finding(rule_id="R-COM-02", layer="deterministic", category="semantic_missing_item", json_path="$.lines",
                   severity="fixable", message="forjado",
                   evidence={"service_id": sid, "source": source, "email_excerpt": excerpt})


@pytest.mark.parametrize("finding", [
    forged("WEB-LOJA", "queremos uma loja online"),               # not in the email
    forged("WEB-LOJA", "precisava de um sitio na internet"),      # in the email, but does not name the service
    forged("XYZ-999", "precisava de um sitio na internet"),       # not in the catalogue
    forged("WEB-LOJA", "loja online", source="requested_items"),  # not one of the proposal's requested items
])
def test_findings_not_supported_by_email_or_catalogue_add_nothing(tmp_path, finding):
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1)])
    new = correct(tmp_path, prev, [finding]).content
    assert new == prev


def test_prices_in_the_findings_are_never_used(tmp_path):
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1, price="100.00")])
    v = audit(prev)
    tampered = [f.model_copy(update={"evidence": {**f.evidence, "catalogue_unit_price": "1.00",
                                                  "recomputed_line_total": "1.00"}}) for f in v.findings]
    new = correct(tmp_path, prev, tampered).content
    assert new.lines[1].unit_price == D("150.00")
    assert all(ln.service_id in CAT and ln.unit_price == CAT[ln.service_id].preco_unitario for ln in new.lines)


# ------------------------------------------------------------------ 6. what cannot be resolved is not guessed
def test_quantity_the_email_never_states_is_declared_not_guessed(tmp_path):
    email = "Quero um sítio na internet e um formulário de contacto."
    prev = proposal([line("WEB-FORM", 1)], budget=None, deadline=None, source=None)
    v, new = corrected(tmp_path, prev, email)
    assert ("R-COM-02", "semantic_missing_item") in rules(v)
    assert [ln.service_id for ln in new.lines] == ["WEB-FORM"]              # no page count invented
    assert any("paginas" in a for a in new.ambiguities)
    again = audit(new, email, attempt=2)
    assert again.decision == "escalate" and again.rules_fired[-1] == "POLICY-P2"


def test_budget_exceeded_is_left_for_the_human(tmp_path):
    """Fixing it would mean dropping a requested service or changing a price: the proposal is not touched."""
    email = EMAIL.replace("1.200 €", "800 €")
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1)], budget="800.00")
    v, new = corrected(tmp_path, prev, email)
    assert rules(v) == {("R-COM-04", "budget_exceeded")}
    assert new == prev
    assert audit(new, email, attempt=3).decision == "escalate"            # P4 at the attempt limit


def test_unknown_service_is_removed_and_declared(tmp_path):
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1), line("XYZ-999", 1, price="10.00")])
    v, new = corrected(tmp_path, prev)
    assert ("R-COM-01", "semantic_wrong_service") in rules(v)
    assert [ln.service_id for ln in new.lines] == ["WEB-PAG", "WEB-FORM"]
    assert any("XYZ-999" in a for a in new.ambiguities)
    assert audit(new, attempt=2).decision == "escalate"


def test_finding_without_a_known_fix_is_declared(tmp_path):
    odd = Finding(rule_id="R-XYZ-99", layer="deterministic", category="calc_error", json_path="$", severity="fixable",
                  message="regra desconhecida")
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1)])
    new = correct(tmp_path, prev, [odd]).content
    assert new.lines == prev.lines and new.ambiguities == ["Não foi possível corrigir automaticamente (R-XYZ-99): "
                                                           "regra desconhecida"]


def test_invented_deadline_is_removed_not_replaced(tmp_path):
    email = "Quero um sítio na internet com 5 páginas e um formulário de contacto. Orçamento máximo 1.200 €."
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1)], deadline=dt.date(2026, 12, 31), source=None)
    _, new = corrected(tmp_path, prev, email)
    assert new.deadline is None and audit(new, email, attempt=2).decision == "approve"


# ------------------------------------------------------------------ protocol
@pytest.mark.parametrize("correction", [
    {"findings": []},                                                          # no previous proposal
    {"previous_proposal": {"lines": "x"}, "findings": []},                    # invalid proposal
    {"previous_proposal": None, "findings": None},
    "não é um objeto",
])
def test_invalid_correction_is_not_understood(tmp_path, correction):
    reply = correct(tmp_path, None, [], correction=correction)
    assert reply.performative == "not-understood" and isinstance(reply.content, ErrorInfo)


def test_correction_without_findings_is_not_understood(tmp_path):
    prev = proposal([line("WEB-PAG", 5), line("WEB-FORM", 1)])
    reply = correct(tmp_path, prev, [])
    assert reply.performative == "not-understood" and "sem findings" in reply.content.detail


# ------------------------------------------------------------------ 7. fixed-price counts (Phase 6)
# Limitation of Phase 5.1: a missing fixed-price service was always added with quantity 1 ("dois logótipos" -> 1),
# and the Auditor does not check fixed-price counts, so the wrong proposal was approved. The correction now reads
# the count the email writes right before the service; when the email is not unequivocal it declares it.
FORM_ONLY = [RequestedItem(description="formulário de contacto")]


def form_only(lines=None):
    return proposal(lines or [line("WEB-FORM", 1)], budget=None, deadline=None, source=None, requested=FORM_ONLY)


@pytest.mark.parametrize("email, sid, qty", [
    ("Quero dois logótipos e um formulário de contacto.", "DES-LOGO", 2),
    ("Precisamos de 2 logótipos e de um formulário de contacto.", "DES-LOGO", 2),
    ("Quero um logótipo e um formulário de contacto.", "DES-LOGO", 1),
    ("Quero um novo logótipo e um formulário de contacto.", "DES-LOGO", 1),
    ("Quero logótipo e formulário de contacto.", "DES-LOGO", 1),                 # no count: sold once
    ("Queremos 3 vídeos promocionais e um formulário de contacto.", "VID-PROM", 3),
])
def test_missing_fixed_price_service_takes_the_count_from_the_email(tmp_path, email, sid, qty):
    v, new = corrected(tmp_path, form_only(), email)
    assert ("R-COM-02", "semantic_missing_item") in rules(v)
    added = [ln for ln in new.lines if ln.service_id == sid]
    assert [(ln.quantity, ln.line_total) for ln in added] == [(D(qty), (D(qty) * CAT[sid].preco_unitario))]
    assert new.total == sum((ln.line_total for ln in new.lines), D("0.00"))
    assert audit(new, email, attempt=2).decision == "approve"


@pytest.mark.parametrize("email", [
    "Quero 2 ou 3 logótipos e um formulário de contacto.",                           # a range
    "Já temos 2 logótipos, mas queremos outro logótipo e um formulário de contacto.",  # count of something else
    "Quero dois logótipos e um formulário de contacto. Um logótipo deve ser azul.",   # counts disagree
])
def test_unclear_fixed_price_count_is_declared_not_guessed(tmp_path, email):
    v, new = corrected(tmp_path, form_only(), email)
    assert ("R-COM-02", "semantic_missing_item") in rules(v)
    assert [ln.service_id for ln in new.lines] == ["WEB-FORM"]                       # no count invented
    assert any("Design de logótipo" in a and "número único" in a for a in new.ambiguities)
    again = audit(new, email, attempt=2)
    assert again.decision == "escalate" and again.rules_fired[-1] == "POLICY-P2"


def test_non_integer_fixed_price_quantity_is_read_from_the_email(tmp_path):
    email = "Quero dois logótipos e um formulário de contacto."
    prev = form_only([line("DES-LOGO", "1.5"), line("WEB-FORM", 1)])
    v, new = corrected(tmp_path, prev, email)
    assert ("R-COM-03", "semantic_misread") in rules(v)
    assert (new.lines[0].quantity, new.lines[0].line_total, new.total) == (D(2), D("600.00"), D("750.00"))
    assert audit(new, email, attempt=2).decision == "approve"


def test_non_integer_fixed_price_quantity_without_a_count_is_still_declared(tmp_path):
    email = "Quero logótipo e formulário de contacto."
    prev = form_only([line("DES-LOGO", "1.5"), line("WEB-FORM", 1)])
    _, new = corrected(tmp_path, prev, email)
    assert new.lines[0].quantity == D("1.5") and any("Quantidade inválida" in a for a in new.ambiguities)
