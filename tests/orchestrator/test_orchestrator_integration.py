"""Orchestrator with the REAL Commercial, Auditor and Operations agents on one MessageBus.

Only the LLM is simulated: a scripted provider returns fixed extractions (no model is loaded, no network).
Prices, totals, the audit and the task plan are all computed by the real code."""
import datetime as dt
import json
from decimal import Decimal as D

from soloops.agents.commercial import CommercialAgent
from soloops.agents.operations import OperationsAgent
from soloops.auditor.agent import AuditorAgent
from soloops.core.bus import MessageBus, read_log
from soloops.core.contracts import Proposal
from soloops.core.messages import MAX_ATTEMPTS
from soloops.llm.base import LLMResult
from soloops.orchestrator import Orchestrator

REF = dt.date(2026, 11, 23)
EMAIL = ("Bom dia, precisava de um sítio na internet com 5 páginas e um formulário de contacto. "
         "Orçamento máximo 1.200 €. Pronto até 15/12/2026.")
SITE = {"descricao": "sítio na internet", "quantidade": 5, "unidade": "páginas"}
FORM = {"descricao": "formulário de contacto", "quantidade": None, "unidade": None}


def extraction(items) -> str:
    return json.dumps({"itens": items, "restricoes": [], "orcamento_valor": 1200, "orcamento_moeda": "EUR",
                       "prazo_texto": "15/12/2026", "prazo_relativo": False, "ambiguo": False,
                       "ambiguidades": []}, ensure_ascii=False)


COMPLETE, MISSING_FORM = extraction([SITE, FORM]), extraction([SITE])


class SequenceProvider:
    """Stands in for the LLM: returns the scripted texts in order (the last one repeats)."""
    name = "fake"

    def __init__(self, *texts):
        self.texts, self.requests = list(texts), []

    def generate(self, req):
        self.requests.append(req)
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return [LLMResult(provider="fake", model_expected="fake", model_reported="fake", status="ok",
                          ts_start="t0", ts_end="t1", total_s=0.1, text=text)]


class SpyOperations(OperationsAgent):
    def __init__(self, bus):
        super().__init__(bus)
        self.seen = []

    def step(self):
        if self.bus.pending(self.name):
            self.seen.append(self.bus._queues[self.name][0])
        return super().step()


def build(tmp_path, *texts):
    bus = MessageBus(tmp_path / "bus.jsonl")
    provider = SequenceProvider(*texts)
    ops = SpyOperations(bus)
    return Orchestrator(bus, CommercialAgent(bus, provider), AuditorAgent(bus), ops), provider, ops, bus


def test_real_agents_end_to_end_approval(tmp_path):
    orch, provider, ops, bus = build(tmp_path, COMPLETE)
    r = orch.run(EMAIL, REF, case_id="CASE-INT-1")
    assert (r.status, r.reason, r.attempts) == ("completed", "approved", 1), r.verdict
    assert [ln.service_id for ln in r.proposal.lines] == ["WEB-PAG", "WEB-FORM"] and r.proposal.total == D("1050.00")
    assert r.verdict.rules_fired == ["POLICY-P5"]
    assert [(t.service_id, t.estimated_hours) for t in r.task_plan.tasks] == [("WEB-PAG", D(30)), ("WEB-FORM", D(4))]
    assert len(provider.requests) == 1 and len(ops.seen) == 1
    assert [m.performative for m in read_log(bus.log_path)] == [
        "request", "request", "inform", "request", "agree", "request", "inform", "inform"]


def test_real_agents_return_then_approval(tmp_path):
    """The extraction forgets the contact form: the real Auditor returns it (R-COM-02), the Commercial corrects
    the proposal from the findings (no second LLM call), and the corrected proposal is approved."""
    orch, provider, ops, bus = build(tmp_path, MISSING_FORM)
    r = orch.run(EMAIL, REF, case_id="CASE-INT-2")
    assert (r.status, r.reason, r.attempts) == ("completed", "approved", 2)
    assert [req.meta["attempt"] for req in provider.requests] == [1]          # the correction does not use the LLM
    refusals = [m for m in read_log(bus.log_path) if m.performative == "refuse"]
    assert len(refusals) == 1 and refusals[0].content.decision == "return"
    assert "R-COM-02" in refusals[0].content.rules_fired
    (seen,) = ops.seen
    assert [ln["service_id"] for ln in seen.content.data["proposal"]["lines"]] == ["WEB-PAG", "WEB-FORM"]
    assert r.proposal.total == D("1050.00")
    assert [(t.service_id, t.estimated_hours) for t in r.task_plan.tasks] == [("WEB-PAG", D(30)), ("WEB-FORM", D(4))]


def test_real_agents_wrong_quantity_and_deadline_corrected_then_approved(tmp_path):
    misread = json.dumps({"itens": [{**SITE, "quantidade": 4}, FORM], "restricoes": [], "orcamento_valor": 1000,
                          "orcamento_moeda": "EUR", "prazo_texto": "20/12/2026", "prazo_relativo": False,
                          "ambiguo": False, "ambiguidades": []})
    orch, provider, ops, _ = build(tmp_path, misread)
    r = orch.run(EMAIL, REF)
    assert (r.status, r.attempts, len(provider.requests)) == ("completed", 2, 1)
    assert (r.proposal.lines[0].quantity, r.proposal.client_budget, r.proposal.deadline) == (
        D(5), D("1200.00"), dt.date(2026, 12, 15))
    assert len(ops.seen) == 1


def test_real_agents_persistent_error_escalates_after_three_attempts(tmp_path):
    """Total above the client's budget: the Commercial may not drop a requested service nor change a price, so
    the problem persists; the Auditor returns it twice and escalates at the attempt limit (P4)."""
    email = EMAIL.replace("1.200 €", "800 €")
    orch, provider, ops, bus = build(tmp_path, COMPLETE.replace("1200", "800"))
    r = orch.run(email, REF, case_id="CASE-INT-3")
    assert (r.status, r.attempts) == ("escalated", MAX_ATTEMPTS)
    assert r.reason == "auditor_escalate" and r.verdict.rules_fired == ["R-COM-04", "POLICY-P4"]
    assert len(provider.requests) == 1 and ops.seen == []
    log = read_log(bus.log_path)
    assert [m.content.decision for m in log if m.performative == "refuse"] == ["return", "return", "escalate"]
    assert log[-1].receiver == "human" and log[-1].performative == "request"
    assert {m.conversation_id for m in log} == {"CASE-INT-3"}


def test_real_agents_unresolvable_correction_escalates_without_guessing(tmp_path):
    """The email never says how many pages: the correction declares it instead of inventing a number."""
    email = "Quero um sítio na internet e um formulário de contacto."
    only_form = json.dumps({"itens": [FORM], "restricoes": [], "orcamento_valor": None, "orcamento_moeda": None,
                            "prazo_texto": None, "prazo_relativo": False, "ambiguo": False, "ambiguidades": []})
    orch, _, ops, _ = build(tmp_path, only_form)
    r = orch.run(email, REF)
    assert (r.status, r.reason, r.attempts) == ("escalated", "auditor_escalate", 2)
    assert r.verdict.rules_fired[-1] == "POLICY-P2" and ops.seen == []
    assert [ln.service_id for ln in r.proposal.lines] == ["WEB-FORM"]
    assert any("paginas" in a for a in r.proposal.ambiguities)


def test_real_agents_ambiguity_escalates_immediately(tmp_path):
    ambiguous = json.dumps({"itens": [SITE, FORM], "restricoes": [], "orcamento_valor": 1200,
                            "orcamento_moeda": "EUR", "prazo_texto": "15/12/2026", "prazo_relativo": False,
                            "ambiguo": True, "ambiguidades": ["Não é claro se o cliente quer alojamento."]},
                           ensure_ascii=False)
    orch, provider, ops, _ = build(tmp_path, ambiguous)
    r = orch.run(EMAIL, REF)
    assert (r.status, r.reason, r.attempts) == ("escalated", "auditor_escalate", 1)
    assert r.verdict.rules_fired[-1] == "POLICY-P2" and ops.seen == []


def test_real_commercial_invalid_llm_output_fails_the_case(tmp_path):
    orch, _, ops, _ = build(tmp_path, "isto não é JSON")
    r = orch.run(EMAIL, REF)
    assert (r.status, r.reason, r.failed_agent) == ("failed", "agent_error", "commercial")
    assert r.error.error_type == "invalid_json" and ops.seen == []


def test_correction_feedback_is_a_valid_percept_for_the_real_commercial(tmp_path):
    """The extra `correction` key does not break the real agent's perception (it reads only `email`)."""
    orch, provider, _, bus = build(tmp_path, MISSING_FORM, COMPLETE)
    orch.run(EMAIL, REF)
    second = [m for m in read_log(bus.log_path) if m.receiver == "commercial"][1]
    assert set(second.content.data) == {"email", "correction"}
    assert Proposal.model_validate(second.content.data["correction"]["previous_proposal"]).lines[0].service_id == "WEB-PAG"
