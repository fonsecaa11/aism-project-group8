"""Commercial agent: extraction -> catalogue -> Decimal pricing -> Proposal, over the MessageBus.

A scripted provider stands in for the LLM (no model is loaded); the real Qwen3-4B test is `slow`."""
import json
from decimal import Decimal

import pytest

from soloops.agents.commercial import CommercialAgent, build_proposal, load_catalog, parse_absolute_date
from soloops.core.bus import MessageBus, read_log
from soloops.core.contracts import ErrorInfo, Percept, Proposal
from soloops.core.messages import ACLMessage
from soloops.llm.base import LLMResult

EMAIL = ("Bom dia, precisava de um sítio na internet com 5 páginas e um formulário de contacto. "
         "Orçamento máximo 1.200 €. Pronto até 15/12/2026.")


def extraction(**over) -> str:
    base = {"itens": [{"descricao": "sítio na internet", "quantidade": 5, "unidade": "páginas"},
                      {"descricao": "formulário de contacto", "quantidade": None, "unidade": None}],
            "restricoes": [], "orcamento_valor": 1200, "orcamento_moeda": "EUR", "prazo_texto": "15/12/2026",
            "prazo_relativo": False, "ambiguo": False, "ambiguidades": []}
    base.update(over)
    return json.dumps(base, ensure_ascii=False)


class ScriptedProvider:
    """Returns a fixed answer; records the requests it received."""
    name = "fake"

    def __init__(self, text: str | None = None, status: str = "ok", error_type: str | None = None,
                 raises: Exception | None = None):
        self.text, self.status, self.error_type, self.raises = text, status, error_type, raises
        self.requests = []

    def generate(self, req):
        self.requests.append(req)
        if self.raises:
            raise self.raises
        return [LLMResult(provider="fake", model_expected="fake", model_reported="fake", status=self.status,
                          error_type=self.error_type, error=self.error_type, ts_start="t0", ts_end="t1",
                          total_s=0.1, text=self.text)]


def run_agent(tmp_path, provider, content=None, performative="request", attempt=1):
    bus = MessageBus(tmp_path / "log.jsonl")
    agent = CommercialAgent(bus, provider)
    req = bus.send(ACLMessage(performative=performative, sender="orchestrator", receiver="commercial",
                              conversation_id="CASE-1:commercial", attempt=attempt,
                              in_reply_to=None if performative == "request" else "m0",
                              content=content if content is not None else Percept(data={"email": EMAIL})))
    reply = agent.step()
    return bus, req, reply


def propose(tmp_path, text):
    _, _, reply = run_agent(tmp_path, ScriptedProvider(text))
    assert reply.performative == "inform" and isinstance(reply.content, Proposal)
    return reply.content


# ------------------------------------------------------------------ valid request and Proposal
def test_valid_request_builds_priced_proposal(tmp_path):
    p = propose(tmp_path, extraction())
    assert [(l.service_id, l.quantity, l.unit_price, l.line_total) for l in p.lines] == [
        ("WEB-PAG", Decimal("5"), Decimal("180.00"), Decimal("900.00")),
        ("WEB-FORM", Decimal("1"), Decimal("150.00"), Decimal("150.00"))]
    assert p.total == Decimal("1050.00") == sum(l.line_total for l in p.lines)
    assert p.client_budget == Decimal("1200.00") and p.currency == "EUR"
    assert str(p.deadline) == "2026-12-15" and p.deadline_source_text == "15/12/2026"
    assert p.ambiguities == [] and len(p.requested_items) == 2


def test_several_services_and_duplicate_mentions_are_not_charged_twice(tmp_path):
    p = propose(tmp_path, extraction(itens=[
        {"descricao": "loja online", "quantidade": 30, "unidade": "produtos"},   # fixed price: qty is not units
        {"descricao": "pagamentos MB Way", "quantidade": None, "unidade": None},
        {"descricao": "2 logótipos", "quantidade": 2, "unidade": None},
        {"descricao": "e-commerce", "quantidade": None, "unidade": None}]))     # same service as "loja online"
    assert [(l.service_id, l.quantity) for l in p.lines] == [
        ("WEB-LOJA", Decimal(1)), ("WEB-PAY", Decimal(1)), ("DES-LOGO", Decimal(2))]
    assert p.total == Decimal("2400.00")


def test_count_of_other_things_does_not_multiply_fixed_price(tmp_path):
    """Regression (real Qwen3-4B output on M-E02): '30 vinhos do Douro' must not sell 30 online shops."""
    p = propose(tmp_path, extraction(itens=[{"descricao": "loja online", "quantidade": 30,
                                             "unidade": "vinhos do Douro"}]))
    assert [(l.service_id, l.quantity) for l in p.lines] == [("WEB-LOJA", Decimal(1))]
    assert p.total == Decimal("1500.00") and p.requested_items[0].quantity == Decimal(30)


def test_catalogue_alias_when_frozen_vocabulary_has_no_match(tmp_path):
    """Regression (real output on M-E01): 'sítio' alone is not in item_synonyms_v1.yaml."""
    p = propose(tmp_path, extraction(itens=[{"descricao": "sítio", "quantidade": 5, "unidade": "páginas"}]))
    assert [(l.service_id, l.line_total) for l in p.lines] == [("WEB-PAG", Decimal("900.00"))]


def test_llm_prices_and_totals_are_ignored(tmp_path):
    """Even if the LLM output carried prices, the schema forbids them: nothing priced comes from the LLM."""
    _, _, reply = run_agent(tmp_path, ScriptedProvider(extraction(total=1.0)))
    assert reply.performative == "not-understood" and reply.content.error_type == "schema_invalid"


def test_prompt_uses_extract_v1_with_untrusted_email_and_grammar(tmp_path):
    prov = ScriptedProvider(extraction())
    run_agent(tmp_path, prov)
    req = prov.requests[0]
    assert "prompt_version=extract_v1" in req.prompt and "sítio na internet" in req.prompt
    assert f"DADOS-{req.nonce}" in req.prompt and req.use_grammar and req.temperature == 0
    assert "preco" not in json.dumps(req.response_schema)


# ------------------------------------------------------------------ incomplete / ambiguous requests
def test_unknown_service_is_kept_as_ambiguity_without_a_line(tmp_path):
    p = propose(tmp_path, extraction(itens=[{"descricao": "aplicação móvel", "quantidade": None, "unidade": None},
                                           {"descricao": "jardinagem", "quantidade": None, "unidade": None}]))
    assert p.lines == [] and p.total == Decimal("0.00")
    assert len(p.ambiguities) == 2 and "aplicação móvel" in p.ambiguities[0]
    assert [i.description for i in p.requested_items] == ["aplicação móvel", "jardinagem"]


@pytest.mark.parametrize("qty", [0, -3])
def test_invalid_quantity_is_not_priced(tmp_path, qty):
    p = propose(tmp_path, extraction(itens=[{"descricao": "site", "quantidade": qty, "unidade": "páginas"}]))
    assert p.lines == [] and p.requested_items[0].quantity is None
    assert any("Quantidade inválida" in a for a in p.ambiguities)


def test_per_unit_service_without_quantity_is_not_guessed(tmp_path):
    p = propose(tmp_path, extraction(itens=[{"descricao": "site", "quantidade": None, "unidade": None}]))
    assert p.lines == [] and any("não indicada" in a for a in p.ambiguities)


def test_incomplete_request_keeps_llm_ambiguities(tmp_path):
    p = propose(tmp_path, extraction(itens=[], orcamento_valor=None, orcamento_moeda=None, prazo_texto=None,
                                     ambiguo=True, ambiguidades=["Que tipo de presença online pretende?"]))
    assert p.lines == [] and p.ambiguities == ["Que tipo de presença online pretende?"]
    assert p.client_budget is None and p.deadline is None


def test_missing_budget_is_none_not_invented(tmp_path):
    p = propose(tmp_path, extraction(orcamento_valor=None, orcamento_moeda=None))
    assert p.client_budget is None and p.total == Decimal("1050.00") and p.ambiguities == []


def test_budget_in_other_currency_is_not_converted(tmp_path):
    p = propose(tmp_path, extraction(orcamento_valor=5000, orcamento_moeda="BRL"))
    assert p.client_budget is None and any("BRL" in a for a in p.ambiguities)


def test_relative_deadline_is_preserved_as_ambiguity(tmp_path):
    p = propose(tmp_path, extraction(prazo_texto="para a próxima semana", prazo_relativo=True))
    assert p.deadline is None and p.deadline_source_text == "para a próxima semana"
    assert any("próxima semana" in a for a in p.ambiguities)


def test_constraints_are_carried_to_the_proposal(tmp_path):
    p = propose(tmp_path, extraction(restricoes=["sem formulário de contacto"]))
    assert p.constraints == ["sem formulário de contacto"]


@pytest.mark.parametrize("text,expected", [("15/12/2026", "2026-12-15"), ("até 4.5.2027", "2027-05-04"),
                                           ("até 3 de março de 2027", "2027-03-03"), ("31/02/2027", None),
                                           ("fim do mês", None), ("15/12", None)])
def test_absolute_date_parser(text, expected):
    d = parse_absolute_date(text)
    assert (str(d) if d else None) == expected


# ------------------------------------------------------------------ errors
@pytest.mark.parametrize("text,etype", [("isto não é json", "invalid_json"), ("```json\n{\"itens\": 3}\n```", "schema_invalid"),
                                        ("", "invalid_json")])
def test_invalid_llm_output_is_not_understood(tmp_path, text, etype):
    _, req, reply = run_agent(tmp_path, ScriptedProvider(text))
    assert reply.performative == "not-understood" and reply.content.error_type == etype
    assert reply.in_reply_to == req.message_id


def test_llm_timeout_is_failure(tmp_path):
    _, _, reply = run_agent(tmp_path, ScriptedProvider(None, status="failure", error_type="total_timeout"))
    assert reply.performative == "failure" and reply.content == ErrorInfo(error_type="total_timeout",
                                                                         detail="total_timeout")


def test_provider_exception_is_failure(tmp_path):
    _, _, reply = run_agent(tmp_path, ScriptedProvider(raises=RuntimeError("boom")))
    assert reply.performative == "failure" and reply.content.error_type == "internal_error"


@pytest.mark.parametrize("content", [Percept(data={}), Percept(data={"email": "   "}), Percept(data={"email": 3})])
def test_request_without_email_is_not_understood_and_llm_not_called(tmp_path, content):
    prov = ScriptedProvider(extraction())
    _, _, reply = run_agent(tmp_path, prov, content=content)
    assert reply.performative == "not-understood" and prov.requests == []


def test_unsupported_performative_is_not_understood(tmp_path):
    _, _, reply = run_agent(tmp_path, ScriptedProvider(extraction()), performative="inform")
    assert reply.performative == "not-understood" and "performativa" in reply.content.detail


# ------------------------------------------------------------------ bus communication
def test_reply_goes_back_to_sender_through_the_bus_and_is_logged(tmp_path):
    bus, req, reply = run_agent(tmp_path, ScriptedProvider(extraction()), attempt=2)
    assert (reply.sender, reply.receiver) == ("commercial", "orchestrator")
    assert reply.conversation_id == req.conversation_id and reply.in_reply_to == req.message_id
    assert reply.attempt == 2                        # the agent keeps the attempt; it never retries by itself
    assert bus.receive("orchestrator") == reply and bus.receive("commercial") is None
    assert read_log(tmp_path / "log.jsonl") == [req, reply]


def test_empty_queue_returns_none(tmp_path):
    assert CommercialAgent(MessageBus(tmp_path / "log.jsonl"), ScriptedProvider()).step() is None


def test_catalog_prices_are_decimal_and_unique():
    cat = load_catalog()
    assert all(isinstance(s.preco_unitario, Decimal) for s in cat.values())
    assert len({s.service_id for s in cat.values()}) == len(cat)


# ------------------------------------------------------------------ real model (opt-in)
@pytest.mark.slow
def test_real_local_model_on_experiment_m_email(tmp_path):
    from soloops.agents.commercial import local_provider
    _, _, reply = run_agent(tmp_path, local_provider())
    assert reply.performative == "inform"
    assert {l.service_id for l in reply.content.lines} <= {"WEB-PAG", "WEB-FORM"}
