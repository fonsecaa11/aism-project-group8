"""Contracts (§5) and the ACL envelope (§4.2): valid messages, rejected messages, performatives."""
import datetime as dt
from decimal import Decimal

import pytest
from pydantic import ValidationError

from soloops.core.contracts import AuditVerdict, ErrorInfo, Finding, Percept, Proposal, Task, TaskPlan
from soloops.core.messages import MAX_ATTEMPTS, PERFORMATIVES, ACLMessage

from .conftest import make_proposal

FINDING = dict(rule_id="R-COM-02", layer="deterministic", category="calc_error", json_path="$.total",
               severity="fixable", message="O total não é a soma das linhas", evidence={"expected": "1050.00"})


def req(**over):
    base = dict(performative="request", sender="orchestrator", receiver="commercial", conversation_id="CASE-1:commercial")
    base.update(over)
    return ACLMessage(**base)


# ---------------------------------------------------------------- valid messages
def test_valid_request_gets_id_timestamp_and_defaults():
    m = req(content=Percept(data={"email": "Preciso de um site"}))
    assert len(m.message_id) == 32 and m.ontology == "soloops-v1" and m.attempt == 1
    assert m.timestamp.tzinfo is not None


def test_every_performative_is_supported(proposal):
    content = {"request": proposal, "inform": proposal, "agree": AuditVerdict(decision="approve"),
               "refuse": AuditVerdict(decision="return", findings=[Finding(**FINDING)]),
               "failure": ErrorInfo(error_type="total_timeout", detail="300 s"),
               "not-understood": ErrorInfo(error_type="schema_invalid", detail="campo em falta")}
    assert set(content) == set(PERFORMATIVES)
    for perf, c in content.items():
        m = ACLMessage(performative=perf, sender="auditor", receiver="orchestrator", conversation_id="C:g",
                       in_reply_to=None if perf == "request" else "m0", content=c)
        assert m.performative == perf


def test_content_is_rebuilt_from_json_by_kind(proposal):
    for c in (proposal, TaskPlan(tasks=[]), AuditVerdict(decision="approve"), Percept(data={"a": [1, "x"]})):
        m = req(content=c)
        back = ACLMessage.model_validate_json(m.model_dump_json())
        assert type(back.content) is type(c) and back == m


# ---------------------------------------------------------------- rejected messages
@pytest.mark.parametrize("over", [
    {"performative": "propose"},                       # not a supported performative
    {"sender": "hacker"},                              # unknown agent
    {"receiver": "orchestrator"},                      # sender == receiver
    {"conversation_id": ""},
    {"attempt": 0}, {"attempt": MAX_ATTEMPTS + 1},
    {"ontology": "other"},
    {"timestamp": dt.datetime(2026, 11, 23, 12, 0)},   # naive datetime
    {"unexpected": 1},                                 # extra field
    {"content": {"kind": "unknown"}},
])
def test_invalid_envelope_is_rejected(over):
    with pytest.raises(ValidationError):
        req(**over)


def test_reply_requires_in_reply_to(proposal):
    with pytest.raises(ValidationError, match="in_reply_to"):
        ACLMessage(performative="inform", sender="commercial", receiver="orchestrator", conversation_id="C:g",
                   content=proposal)


def test_error_performatives_require_error_info_and_vice_versa(proposal):
    with pytest.raises(ValidationError, match="ErrorInfo"):
        ACLMessage(performative="failure", sender="commercial", receiver="orchestrator", conversation_id="C:g",
                   in_reply_to="m0", content=proposal)
    with pytest.raises(ValidationError, match="ErrorInfo"):
        ACLMessage(performative="inform", sender="commercial", receiver="orchestrator", conversation_id="C:g",
                   in_reply_to="m0", content=ErrorInfo(error_type="invalid_json", detail="x"))


def test_message_is_immutable():
    m = req()
    with pytest.raises(ValidationError):
        m.performative = "inform"


# ---------------------------------------------------------------- domain contracts
def test_money_is_decimal_and_rejects_fractions_of_cent_and_negatives():
    assert isinstance(make_proposal(total="1050.00").total, Decimal)
    for bad in ("10.001", "-1.00"):
        with pytest.raises(ValidationError):
            make_proposal(total=bad)


def test_contract_does_not_enforce_business_rules():
    """A wrong total must reach the Auditor (§6.1), not be rejected as invalid JSON."""
    p = make_proposal(total=Decimal("1250.00"))
    assert p.total != sum(line.line_total for line in p.lines)


def test_decimal_has_no_float_rounding_error():
    a, b = make_proposal(total="0.10").total, make_proposal(total="0.20").total
    assert a + b == Decimal("0.30")


def test_proposal_only_in_euros_and_forbids_extra_fields():
    with pytest.raises(ValidationError):
        make_proposal(currency="BRL")
    with pytest.raises(ValidationError):
        Proposal.model_validate({**make_proposal().model_dump(), "discount": "10"})


def test_task_without_owner_needs_a_reason():
    t = Task(task_id="T1", service_id="WEB-5P", title="Wireframes", estimated_hours="3", owner=None,
             owner_unknown_reason="sem disponibilidade no calendário")
    assert t.owner is None
    with pytest.raises(ValidationError, match="owner_unknown_reason"):
        Task(task_id="T1", service_id="WEB-5P", title="Wireframes", estimated_hours="3", owner=None)
    with pytest.raises(ValidationError):
        Task(task_id="T1", service_id="WEB-5P", title="Wireframes", estimated_hours="0", owner="Ana")


def test_finding_uses_closed_taxonomy_and_json_path():
    assert Finding(**FINDING).category == "calc_error"
    with pytest.raises(ValidationError):
        Finding(**{**FINDING, "category": "something_else"})
    with pytest.raises(ValidationError):
        Finding(**{**FINDING, "json_path": "total"})
    with pytest.raises(ValidationError):
        AuditVerdict(decision="maybe")
