"""Orchestrator with simulated agents: every protocol path, without any LLM or real agent logic.

A FakeAgent reads its queue on the real MessageBus and answers from a script, so the tests exercise the real
bus, the real log and the real ACL validation; only the agents' decisions are scripted."""
import datetime as dt
from decimal import Decimal as D

import pytest

from soloops.core.bus import BusError, MessageBus, read_log
from soloops.core.contracts import (AuditVerdict, ErrorInfo, Finding, Percept, Proposal, ProposalLine, Task,
                                    TaskPlan)
from soloops.core.messages import MAX_ATTEMPTS, ACLMessage
from soloops.orchestrator import Orchestrator, initial_request

REF = dt.date(2026, 11, 23)
EMAIL = "Bom dia, precisava de um sítio com 5 páginas e um formulário de contacto. Orçamento máximo 1.200 €."
CASE = "CASE-T1"


# ------------------------------------------------------------------ builders
def proposal(n_pages=5) -> Proposal:
    lines = [ProposalLine(service_id="WEB-PAG", description="Sítio na internet (por página)", quantity=D(n_pages),
                          unit_price=D("180.00"), line_total=D(n_pages) * D("180.00")),
             ProposalLine(service_id="WEB-FORM", description="Formulário de contacto", quantity=D(1),
                          unit_price=D("150.00"), line_total=D("150.00"))]
    return Proposal(client_id=None, requested_items=[], lines=lines, total=sum(ln.line_total for ln in lines),
                    client_budget=D("1200.00"), deadline=None, deadline_source_text=None, ambiguities=[])


FINDING = Finding(rule_id="R-COM-02", layer="deterministic", category="semantic_missing_item", json_path="$.lines",
                  severity="fixable", message="Serviço pedido sem linha na proposta.")
APPROVE = AuditVerdict(decision="approve", rules_fired=["POLICY-P5"])
RETURN = AuditVerdict(decision="return", findings=[FINDING], rules_fired=["R-COM-02", "POLICY-P3"])
ESCALATE = AuditVerdict(decision="escalate", findings=[FINDING.model_copy(update={"severity": "needs_human"})],
                        rules_fired=["R-COM-02", "POLICY-P2"])
PLAN = TaskPlan(tasks=[Task(task_id="T-01", service_id="WEB-PAG", title="Sítio", estimated_hours=D(30),
                            owner=None, owner_unknown_reason="sem equipa")])
FAIL = ErrorInfo(error_type="internal_error", detail="boom")
NOT_UNDERSTOOD = ErrorInfo(error_type="schema_invalid", detail="sem email")


def reply(msg: ACLMessage, performative: str, content, **over) -> ACLMessage:
    fields = dict(performative=performative, sender=msg.receiver, receiver=msg.sender,
                  conversation_id=msg.conversation_id, in_reply_to=msg.message_id, attempt=msg.attempt,
                  content=content)
    fields.update(over)
    return ACLMessage(**fields)


class FakeAgent:
    """Answers each request with the next scripted action (the last one repeats forever).

    An action is (performative, content), a callable msg -> (performative, content) | ACLMessage | None,
    an Exception to raise, or None to stay silent."""

    def __init__(self, bus: MessageBus, name: str, *script):
        self.bus, self.name, self.script, self.received = bus, name, list(script), []

    def step(self):
        msg = self.bus.receive(self.name)
        if msg is None:
            return None
        self.received.append(msg)
        action = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(action, Exception):
            raise action
        if callable(action):
            action = action(msg)
        if action is None:
            return None
        return self.bus.send(action if isinstance(action, ACLMessage) else reply(msg, *action))


def verdict_reply(verdict: AuditVerdict):
    return ("agree" if verdict.decision == "approve" else "refuse", verdict)


class World:
    def __init__(self, tmp_path, commercial=(("inform", proposal()),), auditor=(verdict_reply(APPROVE),),
                 operations=(("inform", PLAN),), bus=None):
        self.bus = bus or MessageBus(tmp_path / "bus.jsonl")
        self.com = FakeAgent(self.bus, "commercial", *commercial)
        self.aud = FakeAgent(self.bus, "auditor", *auditor)
        self.ops = FakeAgent(self.bus, "operations", *operations)
        self.orch = Orchestrator(self.bus, self.com, self.aud, self.ops)

    def run(self, email=EMAIL):
        return self.orch.run(email, REF, case_id=CASE)

    def log(self):
        return read_log(self.bus.log_path)

    def to_human(self):
        return [m for m in self.log() if m.receiver == "human"]


# ------------------------------------------------------------------ 1. approval
def test_full_flow_with_approval(tmp_path):
    w = World(tmp_path)
    r = w.run()
    assert (r.status, r.reason, r.attempts, r.conversation_id) == ("completed", "approved", 1, CASE)
    assert r.task_plan == PLAN and r.proposal == proposal() and r.verdict == APPROVE and r.error is None
    flow = [(m.sender, m.receiver, m.performative) for m in w.log()]
    assert flow == [("human", "orchestrator", "request"),
                    ("orchestrator", "commercial", "request"), ("commercial", "orchestrator", "inform"),
                    ("orchestrator", "auditor", "request"), ("auditor", "orchestrator", "agree"),
                    ("orchestrator", "operations", "request"), ("operations", "orchestrator", "inform"),
                    ("orchestrator", "human", "inform")]
    final = w.log()[-1]
    assert final.content == PLAN and final.in_reply_to == w.log()[0].message_id


def test_commercial_and_auditor_receive_what_they_need(tmp_path):
    w = World(tmp_path)
    w.run()
    (com_req,) = w.com.received
    assert com_req.content.data == {"email": EMAIL} and com_req.attempt == 1 and com_req.in_reply_to is None
    (aud_req,) = w.aud.received
    assert aud_req.content.data["email"] == EMAIL                    # proposal + ORIGINAL evidence
    assert Proposal.model_validate(aud_req.content.data["proposal"]) == proposal()
    assert aud_req.content.data["reference_date"] == REF.isoformat()


# ------------------------------------------------------------------ 2. return, then approval
def test_first_proposal_returned_second_approved(tmp_path):
    w = World(tmp_path, commercial=(("inform", proposal(4)), ("inform", proposal(5))),
              auditor=(verdict_reply(RETURN), verdict_reply(APPROVE)))
    r = w.run()
    assert (r.status, r.reason, r.attempts) == ("completed", "approved", 2)
    assert r.proposal == proposal(5) and r.task_plan == PLAN
    first, second = w.com.received
    assert (first.attempt, second.attempt) == (1, 2)
    assert [m.attempt for m in w.aud.received] == [1, 2]
    correction = second.content.data["correction"]
    assert second.content.data["email"] == EMAIL
    assert correction["previous_attempt"] == 1
    assert Proposal.model_validate(correction["previous_proposal"]) == proposal(4)
    assert [Finding.model_validate(f) for f in correction["findings"]] == RETURN.findings
    assert correction["rules_fired"] == RETURN.rules_fired
    log = {m.message_id: m for m in w.log()}
    assert log[second.in_reply_to].sender == "commercial"            # replies to the proposal being corrected
    assert log[correction["audit_message_id"]].performative == "refuse"
    (ops_req,) = w.ops.received
    assert Proposal.model_validate(ops_req.content.data["proposal"]) == proposal(5)   # the approved one


# ------------------------------------------------------------------ 3. three attempts without approval
def test_three_returns_escalate_to_human(tmp_path):
    w = World(tmp_path, auditor=(verdict_reply(RETURN),))          # never approves, ignores its own P4 row
    r = w.run()
    assert (r.status, r.reason, r.attempts) == ("escalated", "max_attempts", MAX_ATTEMPTS)
    assert r.task_plan is None and r.verdict == RETURN
    assert len(w.com.received) == len(w.aud.received) == MAX_ATTEMPTS
    assert w.ops.received == []
    (esc,) = w.to_human()
    assert esc.performative == "request" and isinstance(esc.content, Percept)
    assert esc.content.data["reason"] == "max_attempts" and esc.content.data["attempts"] == MAX_ATTEMPTS
    assert AuditVerdict.model_validate(esc.content.data["audit_verdict"]) == RETURN


def test_escalation_from_auditor_policy_on_last_attempt(tmp_path):
    """The real policy escalates on attempt 3 (P4): the orchestrator stops there, as `auditor_escalate`."""
    p4 = AuditVerdict(decision="escalate", findings=[FINDING], rules_fired=["R-COM-02", "POLICY-P4"])
    w = World(tmp_path, auditor=(verdict_reply(RETURN), verdict_reply(RETURN), verdict_reply(p4)))
    r = w.run()
    assert (r.status, r.reason, r.attempts) == ("escalated", "auditor_escalate", 3)
    assert w.ops.received == []


# ------------------------------------------------------------------ 4. immediate escalation
def test_immediate_escalation_by_auditor(tmp_path):
    w = World(tmp_path, auditor=(verdict_reply(ESCALATE),))
    r = w.run()
    assert (r.status, r.reason, r.attempts) == ("escalated", "auditor_escalate", 1)
    assert len(w.com.received) == 1 and w.ops.received == []
    (esc,) = w.to_human()
    assert esc.performative == "request" and esc.reply_with == esc.message_id
    assert esc.content.data["reason"] == "auditor_escalate"
    assert AuditVerdict.model_validate(esc.content.data["audit_verdict"]) == ESCALATE
    assert Proposal.model_validate(esc.content.data["proposal"]) == proposal()
    assert esc.content.data["email"] == EMAIL


# ------------------------------------------------------------------ 5-7. agent errors
def assert_failed(w, r, reason, agent):
    assert (r.status, r.reason, r.failed_agent) == ("failed", reason, agent)
    assert r.task_plan is None and isinstance(r.error, ErrorInfo)
    (fail,) = w.to_human()
    assert fail.performative == "failure" and fail.content == r.error
    assert w.ops.received == [] or agent == "operations"


@pytest.mark.parametrize("action", [("failure", FAIL), ("not-understood", NOT_UNDERSTOOD)])
def test_commercial_failure(tmp_path, action):
    w = World(tmp_path, commercial=(action,))
    r = w.run()
    assert_failed(w, r, "agent_error", "commercial")
    assert r.error == action[1] and r.attempts == 1
    assert w.aud.received == []


def test_commercial_crash_is_agent_error(tmp_path):
    w = World(tmp_path, commercial=(RuntimeError("model exploded"),))
    r = w.run()
    assert_failed(w, r, "agent_error", "commercial")
    assert "model exploded" in r.detail and w.aud.received == []


@pytest.mark.parametrize("action", [("failure", FAIL), ("not-understood", NOT_UNDERSTOOD)])
def test_auditor_failure(tmp_path, action):
    w = World(tmp_path, auditor=(action,))
    r = w.run()
    assert_failed(w, r, "agent_error", "auditor")
    assert r.error == action[1] and r.proposal == proposal() and r.verdict is None


def test_auditor_crash_is_agent_error(tmp_path):
    w = World(tmp_path, auditor=(ValueError("rule bug"),))
    assert_failed(w, w.run(), "agent_error", "auditor")


@pytest.mark.parametrize("action", [("failure", FAIL), ("not-understood", NOT_UNDERSTOOD),
                                    ("refuse", Percept(data={"reason": "proposal_not_approved"}))])
def test_operations_failure(tmp_path, action):
    w = World(tmp_path, operations=(action,))
    r = w.run()
    assert_failed(w, r, "agent_error", "operations")
    assert r.verdict == APPROVE and len(w.ops.received) == 1
    assert [m.performative for m in w.to_human()] == ["failure"]     # never an `inform(TaskPlan)`


def test_operations_crash_is_agent_error(tmp_path):
    w = World(tmp_path, operations=(KeyError("catalogue"),))
    assert_failed(w, w.run(), "agent_error", "operations")


def test_failure_on_second_attempt_keeps_attempt_count(tmp_path):
    w = World(tmp_path, commercial=(("inform", proposal(4)), ("failure", FAIL)), auditor=(verdict_reply(RETURN),))
    r = w.run()
    assert_failed(w, r, "agent_error", "commercial")
    assert r.attempts == 2 and r.proposal == proposal(4) and r.verdict == RETURN


# ------------------------------------------------------------------ communication errors (distinct class)
def test_silent_agent_is_communication_error(tmp_path):
    w = World(tmp_path, commercial=(None,))
    r = w.run()
    assert_failed(w, r, "communication_error", "commercial")
    assert r.detail == "no reply"


def test_uncorrelated_reply_is_communication_error(tmp_path):
    w = World(tmp_path, commercial=(lambda m: reply(m, "inform", proposal(), in_reply_to="someone-else"),))
    r = w.run()
    assert_failed(w, r, "communication_error", "commercial")
    assert w.aud.received == []


def test_reply_in_another_conversation_is_communication_error(tmp_path):
    w = World(tmp_path, auditor=(lambda m: reply(m, "agree", APPROVE, conversation_id="OTHER"),))
    assert_failed(w, w.run(), "communication_error", "auditor")


@pytest.mark.parametrize("action", [("inform", PLAN), ("agree", APPROVE)])
def test_unexpected_reply_from_commercial_is_protocol_violation(tmp_path, action):
    w = World(tmp_path, commercial=(action,))
    r = w.run()
    assert_failed(w, r, "communication_error", "commercial")
    assert "protocol violation" in r.detail


class FlakyBus(MessageBus):
    """Rejects the first send that matches `when` (simulates a log write failure)."""

    def __init__(self, path, when):
        super().__init__(path)
        self.when, self.tripped = when, False

    def send(self, message):
        if not self.tripped and self.when(message):
            self.tripped = True
            raise BusError("disk full")
        return super().send(message)


def test_bus_rejecting_a_request_is_communication_error(tmp_path):
    bus = FlakyBus(tmp_path / "bus.jsonl", lambda m: m.receiver == "auditor")
    w = World(tmp_path, bus=bus)
    r = w.run()
    assert_failed(w, r, "communication_error", "auditor")
    assert "disk full" in r.detail and w.aud.received == []


def test_bus_rejecting_an_agent_reply_is_communication_error(tmp_path):
    bus = FlakyBus(tmp_path / "bus.jsonl", lambda m: m.sender == "operations")
    w = World(tmp_path, bus=bus)
    assert_failed(w, w.run(), "communication_error", "operations")


def test_outcome_that_cannot_be_logged_is_not_delivered(tmp_path):
    bus = FlakyBus(tmp_path / "bus.jsonl", lambda m: m.receiver == "human")
    w = World(tmp_path, bus=bus)
    r = w.run()
    assert (r.status, r.reason, r.failed_agent) == ("failed", "communication_error", "orchestrator")
    assert r.task_plan is None and w.to_human() == []


def test_errors_returns_and_escalations_are_distinguishable(tmp_path):
    outcomes = {
        "approve": World(tmp_path / "a").run(),
        "return": World(tmp_path / "b", auditor=(verdict_reply(RETURN),)).run(),
        "escalate": World(tmp_path / "c", auditor=(verdict_reply(ESCALATE),)).run(),
        "agent": World(tmp_path / "d", commercial=(("failure", FAIL),)).run(),
        "comm": World(tmp_path / "e", commercial=(None,)).run(),
    }
    assert {k: (r.status, r.reason) for k, r in outcomes.items()} == {
        "approve": ("completed", "approved"), "return": ("escalated", "max_attempts"),
        "escalate": ("escalated", "auditor_escalate"), "agent": ("failed", "agent_error"),
        "comm": ("failed", "communication_error")}


# ------------------------------------------------------------------ 8. Operations never sees unapproved proposals
@pytest.mark.parametrize("auditor", [
    (verdict_reply(RETURN),),                                    # always returned -> max_attempts
    (verdict_reply(ESCALATE),),                                  # escalated
    (("agree", RETURN),),                                        # inconsistent: agree but decision return
    (("agree", ESCALATE),),                                      # inconsistent: agree but decision escalate
    (("refuse", APPROVE),),                                      # inconsistent: refuse but decision approve
    (("inform", APPROVE),),                                      # wrong performative
    (("failure", FAIL),),
    (None,),                                                     # silent auditor
])
def test_operations_never_receives_unapproved_proposals(tmp_path, auditor):
    w = World(tmp_path, auditor=auditor)
    r = w.run()
    assert r.status != "completed" and r.task_plan is None
    assert w.ops.received == []
    assert not any(m.receiver == "operations" for m in w.log())


def test_operations_receives_exactly_the_audited_proposal_with_its_approval(tmp_path):
    w = World(tmp_path, commercial=(("inform", proposal(3)), ("inform", proposal(5))),
              auditor=(verdict_reply(RETURN), verdict_reply(APPROVE)))
    w.run()
    (ops_req,) = w.ops.received
    audited = Proposal.model_validate(w.aud.received[-1].content.data["proposal"])
    assert Proposal.model_validate(ops_req.content.data["proposal"]) == audited == proposal(5)
    assert AuditVerdict.model_validate(ops_req.content.data["audit_verdict"]).decision == "approve"
    approval = {m.message_id: m for m in w.log()}[ops_req.in_reply_to]
    assert approval.performative == "agree" and approval.sender == "auditor"


# ------------------------------------------------------------------ 9. log integrity and correlation
@pytest.mark.parametrize("scenario", ["approve", "return_then_approve", "max_attempts", "escalate", "failure"])
def test_log_integrity_and_conversation_correlation(tmp_path, scenario):
    kw = {"approve": {},
          "return_then_approve": dict(auditor=(verdict_reply(RETURN), verdict_reply(APPROVE))),
          "max_attempts": dict(auditor=(verdict_reply(RETURN),)),
          "escalate": dict(auditor=(verdict_reply(ESCALATE),)),
          "failure": dict(operations=(("failure", FAIL),))}[scenario]
    w = World(tmp_path, **kw)
    r = w.run()
    log = w.log()                                       # re-validated from disk: seq contiguous, ids unique
    by_id = {m.message_id: m for m in log}
    assert {m.conversation_id for m in log} == {r.conversation_id}
    assert log[0].sender == "human" and log[0].performative == "request"
    for m in log:
        if m.sender in ("orchestrator", "human") and m.performative == "request":
            assert m.reply_with == m.message_id                     # every request can be answered
        if m.in_reply_to is not None:
            assert m.in_reply_to in by_id                           # answers something that is in the log
            assert log.index(by_id[m.in_reply_to]) < log.index(m)   # ...and came before it
        if m.sender in ("commercial", "auditor", "operations"):
            asked = by_id[m.in_reply_to]
            assert asked.receiver == m.sender and asked.sender == "orchestrator"
            assert asked.reply_with == m.in_reply_to and asked.attempt == m.attempt
    terminal = [m for m in log if m.receiver == "human"]
    assert len(terminal) == 1 and terminal[0].in_reply_to == log[0].message_id
    # every agent message is in the log (nothing delivered outside the bus) and every queue is empty
    sent = w.com.received + w.aud.received + w.ops.received
    assert all(m.message_id in by_id for m in sent)
    assert all(w.bus.pending(a) == 0 for a in ("orchestrator", "commercial", "auditor", "operations"))
    # a new bus on the same file sees the same history (the log is the source of truth)
    assert read_log(MessageBus(w.bus.log_path).log_path) == log


def test_two_cases_on_one_bus_stay_separate(tmp_path):
    w = World(tmp_path)
    r1 = w.orch.run(EMAIL, REF, case_id="CASE-A")
    r2 = w.orch.run(EMAIL, REF)
    assert r1.conversation_id == "CASE-A" and r2.conversation_id.startswith("case-")
    assert r1.status == r2.status == "completed"
    convs = [m.conversation_id for m in w.log()]
    assert convs == ["CASE-A"] * 8 + [r2.conversation_id] * 8


# ------------------------------------------------------------------ 10. no infinite loops
def test_correction_loop_is_bounded(tmp_path):
    """Commercial and Auditor would cycle forever; the orchestrator stops after MAX_ATTEMPTS."""
    w = World(tmp_path, auditor=(verdict_reply(RETURN),))
    r = w.run()
    assert r.status == "escalated" and r.attempts == MAX_ATTEMPTS
    assert len(w.com.received) == MAX_ATTEMPTS
    # human request + 3 x (com req, com reply, aud req, aud reply) + escalation
    assert len(w.log()) == 1 + 4 * MAX_ATTEMPTS + 1


def test_attempt_numbers_never_exceed_the_limit(tmp_path):
    w = World(tmp_path, auditor=(verdict_reply(RETURN),))
    w.run()
    assert max(m.attempt for m in w.log()) == MAX_ATTEMPTS


# ------------------------------------------------------------------ initial request
@pytest.mark.parametrize("data", [{"email": "", "reference_date": "2026-11-23"},
                                  {"email": EMAIL}, {"email": EMAIL, "reference_date": "23/11/2026"}])
def test_invalid_initial_request_is_not_understood(tmp_path, data):
    w = World(tmp_path)
    initial = w.bus.send(ACLMessage(message_id="m1", reply_with="m1", performative="request", sender="human",
                                    receiver="orchestrator", conversation_id=CASE, content=Percept(data=data)))
    r = w.orch.handle(w.bus.receive("orchestrator"))
    assert (r.status, r.reason, r.attempts) == ("failed", "invalid_request", 0)
    (answer,) = w.to_human()
    assert answer.performative == "not-understood" and answer.in_reply_to == initial.message_id
    assert w.com.received == []


def test_initial_request_helper():
    m = initial_request(EMAIL, REF, conversation_id=CASE)
    assert (m.sender, m.receiver, m.performative, m.reply_with) == ("human", "orchestrator", "request", m.message_id)
    assert m.content.data == {"email": EMAIL, "reference_date": "2026-11-23"}
