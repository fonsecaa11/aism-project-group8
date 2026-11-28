"""Orchestrator: Commercial -> Auditor -> Operations, sequential, over the MessageBus (docs/PHASE2_3_PROPOSAL.md
§3.1, §4.1-§4.3; docs/PHASE3_AUDITOR.md §2, §4).

One case = one `conversation_id`. Every message, including the orchestrator's decisions, goes through the bus
and is therefore in the append-only log:

    human        -> orchestrator  request(Percept{email, reference_date})          the initial request
    orchestrator -> commercial    request(Percept{email[, correction]})            attempt n (1..MAX_ATTEMPTS)
    commercial   -> orchestrator  inform(Proposal)
    orchestrator -> auditor       request(Percept{email, proposal, reference_date}) same attempt n
    auditor      -> orchestrator  agree(AuditVerdict approve) | refuse(AuditVerdict return/escalate)
      approve  -> orchestrator -> operations  request(Percept{proposal, audit_verdict})
                  operations   -> orchestrator inform(TaskPlan)
                  orchestrator -> human        inform(TaskPlan)                     status "completed"
      return   -> back to the Commercial with the findings (attempt n+1), while n < MAX_ATTEMPTS
      escalate -> orchestrator -> human        request(Percept{reason, findings...})  status "escalated"
    any error  -> orchestrator -> human        failure(ErrorInfo)                     status "failed"

Decisions:
- There is no `escalate` performative: the decision is read from `AuditVerdict.decision`, and `agree` must
  carry `approve` (anything else is a protocol violation, never an approval).
- The Operations agent is only asked for a plan with the exact proposal the Auditor approved, together with
  the approving verdict; a guard refuses to build that request otherwise.
- Liveness: at most MAX_ATTEMPTS proposals per case (a bounded `for`, no `while`). A `return` on the last
  attempt escalates, even if the Auditor's own policy would not (defence in depth).
- Every request has `reply_with == message_id`; a reply must have `in_reply_to == reply_with`, the same
  `conversation_id`, and come from the agent that was asked. Otherwise it is a communication error.
- Error classes are kept apart:
    communication_error  bus rejected a message, no reply, reply not correlated, or reply outside the protocol;
    agent_error          the agent answered `failure` / `not-understood` / an unexpected `refuse`, or crashed;
    return               a normal Auditor decision, handled by the correction loop (not an error);
    escalated            Auditor `escalate`, or MAX_ATTEMPTS reached without approval.
- No technical retries: with temperature 0 and a fixed seed, repeating the same request gives the same
  answer. A failure ends the case and goes to the human (documented limitation).
"""
from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import JsonValue, ValidationError

from soloops.agents.operations import plan_request
from soloops.auditor.agent import audit_request
from soloops.core.bus import BusError, MessageBus
from soloops.core.contracts import AuditVerdict, ErrorInfo, Percept, Proposal, TaskPlan
from soloops.core.messages import MAX_ATTEMPTS, ACLMessage

Status = Literal["completed", "escalated", "failed"]
Reason = Literal["approved", "auditor_escalate", "max_attempts", "agent_error", "communication_error",
                 "invalid_request"]
NAME = "orchestrator"


class Agent(Protocol):
    """What the orchestrator needs from an agent: a name and one perceive-decide-act cycle on the bus."""

    name: str

    def step(self) -> ACLMessage | None: ...


@dataclass(frozen=True)
class OrchestrationResult:
    status: Status
    reason: Reason
    conversation_id: str
    attempts: int                          # proposals requested from the Commercial agent
    task_plan: TaskPlan | None = None      # only when status == "completed"
    proposal: Proposal | None = None       # last proposal received
    verdict: AuditVerdict | None = None    # last verdict received
    error: ErrorInfo | None = None         # only when status == "failed"
    failed_agent: str | None = None
    detail: str = ""


class _Stop(Exception):
    """Ends the case with status "failed" (internal control flow, never leaves the orchestrator)."""

    def __init__(self, reason: Reason, agent: str, detail: str, error: ErrorInfo | None = None):
        super().__init__(detail)
        self.reason, self.agent, self.detail, self.error = reason, agent, detail, error


def initial_request(email: str, reference_date: dt.date, *, conversation_id: str) -> ACLMessage:
    """The case as it enters the system: a `request` from the human to the orchestrator."""
    mid = uuid.uuid4().hex
    return ACLMessage(message_id=mid, reply_with=mid, performative="request", sender="human", receiver=NAME,
                      conversation_id=conversation_id,
                      content=Percept(data={"email": email, "reference_date": reference_date.isoformat()}))


class Orchestrator:
    name = NAME

    def __init__(self, bus: MessageBus, commercial: Agent, auditor: Agent, operations: Agent):
        self.bus = bus
        self.commercial, self.auditor, self.operations = commercial, auditor, operations

    # ------------------------------------------------------------------ entry points
    def run(self, email: str, reference_date: dt.date, *, case_id: str | None = None) -> OrchestrationResult:
        """Log the initial request on the bus and process it. Raises BusError only if it cannot be logged."""
        conversation_id = case_id or f"case-{uuid.uuid4().hex[:12]}"
        sent = self.bus.send(initial_request(email, reference_date, conversation_id=conversation_id))
        received = self.bus.receive(self.name)
        if received is None or received.message_id != sent.message_id:
            raise BusError("the initial request was not delivered to the orchestrator")
        return self.handle(received)

    def handle(self, initial: ACLMessage) -> OrchestrationResult:
        """Process one initial request (already taken from this orchestrator's queue)."""
        conv = initial.conversation_id
        parsed = self._perceive(initial)
        if isinstance(parsed, ErrorInfo):
            result = OrchestrationResult("failed", "invalid_request", conv, 0, error=parsed, failed_agent=self.name,
                                         detail=parsed.detail)
            return self._finish(initial, result, "not-understood", parsed)
        email, reference_date = parsed

        attempts, proposal, verdict = 0, None, None
        previous: tuple[ACLMessage, ACLMessage] | None = None       # (Commercial inform, Auditor refuse)
        try:
            for attempt in range(1, MAX_ATTEMPTS + 1):                  # liveness: bounded by construction
                attempts = attempt
                proposal_msg = self._ask(self.commercial, self._commercial_request(email, conv, attempt, previous),
                                         {"inform": Proposal})
                proposal = proposal_msg.content
                verdict_msg = self._ask(self.auditor, audit_request(proposal, email, reference_date,
                                                                    conversation_id=conv, attempt=attempt),
                                        {"agree": AuditVerdict, "refuse": AuditVerdict})
                verdict = verdict_msg.content
                if (verdict_msg.performative == "agree") != (verdict.decision == "approve"):
                    raise _Stop("communication_error", self.auditor.name,
                                f"protocol violation: '{verdict_msg.performative}' with decision '{verdict.decision}'")
                if verdict.decision == "approve":
                    plan = self._plan(proposal, verdict, verdict_msg, conv)
                    result = OrchestrationResult("completed", "approved", conv, attempts, task_plan=plan,
                                                 proposal=proposal, verdict=verdict)
                    return self._finish(initial, result, "inform", plan)
                if verdict.decision == "escalate":
                    return self._escalate(initial, email, "auditor_escalate", attempts, proposal, verdict)
                previous = (proposal_msg, verdict_msg)                  # "return": correct and audit again
        except _Stop as stop:
            error = stop.error or ErrorInfo(error_type="internal_error", detail=f"{stop.agent}: {stop.detail}")
            result = OrchestrationResult("failed", stop.reason, conv, attempts, proposal=proposal, verdict=verdict,
                                         error=error, failed_agent=stop.agent, detail=stop.detail)
            return self._finish(initial, result, "failure", error)
        return self._escalate(initial, email, "max_attempts", attempts, proposal, verdict)

    # ------------------------------------------------------------------ one request/reply exchange
    def _ask(self, agent: Agent, request: ACLMessage, expected: dict[str, type]) -> ACLMessage:
        """Send `request`, let `agent` run one cycle, and return its correlated, protocol-valid reply."""
        request = request.model_copy(update={"reply_with": request.message_id})
        try:
            sent = self.bus.send(request)
        except (BusError, ValidationError, OSError) as e:
            raise _Stop("communication_error", agent.name, f"request not sent: {type(e).__name__}: {e}") from e
        try:
            agent.step()
        except (BusError, OSError) as e:
            raise _Stop("communication_error", agent.name, f"reply not sent: {type(e).__name__}: {e}") from e
        except Exception as e:  # noqa: BLE001 - an agent crash is an agent error, never a silent pass
            raise _Stop("agent_error", agent.name, f"agent crashed: {type(e).__name__}: {str(e)[:200]}") from e
        reply = self.bus.receive(self.name)
        if reply is None:
            raise _Stop("communication_error", agent.name, "no reply")
        if (reply.in_reply_to != sent.reply_with or reply.conversation_id != sent.conversation_id
                or reply.sender != agent.name):
            raise _Stop("communication_error", agent.name,
                        f"uncorrelated reply {reply.message_id} from {reply.sender} "
                        f"(in_reply_to={reply.in_reply_to!r}, conversation_id={reply.conversation_id!r})")
        if reply.performative in ("failure", "not-understood"):
            err = reply.content
            raise _Stop("agent_error", agent.name, f"{reply.performative}: {err.detail}", err)
        if reply.performative == "refuse" and "refuse" not in expected:
            raise _Stop("agent_error", agent.name, f"refused the request: {_short(reply.content)}")
        if reply.performative not in expected or not isinstance(reply.content, expected[reply.performative]):
            raise _Stop("communication_error", agent.name,
                        f"protocol violation: '{reply.performative}' with {type(reply.content).__name__}")
        return reply

    # ------------------------------------------------------------------ steps
    def _commercial_request(self, email: str, conv: str, attempt: int,
                            previous: tuple[ACLMessage, ACLMessage] | None) -> ACLMessage:
        data: dict[str, JsonValue] = {"email": email}
        in_reply_to = None
        if previous is not None:
            proposal_msg, verdict_msg = previous
            in_reply_to = proposal_msg.message_id           # the proposal being corrected
            data["correction"] = {
                "previous_attempt": proposal_msg.attempt,
                "previous_proposal": proposal_msg.content.model_dump(mode="json"),
                "audit_message_id": verdict_msg.message_id,
                "findings": [f.model_dump(mode="json") for f in verdict_msg.content.findings],
                "rules_fired": list(verdict_msg.content.rules_fired),
            }
        return ACLMessage(performative="request", sender=self.name, receiver=self.commercial.name,
                          conversation_id=conv, in_reply_to=in_reply_to, attempt=attempt,
                          content=Percept(data=data))

    def _plan(self, proposal: Proposal, verdict: AuditVerdict, verdict_msg: ACLMessage, conv: str) -> TaskPlan:
        # Safety guard: only an `agree` carrying `approve` for THIS proposal ever reaches Operations.
        if verdict_msg.performative != "agree" or verdict.decision != "approve" or verdict.findings:
            raise _Stop("communication_error", self.auditor.name, "refusing to forward an unapproved proposal")
        request = plan_request(proposal, verdict, conversation_id=conv)
        request = request.model_copy(update={"in_reply_to": verdict_msg.message_id})
        return self._ask(self.operations, request, {"inform": TaskPlan}).content

    def _escalate(self, initial: ACLMessage, email: str, reason: Reason, attempts: int,
                  proposal: Proposal | None, verdict: AuditVerdict | None) -> OrchestrationResult:
        data: dict[str, JsonValue] = {
            "reason": reason, "attempts": attempts, "email": email,
            "proposal": proposal.model_dump(mode="json") if proposal else None,
            "audit_verdict": verdict.model_dump(mode="json") if verdict else None,
        }
        result = OrchestrationResult("escalated", reason, initial.conversation_id, attempts, proposal=proposal,
                                     verdict=verdict, detail=f"human review required ({reason})")
        return self._finish(initial, result, "request", Percept(data=data))

    def _finish(self, initial: ACLMessage, result: OrchestrationResult, performative: str,
                content) -> OrchestrationResult:
        """Log the outcome as a message to the human. If it cannot be logged, nothing is delivered."""
        mid = uuid.uuid4().hex
        try:
            self.bus.send(ACLMessage(message_id=mid, reply_with=mid if performative == "request" else None,
                                     performative=performative, sender=self.name, receiver=initial.sender,
                                     conversation_id=initial.conversation_id, in_reply_to=initial.message_id,
                                     attempt=max(1, min(result.attempts, MAX_ATTEMPTS)), content=content))
        except (BusError, ValidationError, OSError) as e:
            detail = f"outcome '{result.status}' not logged: {type(e).__name__}: {e}"
            return OrchestrationResult("failed", "communication_error", result.conversation_id, result.attempts,
                                       proposal=result.proposal, verdict=result.verdict,
                                       error=ErrorInfo(error_type="internal_error", detail=detail[:500]),
                                       failed_agent=self.name, detail=detail)
        return result

    def _perceive(self, msg: ACLMessage) -> tuple[str, dt.date] | ErrorInfo:
        if msg.performative != "request" or msg.receiver != self.name:
            return ErrorInfo(error_type="schema_invalid", detail=f"pedido inicial inválido: {msg.performative}")
        data = msg.content.data if isinstance(msg.content, Percept) else {}
        email = data.get("email")
        if not isinstance(email, str) or not email.strip():
            return ErrorInfo(error_type="schema_invalid", detail="o pedido não contém Percept com 'email'")
        try:
            reference_date = dt.date.fromisoformat(str(data.get("reference_date")))
        except ValueError:
            return ErrorInfo(error_type="schema_invalid", detail="'reference_date' tem de ser AAAA-MM-DD")
        return email, reference_date


def _short(content) -> str:
    return content.model_dump_json()[:200] if content is not None else "no content"
