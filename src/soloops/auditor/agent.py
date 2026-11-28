"""Auditor agent: request(audit) on the bus -> agree / refuse(AuditVerdict) to the orchestrator.

PEAS (§3.2). Performance: low FAR and low FRR. Environment: the proposal, the client's original email,
the catalogue, the frozen clock. Actuators: `agree` (approve), `refuse` (return / escalate, with findings),
`not-understood` / `failure` with ErrorInfo. Sensors: request messages carrying a Percept:

    Percept(data={"email": <original email>, "proposal": <Proposal as JSON>, "reference_date": "YYYY-MM-DD"})

A Percept is used because an ACLMessage carries ONE content object and the Auditor needs the original
request next to the proposal (§3.3: the Auditor reads the email). No contract change was needed.

Performatives (§4.2): approve -> `agree`; return and escalate -> `refuse`, with `AuditVerdict.decision`
telling them apart. There is no `escalate` performative: the orchestrator reads the verdict and sends the
`request` to `human` (§4.1). No LLM is used anywhere in the decision.
"""
from __future__ import annotations

import datetime as dt

from pydantic import ValidationError

from soloops.auditor.policy import decide
from soloops.auditor.rules import audit_proposal
from soloops.auditor.world import World, load_world
from soloops.core.bus import MessageBus
from soloops.core.contracts import AuditVerdict, ErrorInfo, Finding, Percept, Proposal
from soloops.core.messages import ACLMessage

REQUIRED_KEYS = ("email", "proposal", "reference_date")


class AuditorAgent:
    name = "auditor"

    def __init__(self, bus: MessageBus, world: World | None = None):
        self.bus = bus
        self.world = world or load_world()

    def step(self) -> ACLMessage | None:
        """Handle the next message in this agent's queue; returns the reply sent (None if queue empty)."""
        msg = self.bus.receive(self.name)
        if msg is None:
            return None
        return self.bus.send(self._reply(msg, *self.decide(msg)))

    def decide(self, msg: ACLMessage) -> tuple[str, AuditVerdict | ErrorInfo]:
        percept = self.perceive(msg)
        if isinstance(percept, ErrorInfo):
            return "not-understood", percept
        email, raw_proposal, reference_date = percept
        try:
            proposal = Proposal.model_validate(raw_proposal)
        except ValidationError as e:
            # P1 (capacity): the artefact itself cannot be audited -> return it (escalate on the last attempt)
            errs = "; ".join(f"{'/'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])
            finding = Finding(rule_id="R-CAP-01", layer="deterministic", category="schema_invalid",
                              json_path="$", severity="blocking", message="A proposta não respeita o contrato "
                              "Proposal e não pode ser auditada.", evidence={"errors": errs[:500]})
            verdict = decide([finding], msg.attempt)
            return "refuse", verdict
        try:
            verdict = decide(audit_proposal(proposal, email, reference_date, self.world), msg.attempt)
        except Exception as e:  # noqa: BLE001 - an internal error is a failure, never a silent approval
            return "failure", ErrorInfo(error_type="internal_error", detail=f"{type(e).__name__}: {str(e)[:200]}")
        return ("agree" if verdict.decision == "approve" else "refuse"), verdict

    def perceive(self, msg: ACLMessage) -> tuple[str, object, dt.date] | ErrorInfo:
        """Only `request` from the orchestrator with Percept {email, proposal, reference_date} is understood."""
        if msg.performative != "request":
            return ErrorInfo(error_type="schema_invalid", detail=f"performativa não suportada: {msg.performative}")
        if msg.sender != "orchestrator":
            return ErrorInfo(error_type="schema_invalid", detail=f"o Auditor só aceita pedidos do orchestrator, "
                                                                 f"não de {msg.sender}")
        if not isinstance(msg.content, Percept):
            return ErrorInfo(error_type="schema_invalid", detail="o pedido não contém um Percept")
        data = msg.content.data
        missing = [k for k in REQUIRED_KEYS if k not in data]
        if missing:
            return ErrorInfo(error_type="schema_invalid", detail=f"faltam campos no Percept: {', '.join(missing)}")
        email = data["email"]
        if not isinstance(email, str) or not email.strip():
            return ErrorInfo(error_type="schema_invalid", detail="'email' tem de ser texto não vazio")
        try:
            reference_date = dt.date.fromisoformat(str(data["reference_date"]))
        except ValueError:
            return ErrorInfo(error_type="schema_invalid", detail="'reference_date' tem de ser AAAA-MM-DD")
        return email, data["proposal"], reference_date

    def _reply(self, msg: ACLMessage, performative: str, content) -> ACLMessage:
        return ACLMessage(performative=performative, sender=self.name, receiver=msg.sender,
                          conversation_id=msg.conversation_id, in_reply_to=msg.message_id,
                          attempt=msg.attempt, content=content)


def audit_request(proposal: Proposal, email: str, reference_date: dt.date, *, conversation_id: str,
                  attempt: int = 1) -> ACLMessage:
    """Helper for the orchestrator: the `request` message the Auditor understands."""
    return ACLMessage(performative="request", sender="orchestrator", receiver="auditor",
                      conversation_id=conversation_id, attempt=attempt,
                      content=Percept(data={"email": email, "proposal": proposal.model_dump(mode="json"),
                                            "reference_date": reference_date.isoformat()}))
