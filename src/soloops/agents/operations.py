"""Operations agent: approved Proposal -> TaskPlan (docs/PHASE2_3_PROPOSAL.md §3.2, §3.3, §4.2).

Fully deterministic: no LLM, no dates, no invented owners. PEAS. Performance: every proposal line becomes a
task, hours come only from the catalogue. Environment: the approved proposal and the catalogue's standard
hours. Actuators: `inform(TaskPlan)`, `refuse` (proposal not approved), `not-understood` / `failure` with
ErrorInfo. Sensors: request messages carrying a Percept:

    Percept(data={"proposal": <Proposal as JSON>, "audit_verdict": <AuditVerdict as JSON>})

The verdict is the proof that the proposal passed the Auditor gate (`decision == "approve"`). A Percept
is used because an ACLMessage carries one content object; no contract was changed.

Permissions (§3.3): Operations reads service ids, descriptions and standard hours ONLY. The price columns of
servicos.csv are never read, and the proposal's prices are ignored.

Rules: one Task per ProposalLine; estimated_hours = horas_padrao x quantity (the catalogue standard is per
unit of the line, e.g. 6 h per page x 5 pages); title = the line description; owner = None with a reason
because there is no team/calendar data yet (the scheduler, C13, is out of scope); start/due/depends_on empty.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from soloops.core.bus import MessageBus
from soloops.core.contracts import AuditVerdict, ErrorInfo, Percept, Proposal, Task, TaskPlan
from soloops.core.messages import ACLMessage

ROOT = Path(__file__).resolve().parents[3]
CATALOG_CSV = ROOT / "data" / "world" / "servicos.csv"
REQUIRED_KEYS = ("proposal", "audit_verdict")
OWNER_REASON = "Sem informação de equipa ou calendário disponível ao Operations Agent: responsável por atribuir."


class OperationsError(Exception):
    """The plan cannot be produced; the message becomes the ErrorInfo detail."""


@dataclass(frozen=True)
class OpsService:
    service_id: str
    descricao: str
    standard_hours: Decimal


def load_ops_catalog(path: Path = CATALOG_CSV) -> dict[str, OpsService]:
    """service_id -> OpsService. Deliberately ignores the price columns (permission matrix §3.3)."""
    out: dict[str, OpsService] = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            s = OpsService(row["service_id"].strip(), row["descricao"].strip(), Decimal(row["horas_padrao"].strip()))
            if s.service_id in out:
                raise ValueError(f"catalogue: duplicate service_id {s.service_id!r}")
            out[s.service_id] = s
    return out


def build_task_plan(proposal: Proposal, catalog: dict[str, OpsService]) -> TaskPlan:
    """Pure function. Raises OperationsError on an empty proposal or an unknown service."""
    if not proposal.lines:
        raise OperationsError("a proposta não tem linhas: não há tarefas a planear")
    unknown = sorted({ln.service_id for ln in proposal.lines if ln.service_id not in catalog})
    if unknown:
        raise OperationsError(f"serviço(s) inexistente(s) no catálogo: {', '.join(unknown)}")
    tasks = []
    for n, ln in enumerate(proposal.lines, start=1):
        svc = catalog[ln.service_id]
        tasks.append(Task(task_id=f"T-{n:02d}", service_id=ln.service_id, title=ln.description,
                          estimated_hours=svc.standard_hours * ln.quantity,
                          owner=None, owner_unknown_reason=OWNER_REASON))
    return TaskPlan(tasks=tasks)


class OperationsAgent:
    name = "operations"

    def __init__(self, bus: MessageBus, catalog: dict[str, OpsService] | None = None):
        self.bus = bus
        self.catalog = catalog if catalog is not None else load_ops_catalog()

    def step(self) -> ACLMessage | None:
        """Handle the next message in this agent's queue; returns the reply sent (None if queue empty)."""
        msg = self.bus.receive(self.name)
        if msg is None:
            return None
        return self.bus.send(self._reply(msg, *self.decide(msg)))

    def decide(self, msg: ACLMessage) -> tuple[str, TaskPlan | ErrorInfo | Percept]:
        percept = self.perceive(msg)
        if isinstance(percept, ErrorInfo):
            return "not-understood", percept
        raw_proposal, raw_verdict = percept
        try:
            verdict = AuditVerdict.model_validate(raw_verdict)
            proposal = Proposal.model_validate(raw_proposal)
        except ValidationError as e:
            errs = "; ".join(f"{'/'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])
            return "not-understood", ErrorInfo(error_type="schema_invalid",
                                               detail=f"proposta ou veredicto inválidos: {errs[:400]}")
        if verdict.decision != "approve":
            return "refuse", Percept(data={"reason": "proposal_not_approved", "decision": verdict.decision,
                                           "detail": "o Operations só aceita propostas aprovadas pelo Auditor"})
        try:
            return "inform", build_task_plan(proposal, self.catalog)
        except OperationsError as e:
            return "failure", ErrorInfo(error_type="schema_invalid", detail=str(e))
        except Exception as e:  # noqa: BLE001 - an internal error is a failure, never a silent empty plan
            return "failure", ErrorInfo(error_type="internal_error", detail=f"{type(e).__name__}: {str(e)[:200]}")

    def perceive(self, msg: ACLMessage) -> tuple[object, object] | ErrorInfo:
        """Only `request` from the orchestrator with Percept {proposal, audit_verdict} is understood."""
        if msg.performative != "request":
            return ErrorInfo(error_type="schema_invalid", detail=f"performativa não suportada: {msg.performative}")
        if msg.sender != "orchestrator":
            return ErrorInfo(error_type="schema_invalid", detail=f"o Operations só aceita pedidos do orchestrator, "
                                                                 f"não de {msg.sender}")
        if not isinstance(msg.content, Percept):
            return ErrorInfo(error_type="schema_invalid", detail="o pedido não contém um Percept")
        data = msg.content.data
        missing = [k for k in REQUIRED_KEYS if k not in data]
        if missing:
            return ErrorInfo(error_type="schema_invalid", detail=f"faltam campos no Percept: {', '.join(missing)}")
        return data["proposal"], data["audit_verdict"]

    def _reply(self, msg: ACLMessage, performative: str, content) -> ACLMessage:
        return ACLMessage(performative=performative, sender=self.name, receiver=msg.sender,
                          conversation_id=msg.conversation_id, in_reply_to=msg.message_id,
                          attempt=msg.attempt, content=content)


def plan_request(proposal: Proposal, verdict: AuditVerdict, *, conversation_id: str, attempt: int = 1) -> ACLMessage:
    """Helper for the orchestrator: the `request` message the Operations agent understands."""
    return ACLMessage(performative="request", sender="orchestrator", receiver="operations",
                      conversation_id=conversation_id, attempt=attempt,
                      content=Percept(data={"proposal": proposal.model_dump(mode="json"),
                                            "audit_verdict": verdict.model_dump(mode="json")}))
