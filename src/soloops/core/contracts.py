"""Domain contracts exchanged between agents (docs/PHASE2_3_PROPOSAL.md §5).

These models check STRUCTURE only (types, required fields, money with at most 2 decimal places).
Business rules (line_total == quantity x unit_price, total == sum of lines, budget, deadlines) are
deliberately NOT enforced here: they belong to the Auditor's rules (§6.1). If the contract rejected a
wrong total, the Auditor could never detect it, and a calculation error would look like invalid JSON.

Every content model has a `kind` literal so that ACLMessage.content is an unambiguous discriminated union.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from soloops.llm.base import ErrorType

# Money: Decimal (never float, W1 s.62), non-negative, rounded to the cent by contract.
Money = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2)]
NonEmptyStr = Annotated[str, Field(min_length=1)]

# Closed error taxonomy used to match findings against the ground truth (§8.3).
ErrorCategory = Literal[
    "calc_error", "budget_exceeded", "invalid_deadline", "schedule_conflict", "duplicate_invoice",
    "overdue_missed", "owner_missing", "owner_invented", "hours_inconsistent", "semantic_wrong_service",
    "semantic_missing_item", "semantic_extra_item", "semantic_misread", "ambiguity_unflagged", "schema_invalid",
]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RequestedItem(_Contract):
    """An item as the client asked for it (traceability from the email to the proposal)."""

    description: NonEmptyStr
    quantity: Annotated[Decimal, Field(gt=0)] | None = None
    unit: str | None = None


class ProposalLine(_Contract):
    service_id: NonEmptyStr                      # must exist in the catalogue (checked by the Auditor)
    description: NonEmptyStr
    quantity: Annotated[Decimal, Field(gt=0)]
    unit_price: Money
    line_total: Money


class Proposal(_Contract):
    kind: Literal["proposal"] = "proposal"
    client_id: str | None
    requested_items: list[RequestedItem]
    lines: list[ProposalLine]
    total: Money
    client_budget: Money | None
    deadline: date | None                        # absolute only; None if unknown
    deadline_source_text: str | None             # literal quote from the email
    ambiguities: list[str]                       # what the producer declares it does not know
    # Explicit client conditions ("sem formulário"): needed by the Auditor's constraint check (§6.2.1, layer 1).
    constraints: list[str] = Field(default_factory=list)
    currency: Literal["EUR"] = "EUR"


class Task(_Contract):
    task_id: NonEmptyStr
    service_id: NonEmptyStr
    title: NonEmptyStr
    estimated_hours: Annotated[Decimal, Field(gt=0)]
    owner: str | None                            # None = "não indicado"
    owner_unknown_reason: str | None = None      # mandatory when owner is None
    start: date | None = None
    due: date | None = None
    depends_on: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _owner_or_reason(self) -> Task:
        if self.owner is None and not (self.owner_unknown_reason or "").strip():
            raise ValueError("owner is None: owner_unknown_reason is required ('não indicado' needs a reason)")
        return self


class TaskPlan(_Contract):
    """Container for the Operations output (a message carries one content object)."""

    kind: Literal["task_plan"] = "task_plan"
    tasks: list[Task]


class Finding(_Contract):
    """Unit of detection reported by the Auditor (§5, §9.1)."""

    rule_id: NonEmptyStr                         # e.g. "R-COM-02"
    layer: Literal["deterministic", "embedding", "llm"]
    category: ErrorCategory
    json_path: Annotated[str, Field(pattern=r"^\$")]   # e.g. "$.lines[1].line_total"
    severity: Literal["blocking", "fixable", "needs_human"]
    message: NonEmptyStr                         # human-readable explanation
    evidence: dict[str, JsonValue] = Field(default_factory=dict)


class AuditVerdict(_Contract):
    kind: Literal["audit_verdict"] = "audit_verdict"
    decision: Literal["approve", "return", "escalate"]
    findings: list[Finding] = Field(default_factory=list)
    rules_fired: list[str] = Field(default_factory=list)


class Percept(_Contract):
    """What the orchestrator hands to an agent (filtered by permissions). Fields are defined per agent
    in the next phase; here it only has to be valid JSON."""

    kind: Literal["percept"] = "percept"
    data: dict[str, JsonValue]


class ErrorInfo(_Contract):
    """Content of `failure` and `not-understood` messages."""

    kind: Literal["error"] = "error"
    error_type: ErrorType | Literal["schema_invalid", "internal_error"]
    detail: NonEmptyStr


Content = Annotated[Proposal | TaskPlan | AuditVerdict | Percept | ErrorInfo, Field(discriminator="kind")]
