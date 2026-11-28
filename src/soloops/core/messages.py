"""FIPA-ACL message envelope (docs/PHASE2_3_PROPOSAL.md §4.2 and §5; W5 p.28-76)."""
from __future__ import annotations

import datetime as dt
import uuid
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from soloops.core.contracts import Content, ErrorInfo

MAX_ATTEMPTS = 3  # per gate (§4.3, liveness)

Performative = Literal["request", "inform", "agree", "refuse", "failure", "not-understood"]
PERFORMATIVES: tuple[str, ...] = ("request", "inform", "agree", "refuse", "failure", "not-understood")
AgentName = Literal["orchestrator", "commercial", "operations", "finance", "auditor", "human"]
AGENTS: tuple[str, ...] = ("orchestrator", "commercial", "operations", "finance", "auditor", "human")
ERROR_PERFORMATIVES = {"failure", "not-understood"}


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class ACLMessage(BaseModel):
    """Immutable message envelope. Every agent interaction goes through one of these."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1)
    performative: Performative
    sender: AgentName
    receiver: AgentName
    conversation_id: str = Field(min_length=1)          # f"{case_id}:{gate}"
    reply_with: str | None = None
    in_reply_to: str | None = None
    ontology: Literal["soloops-v1"] = "soloops-v1"
    attempt: int = Field(default=1, ge=1, le=MAX_ATTEMPTS)
    timestamp: AwareDatetime = Field(default_factory=_utc_now)
    content: Content | None = None

    @model_validator(mode="after")
    def _coherent(self) -> ACLMessage:
        if self.sender == self.receiver:
            raise ValueError("sender and receiver must be different agents")
        if self.performative != "request" and not self.in_reply_to:
            raise ValueError(f"'{self.performative}' is a reply: in_reply_to is required")
        is_error = isinstance(self.content, ErrorInfo)
        if self.performative in ERROR_PERFORMATIVES and not is_error:
            raise ValueError(f"'{self.performative}' must carry ErrorInfo content")
        if is_error and self.performative not in ERROR_PERFORMATIVES:
            raise ValueError("ErrorInfo content is only allowed in 'failure' or 'not-understood'")
        return self
