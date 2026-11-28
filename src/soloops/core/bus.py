"""In-process message bus with an append-only JSONL log ("agents talk only through the bus", W5 p.67).

- `send` validates the message, writes it to the log (flush + fsync), and only then delivers it to the
  receiver's FIFO queue. If the write fails, nothing is delivered: the log is the source of truth.
- Each log line is {"seq": n, "message": {...}}; `seq` is contiguous from 1 and fixes the global order.
- Serialization is Pydantic JSON mode: Decimal -> string (no float rounding), dates -> ISO 8601.
- Single process, single thread (the orchestrator is sequential, §3.1): no locks.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from soloops.core.messages import ACLMessage

LOG_SCHEMA = "soloops-acl/1"


class BusError(RuntimeError):
    """Rejected send (duplicate id) or corrupted log."""


class MessageBus:
    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        existing = read_log(self.log_path) if self.log_path.exists() else []
        self._seq = len(existing)
        self._ids = {m.message_id for m in existing}
        self._queues: dict[str, deque[ACLMessage]] = defaultdict(deque)

    def send(self, message: ACLMessage | dict[str, Any]) -> ACLMessage:
        """Validate, log and deliver. Raises pydantic.ValidationError or BusError; returns the message."""
        # always re-validate: an instance built with model_construct() would otherwise skip validation
        data = message.model_dump() if isinstance(message, ACLMessage) else message
        msg = ACLMessage.model_validate(data)
        if msg.message_id in self._ids:
            raise BusError(f"duplicate message_id {msg.message_id!r}")
        line = json.dumps({"schema": LOG_SCHEMA, "seq": self._seq + 1, "message": msg.model_dump(mode="json")},
                          ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._seq += 1
        self._ids.add(msg.message_id)
        self._queues[msg.receiver].append(msg)
        return msg

    def receive(self, agent: str) -> ACLMessage | None:
        """Next message for `agent` in send order, or None if its queue is empty."""
        q = self._queues.get(agent)
        return q.popleft() if q else None

    def pending(self, agent: str) -> int:
        return len(self._queues.get(agent, ()))


def read_log(path: str | Path) -> list[ACLMessage]:
    """Load and re-validate a bus log. Raises BusError on a malformed line, a seq gap or a duplicate id."""
    out: list[ACLMessage] = []
    ids: set[str] = set()
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
            msg = ACLMessage.model_validate(rec["message"])
        except (json.JSONDecodeError, KeyError, TypeError, ValidationError) as e:
            raise BusError(f"{path}: line {n} is not a valid ACL record: {type(e).__name__}") from e
        if rec.get("schema") != LOG_SCHEMA or rec.get("seq") != len(out) + 1:
            raise BusError(f"{path}: line {n} breaks the log order (seq={rec.get('seq')!r})")
        if msg.message_id in ids:
            raise BusError(f"{path}: line {n} repeats message_id {msg.message_id!r}")
        ids.add(msg.message_id)
        out.append(msg)
    return out
