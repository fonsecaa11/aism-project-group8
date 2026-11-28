"""MessageBus: send/receive, append-only JSONL, order, integrity, error handling."""
import json
from decimal import Decimal

import pytest
from pydantic import ValidationError

from soloops.core.bus import BusError, MessageBus, read_log
from soloops.core.contracts import AuditVerdict, ErrorInfo
from soloops.core.messages import ACLMessage


def msg(perf="request", sender="orchestrator", receiver="commercial", **over):
    return ACLMessage(performative=perf, sender=sender, receiver=receiver, conversation_id="CASE-1:commercial",
                      in_reply_to=None if perf == "request" else "m0", **over)


def test_send_and_receive_fifo_per_receiver(tmp_path):
    bus = MessageBus(tmp_path / "log.jsonl")
    a, b = bus.send(msg()), bus.send(msg())
    c = bus.send(msg(receiver="auditor"))
    assert bus.pending("commercial") == 2 and bus.pending("auditor") == 1
    assert bus.receive("commercial") == a and bus.receive("commercial") == b
    assert bus.receive("commercial") is None
    assert bus.receive("auditor") == c and bus.receive("finance") is None


def test_send_accepts_dict_and_validates(tmp_path):
    bus = MessageBus(tmp_path / "log.jsonl")
    m = bus.send({"performative": "request", "sender": "orchestrator", "receiver": "auditor",
                  "conversation_id": "C:auditor"})
    assert isinstance(m, ACLMessage)
    with pytest.raises(ValidationError):
        bus.send({"performative": "shout", "sender": "orchestrator", "receiver": "auditor", "conversation_id": "C"})


def test_invalid_message_is_neither_logged_nor_delivered(tmp_path):
    log = tmp_path / "log.jsonl"
    bus = MessageBus(log)
    bypass = ACLMessage.model_construct(performative="failure", sender="commercial", receiver="orchestrator",
                                        conversation_id="C", in_reply_to=None, content=None)
    with pytest.raises(ValidationError):
        bus.send(bypass)  # model_construct skips validation; the bus re-validates
    assert not log.exists() and bus.pending("orchestrator") == 0


def test_duplicate_message_id_is_rejected(tmp_path):
    bus = MessageBus(tmp_path / "log.jsonl")
    m = bus.send(msg())
    with pytest.raises(BusError, match="duplicate"):
        bus.send(m)
    assert len(read_log(tmp_path / "log.jsonl")) == 1


def test_jsonl_is_append_only_ordered_and_round_trips(tmp_path, proposal):
    log = tmp_path / "log.jsonl"
    bus = MessageBus(log)
    sent = [bus.send(msg(content=proposal)),
            bus.send(msg("refuse", "auditor", "orchestrator", content=AuditVerdict(decision="return"))),
            bus.send(msg("failure", "commercial", "orchestrator",
                         content=ErrorInfo(error_type="total_timeout", detail="> 300 s")))]
    first_line = log.read_text(encoding="utf-8").splitlines()[0]
    bus.send(msg())
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and lines[0] == first_line                       # nothing rewritten
    assert [json.loads(l)["seq"] for l in lines] == [1, 2, 3, 4]
    assert read_log(log)[:3] == sent                                        # exact round trip


def test_money_is_serialized_as_exact_string(tmp_path, proposal):
    log = tmp_path / "log.jsonl"
    MessageBus(log).send(msg(content=proposal))
    rec = json.loads(log.read_text(encoding="utf-8"))
    assert rec["message"]["content"]["total"] == "1050.00"
    assert rec["message"]["content"]["requested_items"][0]["description"] == "sítio na internet"  # UTF-8 kept
    assert read_log(log)[0].content.total == Decimal("1050.00")


def test_reopening_continues_sequence_and_keeps_ids(tmp_path):
    log = tmp_path / "log.jsonl"
    m = MessageBus(log).send(msg())
    bus2 = MessageBus(log)
    bus2.send(msg())
    assert [json.loads(l)["seq"] for l in log.read_text(encoding="utf-8").splitlines()] == [1, 2]
    with pytest.raises(BusError):
        bus2.send(m)  # id already in the log from the previous session
    assert bus2.pending("commercial") == 1  # queues are in-memory: only the new session's message


@pytest.mark.parametrize("corrupt", [
    "not json",
    '{"schema": "soloops-acl/1", "seq": 2, "message": {}}',
])
def test_corrupted_log_is_detected(tmp_path, corrupt):
    log = tmp_path / "log.jsonl"
    MessageBus(log).send(msg())
    with log.open("a", encoding="utf-8") as f:
        f.write(corrupt + "\n")
    with pytest.raises(BusError):
        read_log(log)
    with pytest.raises(BusError):
        MessageBus(log)  # refuses to append to a corrupted log


def test_sequence_gap_is_detected(tmp_path):
    log = tmp_path / "log.jsonl"
    MessageBus(log).send(msg())
    rec = json.loads(log.read_text(encoding="utf-8"))
    rec["seq"] = 5
    log.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(BusError, match="order"):
        read_log(log)
