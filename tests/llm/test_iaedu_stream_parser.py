"""AT-02: IAedu stream parser (format documented from the real probe of 2026-11-21, anonymised)."""
import json

from soloops.llm.iaedu import parse_stream

RID = "00000000-0000-0000-0000-000000000001"


def ev(t, content, rid=RID, **extra):
    return json.dumps({"run_id": rid, "type": t, "content": content, **extra})


def msg(text, model="gpt-5.5", status="completed", rid=RID):
    return ev("message", {"type": "ai", "content": text, "tool_calls": [],
                          "response_metadata": {"model_provider": "openai", "model_name": model, "status": status}},
              rid=rid)


COMPLETE = [ev("start", "Processing"), "", ev("token", ""), "", ev("token", "ol"), "", ev("token", "á"), "",
            msg("olá"), "", ev("done", RID, messageId="m1"), ""]


def test_complete_stream_ok():
    r = parse_stream(COMPLETE)
    assert r["ok"] and r["text"] == "olá" and r["model"] == "gpt-5.5" and r["run_id"] == RID
    assert r["info"].done and not r["info"].mismatch and r["info"].events["token"] == 3


def test_missing_done_is_incomplete_even_with_text():
    r = parse_stream(COMPLETE[:-2])
    assert not r["ok"] and r["error_type"] == "stream_incomplete"


def test_done_without_message_is_protocol_error():
    r = parse_stream([ev("start", "Processing"), ev("token", "x"), ev("done", RID)])
    assert r["error_type"] == "protocol_error"


def test_mixed_run_ids_is_protocol_error():
    lines = COMPLETE[:-2] + [ev("done", "other", rid="other-run")]
    assert parse_stream(lines)["error_type"] == "protocol_error"


def test_bad_lines_tolerated_up_to_three():
    assert parse_stream(["garbage"] * 3 + COMPLETE)["ok"]
    assert parse_stream(["garbage"] * 4 + COMPLETE)["error_type"] == "protocol_error"


def test_data_prefix_accepted():
    assert parse_stream([f"data: {l}" if l else l for l in COMPLETE])["ok"]


def test_mismatch_flagged_and_final_message_used():
    lines = [ev("token", "abc"), msg("abd"), ev("done", RID)]
    r = parse_stream(lines)
    assert r["ok"] and r["info"].mismatch and r["text"] == "abd"


def test_status_not_completed_is_not_ok():
    r = parse_stream([msg("x", status="incomplete"), ev("done", RID)])
    assert not r["ok"]
