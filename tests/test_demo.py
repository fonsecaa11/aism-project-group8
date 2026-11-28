"""Phase 6: the three demonstration scenarios are reproducible and give the documented outcomes."""
import pytest

from soloops import demo
from soloops.core.bus import read_log
from soloops.core.contracts import AuditVerdict


@pytest.mark.parametrize("key", ["A", "B", "C"])
def test_scenario_gives_the_expected_outcome(tmp_path, key):
    s = demo.SCENARIOS[key]
    result, log_path, ok = demo.run_scenario(s, tmp_path)
    assert ok and (result.status, result.reason, result.attempts) == s.expected
    log = read_log(log_path)                                     # re-validated from disk
    assert log_path.parent == tmp_path and {m.conversation_id for m in log} == {f"DEMO-{key}"}
    assert log[0].sender == "human" and log[-1].receiver == "human"
    decisions = [m.content.decision for m in log if isinstance(m.content, AuditVerdict)]
    operations = [m for m in log if "operations" in (m.sender, m.receiver)]
    if key == "A":
        assert decisions == ["approve"] and len(operations) == 2
    elif key == "B":
        assert decisions == ["return", "approve"] and len(operations) == 2
        assert [(ln.service_id, ln.quantity) for ln in result.proposal.lines] == [("WEB-PAG", 5), ("DES-LOGO", 2)]
    else:
        assert decisions == ["return", "return", "escalate"] and operations == []
        assert log[-1].performative == "request" and log[-1].content.data["reason"] == "auditor_escalate"


def test_runs_never_share_a_log(tmp_path):
    _, first, _ = demo.run_scenario(demo.SCENARIOS["A"], tmp_path)
    _, second, _ = demo.run_scenario(demo.SCENARIOS["A"], tmp_path)
    assert first != second and len(read_log(first)) == len(read_log(second)) == 8


def test_cli_runs_all_scenarios(tmp_path, capsys):
    assert demo.main(["all", "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "3/3 cenário(s) com o resultado esperado." in out and out.count("Verificação: OK") == 3
    assert len(list(tmp_path.glob("scenario-*.jsonl"))) == 3
