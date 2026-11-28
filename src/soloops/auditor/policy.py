"""First-match decision policy over the aggregated severity (docs/PHASE2_3_PROPOSAL.md §6.1, W3 p.35).

| priority | condition                                                  | decision                         |
|----------|------------------------------------------------------------|----------------------------------|
| P1       | artefact invalid / incomplete for auditing (R-CAP-01)      | return (escalate if last attempt)|
| P2       | some finding `needs_human`                                 | escalate                         |
| P3       | some finding `blocking`/`fixable` and attempt < MAX        | return                           |
| P4       | some finding and attempt == MAX                            | escalate                         |
| P5       | no findings                                                | approve                          |

A proposal that breaks a rule is never approved: approve is only reachable with zero findings.
"""
from __future__ import annotations

from soloops.auditor.rules import RULE_ORDER
from soloops.core.contracts import AuditVerdict, Finding
from soloops.core.messages import MAX_ATTEMPTS


def decide(findings: list[Finding], attempt: int) -> AuditVerdict:
    last = attempt >= MAX_ATTEMPTS
    ordered = sorted(findings, key=lambda f: RULE_ORDER.index(f.rule_id) if f.rule_id in RULE_ORDER else 99)
    fired = list(dict.fromkeys(f.rule_id for f in ordered))
    if any(f.rule_id == "R-CAP-01" for f in ordered):
        decision, row = ("escalate" if last else "return"), "P1"
    elif any(f.severity == "needs_human" for f in ordered):
        decision, row = "escalate", "P2"
    elif ordered and not last:
        decision, row = "return", "P3"
    elif ordered:
        decision, row = "escalate", "P4"
    else:
        decision, row = "approve", "P5"
    return AuditVerdict(decision=decision, findings=ordered, rules_fired=fired + [f"POLICY-{row}"])
