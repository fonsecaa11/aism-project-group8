"""Deterministic demonstration of SoloOps (Phase 6): three scenarios, run end to end on the real agents.

    python -m soloops.demo A        approved flow
    python -m soloops.demo B        automatic correction (approved on the 2nd attempt)
    python -m soloops.demo C        human escalation (budget incompatible with the requested services)
    python -m soloops.demo all      the three, in order

What is real and what is simulated:
- REAL: MessageBus (JSONL log), Orchestrator, Commercial agent code (catalogue mapping, prices, totals, dates,
  correction), Auditor (rules R-COM-01..06 and the first-match policy), Operations agent.
- SIMULATED: only the LLM call of the Commercial agent. A scripted provider returns a fixed extraction (the
  JSON the extract_v1 prompt asks for), so the demonstration needs no model, no network and no API key and is
  reproducible. This is the same mechanism the integration tests use (tests/orchestrator/...integration.py).

Each run writes its own bus log to out/demo/<scenario>-<timestamp>.jsonl (append-only, re-read and validated
at the end) and exits with code 1 if the outcome is not the expected one.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from soloops.agents.commercial import CommercialAgent
from soloops.agents.operations import OperationsAgent
from soloops.auditor.agent import AuditorAgent
from soloops.core.bus import MessageBus, read_log
from soloops.core.contracts import AuditVerdict, ErrorInfo, Percept, Proposal, TaskPlan
from soloops.core.messages import MAX_ATTEMPTS, ACLMessage
from soloops.llm.base import LLMRequest, LLMResult
from soloops.orchestrator import OrchestrationResult, Orchestrator

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "out" / "demo"
REFERENCE_DATE = dt.date(2026, 11, 23)          # frozen clock: the deadline rules are reproducible


def _extraction(items: list[dict], budget: int | None, deadline: str | None) -> str:
    """The JSON the LLM would return for the extract_v1 prompt (schema experiments.m.schemas.Extraction)."""
    return json.dumps({"itens": items, "restricoes": [], "orcamento_valor": budget,
                       "orcamento_moeda": "EUR" if budget is not None else None, "prazo_texto": deadline,
                       "prazo_relativo": False, "ambiguo": False, "ambiguidades": []}, ensure_ascii=False)


_SITE = {"descricao": "sítio na internet", "quantidade": 5, "unidade": "páginas"}
_FORM = {"descricao": "formulário de contacto", "quantidade": None, "unidade": None}


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    email: str
    llm_output: str          # fixed extraction returned by the simulated LLM
    shows: str
    expected: tuple[str, str, int]   # (status, reason, attempts)


SCENARIOS: dict[str, Scenario] = {s.key: s for s in (
    Scenario(
        "A", "Fluxo aprovado",
        "Bom dia, precisava de um sítio na internet com 5 páginas e um formulário de contacto. "
        "Orçamento máximo 1.200 €. Pronto até 15/12/2026.",
        _extraction([_SITE, _FORM], 1200, "15/12/2026"),
        "pedido claro -> proposta -> auditoria sem findings -> aprovação -> TaskPlan",
        ("completed", "approved", 1)),
    Scenario(
        "B", "Correção automática",
        "Olá, queremos um sítio na internet com 5 páginas e dois logótipos para a marca. "
        "Temos um orçamento de 2.000 €. Precisamos de tudo pronto até 15/12/2026.",
        # the extraction forgets the logos: the Auditor reads the original email and returns the proposal
        _extraction([_SITE], 2000, "15/12/2026"),
        "1.ª proposta sem os logótipos -> finding R-COM-02 -> devolução -> correção determinística "
        "(2 logótipos lidos no email) -> nova auditoria -> aprovação na 2.ª tentativa",
        ("completed", "approved", 2)),
    Scenario(
        "C", "Escalamento humano",
        "Bom dia, precisava de um sítio na internet com 5 páginas e um formulário de contacto. "
        "Orçamento máximo 800 €. Pronto até 15/12/2026.",
        _extraction([_SITE, _FORM], 800, "15/12/2026"),
        "total (1050 €) acima do orçamento (800 €): o Commercial não pode retirar serviços pedidos nem mudar "
        "preços -> devolução nas tentativas 1 e 2 -> escalamento na 3.ª (limite de tentativas) -> humano",
        ("escalated", "auditor_escalate", MAX_ATTEMPTS)),
)}


class ScriptedLLM:
    """Stands in for the LLM: always returns the scenario's fixed extraction. Counts the calls made."""

    name = "scripted-demo"

    def __init__(self, text: str):
        self.text, self.calls = text, 0

    def generate(self, req: LLMRequest) -> list[LLMResult]:
        self.calls += 1
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        return [LLMResult(provider="fake", model_expected="scripted", model_reported="scripted", status="ok",
                          ts_start=now, ts_end=now, total_s=0.0, text=self.text)]


# ------------------------------------------------------------------ presentation
def _money(v) -> str:
    return f"{v} €"


def _proposal(p: Proposal) -> str:
    lines = ", ".join(f"{ln.service_id} x{ln.quantity} = {_money(ln.line_total)}" for ln in p.lines) or "sem linhas"
    extra = f"; ambiguidades: {len(p.ambiguities)}" if p.ambiguities else ""
    return f"Proposal [{lines}] total {_money(p.total)}, orçamento {p.client_budget}, prazo {p.deadline}{extra}"


def _describe(m: ACLMessage) -> str:
    c = m.content
    if isinstance(c, Proposal):
        return _proposal(c)
    if isinstance(c, AuditVerdict):
        return f"AuditVerdict decision={c.decision} rules_fired={c.rules_fired}"
    if isinstance(c, TaskPlan):
        return "TaskPlan [" + ", ".join(f"{t.task_id} {t.service_id} {t.estimated_hours} h" for t in c.tasks) + "]"
    if isinstance(c, ErrorInfo):
        return f"ErrorInfo {c.error_type}: {c.detail}"
    if isinstance(c, Percept):
        d = c.data
        if "correction" in d:
            return (f"pedido de CORREÇÃO da tentativa {d['correction']['previous_attempt']} com "
                    f"{len(d['correction']['findings'])} finding(s)")
        if "reason" in d and m.receiver == "human":
            return f"ESCALAMENTO para revisão humana (reason={d['reason']}, tentativas={d['attempts']})"
        if "audit_verdict" in d:
            return "pedido de plano (proposta aprovada + veredicto approve)"
        if "proposal" in d:
            return "pedido de auditoria (email original + proposta + reference_date)"
        if "reference_date" in d:
            return f"pedido inicial (email, reference_date={d['reference_date']})"
        return "pedido de proposta (email)"
    return "sem conteúdo"


def _print_run(s: Scenario, r: OrchestrationResult, log: list[ACLMessage], log_path: Path, llm: ScriptedLLM) -> None:
    print(f"\n{'=' * 100}\nCenário {s.key} — {s.title}\n{'=' * 100}")
    print(f"Demonstra: {s.shows}")
    print(f"Email do cliente: «{s.email}»")
    print(f"Data de referência (relógio congelado): {REFERENCE_DATE}")
    print(f"LLM: SIMULADO (extração fixa; chamadas ao LLM neste caso: {llm.calls})")
    print(f"\nconversation_id: {r.conversation_id}")
    print("Agentes envolvidos: " + ", ".join(dict.fromkeys(a for m in log for a in (m.sender, m.receiver))))
    print("\nMensagens (pela ordem do registo):")
    for n, m in enumerate(log, start=1):
        print(f"  {n:>2}. [tentativa {m.attempt}] {m.sender:>12} -> {m.receiver:<12} {m.performative:<14} "
              f"{_describe(m)}")
        if isinstance(m.content, AuditVerdict):
            for f in m.content.findings:
                print(f"        finding {f.rule_id} ({f.severity}, {f.category}) {f.json_path}: {f.message}")
    print("\nDecisões do Auditor por tentativa: "
          + " | ".join(f"{m.attempt}: {m.content.decision}" for m in log if isinstance(m.content, AuditVerdict)))
    print(f"Número de tentativas: {r.attempts} (máximo {MAX_ATTEMPTS})")
    print(f"Resultado final: status={r.status}, reason={r.reason}" + (f", {r.detail}" if r.detail else ""))
    if r.proposal is not None:
        print(f"Proposta final: {_proposal(r.proposal)}")
    if r.task_plan is not None:
        for t in r.task_plan.tasks:
            print(f"  tarefa {t.task_id}: {t.title} — {t.estimated_hours} h, responsável: "
                  f"{t.owner or 'não indicado'}")
    print(f"Registo JSONL: {log_path} ({len(log)} mensagens, validado: seq contínuo, ids únicos, esquema ACL)")


# ------------------------------------------------------------------ run
def _new_log_path(key: str, out_dir: Path) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path, n = out_dir / f"scenario-{key}-{stamp}.jsonl", 1
    while path.exists():                                # never append to (or overwrite) an earlier run
        n += 1
        path = out_dir / f"scenario-{key}-{stamp}-{n}.jsonl"
    return path


def run_scenario(s: Scenario, out_dir: Path = OUT_DIR) -> tuple[OrchestrationResult, Path, bool]:
    log_path = _new_log_path(s.key, out_dir)
    bus = MessageBus(log_path)
    llm = ScriptedLLM(s.llm_output)
    orch = Orchestrator(bus, CommercialAgent(bus, llm), AuditorAgent(bus), OperationsAgent(bus))
    result = orch.run(s.email, REFERENCE_DATE, case_id=f"DEMO-{s.key}")
    log = read_log(log_path)                            # re-read from disk: raises BusError if the log is broken
    _print_run(s, result, log, log_path, llm)
    ok = (result.status, result.reason, result.attempts) == s.expected
    print(f"Verificação: {'OK' if ok else 'FALHOU'} (esperado status={s.expected[0]}, reason={s.expected[1]}, "
          f"tentativas={s.expected[2]})")
    return result, log_path, ok


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m soloops.demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario", choices=[*SCENARIOS, "ALL"], type=str.upper,
                    help="A (aprovado), B (correção), C (escalamento) ou all")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="pasta dos registos JSONL (default: out/demo)")
    args = ap.parse_args(argv)
    keys = list(SCENARIOS) if args.scenario == "ALL" else [args.scenario]
    oks = [run_scenario(SCENARIOS[k], args.out_dir)[2] for k in keys]
    print(f"\n{sum(oks)}/{len(oks)} cenário(s) com o resultado esperado.")
    return 0 if all(oks) else 1


if __name__ == "__main__":
    sys.exit(main())
