"""Deterministic commercial rules R-COM-01..06 (numbering of the Phase 3 brief).

Correspondence with docs/PHASE2_3_PROPOSAL.md §6.1 (indicative list, different numbering):

| here      | checks                                        | §6.1 / §6.2                                  |
|-----------|-----------------------------------------------|----------------------------------------------|
| R-COM-01  | service_id exists in the catalogue            | part of §6.1 R-COM-03                        |
| R-COM-02  | requested services present / excluded absent  | §6.2.1 layer-1 "restrições extraídas", S-COV |
| R-COM-03  | unit price, quantity, line_total, total       | §6.1 R-COM-01, R-COM-02, price of R-COM-03   |
| R-COM-04  | total <= client budget                        | §6.1 R-COM-04                                |
| R-COM-05  | absolute, valid, non-past deadline            | §6.1 R-COM-05                                |
| R-COM-06  | declared / undeclared ambiguity               | §6.1 R-COM-06                                |

Every rule recomputes from the email, the catalogue and the proposal's own numbers. Totals supplied by
the producer are never trusted: money is Decimal, rounded to the cent with ROUND_HALF_UP.
"""
from __future__ import annotations

import datetime as dt
from decimal import ROUND_HALF_UP, Decimal

from soloops.auditor.evidence import RequestEvidence, analyse_request, deadline_evidence, find_mentions
from soloops.auditor.world import World, norm
from soloops.core.contracts import Finding, Proposal

CENT = Decimal("0.01")
RULE_ORDER = ("R-CAP-01", "R-COM-01", "R-COM-02", "R-COM-03", "R-COM-04", "R-COM-05", "R-COM-06")


def _money(v: Decimal) -> str:
    return str(v.quantize(CENT, ROUND_HALF_UP))


def _f(rule: str, category: str, path: str, severity: str, message: str, **evidence) -> Finding:
    return Finding(rule_id=rule, layer="deterministic", category=category, json_path=path, severity=severity,
                   message=message, evidence=evidence)


# ------------------------------------------------------------------ R-COM-01
def r_com_01_services_exist(p: Proposal, world: World) -> list[Finding]:
    return [_f("R-COM-01", "semantic_wrong_service", f"$.lines[{i}].service_id", "blocking",
               f"O serviço «{ln.service_id}» não existe no catálogo.",
               service_id=ln.service_id, catalogue_ids=sorted(world.services))
            for i, ln in enumerate(p.lines) if ln.service_id not in world.services]


# ------------------------------------------------------------------ R-COM-02
def _service_ids_in(text: str, world: World, statuses: tuple[str, ...]) -> set[str]:
    out = set()
    for m in find_mentions(norm(text), world):
        svc = world.service_for_tag(m.tag)
        if svc and m.status in statuses:
            out.add(svc.service_id)
    return out


def r_com_02_requested_services(p: Proposal, ev: RequestEvidence, world: World) -> list[Finding]:
    """Services the client asked for (in the ORIGINAL email) must have a line; services the client
    explicitly excluded must not. `constraints` and `requested_items` are only supporting evidence."""
    out: list[Finding] = []
    in_lines = {ln.service_id for ln in p.lines}
    status: dict[str, set[str]] = {}
    first_clause: dict[tuple[str, str], str] = {}          # (service_id, status) -> first clause (evidence)
    for m in ev.mentions:
        svc = world.service_for_tag(m.tag)
        if svc:
            status.setdefault(svc.service_id, set()).add(m.status)
            first_clause.setdefault((svc.service_id, m.status), m.clause)
    # asked for AND excluded in the same email = contradiction: not decided here, R-COM-06 escalates it
    requested = [sid for sid, st in status.items() if "requested" in st and "excluded" not in st]
    constraint_hits = {c: _service_ids_in(c, world, ("requested", "existing", "example", "uncertain"))
                       for c in p.constraints}
    ambiguity_hits = {a: _service_ids_in(a, world, ("requested", "existing", "example", "uncertain", "excluded"))
                      for a in p.ambiguities}

    def missing(sid: str, path: str, source: str, quote: str) -> Finding:
        svc = world.services[sid]
        in_constraints = [c for c, ids in constraint_hits.items() if sid in ids]
        declared = [a for a, ids in ambiguity_hits.items() if sid in ids]
        msg = f"O cliente pediu «{svc.descricao}» ({sid}) e a proposta não tem nenhuma linha para esse serviço."
        if in_constraints:
            msg += " O pedido foi colocado em `constraints`, que não são linhas faturáveis."
        return _f("R-COM-02", "semantic_missing_item", path, "fixable", msg, service_id=sid, source=source,
                  email_excerpt=quote, in_constraints=in_constraints, declared_in_ambiguities=declared)

    for sid in sorted(set(requested) - in_lines):
        out.append(missing(sid, "$.lines", "email", first_clause[(sid, "requested")]))

    # The producer's own requested_items: an item mapped to a catalogue service without a line is an
    # internal inconsistency, unless the ORIGINAL email shows the service was not firmly requested.
    reported = {f.evidence["service_id"] for f in out}
    for j, it in enumerate(p.requested_items):
        for sid in sorted(_service_ids_in(it.description, world, ("requested",))):
            st = status.get(sid, set())
            if sid in in_lines or sid in reported or (st and st != {"requested"}):
                continue
            reported.add(sid)
            out.append(missing(sid, f"$.requested_items[{j}]", "requested_items", it.description))

    for i, ln in enumerate(p.lines):
        st = status.get(ln.service_id, set())
        if st and st == {"excluded"}:
            out.append(_f("R-COM-02", "semantic_extra_item", f"$.lines[{i}].service_id", "fixable",
                          f"O cliente excluiu explicitamente «{ln.description}» ({ln.service_id}), mas a proposta "
                          "inclui-o.", service_id=ln.service_id, email_excerpt=first_clause[(ln.service_id, "excluded")]))
    return out


# ------------------------------------------------------------------ R-COM-03
def r_com_03_financial(p: Proposal, ev: RequestEvidence, world: World) -> tuple[list[Finding], Decimal]:
    """Unit prices (catalogue), quantities (email), line totals and total. Returns the findings and the
    total recomputed from catalogue prices x quantities (the only total R-COM-04 trusts)."""
    out: list[Finding] = []
    recomputed = Decimal("0.00")
    lines_per_unit: dict[str, int] = {}
    for ln in p.lines:
        svc = world.services.get(ln.service_id)
        if svc and svc.unidade_preco:
            lines_per_unit[svc.unidade_preco] = lines_per_unit.get(svc.unidade_preco, 0) + 1

    for i, ln in enumerate(p.lines):
        svc = world.services.get(ln.service_id)
        price = svc.preco_unitario if svc else ln.unit_price   # unknown service: R-COM-01 already blocks
        recomputed += (ln.quantity * price).quantize(CENT, ROUND_HALF_UP)
        if svc and ln.unit_price != svc.preco_unitario:
            out.append(_f("R-COM-03", "calc_error", f"$.lines[{i}].unit_price", "blocking",
                          f"Preço unitário de {ln.service_id} é {_money(ln.unit_price)} €, mas o catálogo indica "
                          f"{_money(svc.preco_unitario)} €.", service_id=ln.service_id,
                          proposal_unit_price=_money(ln.unit_price), catalogue_unit_price=_money(svc.preco_unitario)))
        if ln.quantity != ln.quantity.to_integral_value():
            out.append(_f("R-COM-03", "semantic_misread", f"$.lines[{i}].quantity", "fixable",
                          f"Quantidade {ln.quantity} não é inteira; as unidades do catálogo são contáveis.",
                          service_id=ln.service_id, proposal_quantity=str(ln.quantity)))
        elif svc and svc.unidade_preco and lines_per_unit.get(svc.unidade_preco) == 1:
            values = ev.unit_quantities.get(svc.unidade_preco, {})
            if len(values) == 1:
                (q, quote), = values.items()
                if ln.quantity != q:
                    out.append(_f("R-COM-03", "semantic_misread", f"$.lines[{i}].quantity", "fixable",
                                  f"Quantidade de {ln.service_id} é {ln.quantity} {svc.unidade_preco}, mas o email "
                                  f"pede {q} («{quote}»).", service_id=ln.service_id,
                                  proposal_quantity=str(ln.quantity), email_quantity=str(q), email_excerpt=quote))
        expected = (ln.quantity * ln.unit_price).quantize(CENT, ROUND_HALF_UP)
        if ln.line_total != expected:
            out.append(_f("R-COM-03", "calc_error", f"$.lines[{i}].line_total", "blocking",
                          f"Subtotal de {ln.service_id}: {ln.quantity} × {_money(ln.unit_price)} € = {_money(expected)} €,"
                          f" mas a proposta indica {_money(ln.line_total)} €.", service_id=ln.service_id,
                          proposal_line_total=_money(ln.line_total), recomputed_line_total=_money(expected)))

    lines_sum = sum((ln.line_total for ln in p.lines), Decimal("0.00"))
    if p.total != lines_sum:
        out.append(_f("R-COM-03", "calc_error", "$.total", "blocking",
                      f"O total declarado ({_money(p.total)} €) não é a soma das linhas ({_money(lines_sum)} €).",
                      proposal_total=_money(p.total), sum_of_line_totals=_money(lines_sum),
                      recomputed_total=_money(recomputed)))
    return out, recomputed


# ------------------------------------------------------------------ R-COM-04
def r_com_04_budget(p: Proposal, ev: RequestEvidence, recomputed_total: Decimal) -> list[Finding]:
    out: list[Finding] = []
    budget = p.client_budget
    if len(ev.budgets) == 1:
        (email_budget, quote), = ev.budgets.items()
        if p.client_budget is None or p.client_budget != email_budget:
            out.append(_f("R-COM-04", "semantic_misread", "$.client_budget", "fixable",
                          f"O email indica um orçamento de {_money(email_budget)} € («{quote}»), mas a proposta tem "
                          f"{'nenhum' if p.client_budget is None else _money(p.client_budget) + ' €'}.",
                          email_budget=_money(email_budget), email_excerpt=quote,
                          proposal_budget=None if p.client_budget is None else _money(p.client_budget)))
        budget = email_budget                       # the email is the source of truth
    if budget is not None and recomputed_total > budget:
        out.append(_f("R-COM-04", "budget_exceeded", "$.total", "fixable",
                      f"O total recalculado ({_money(recomputed_total)} €) excede o orçamento do cliente "
                      f"({_money(budget)} €) em {_money(recomputed_total - budget)} €.",
                      recomputed_total=_money(recomputed_total), proposal_total=_money(p.total),
                      client_budget=_money(budget), excess=_money(recomputed_total - budget)))
    return out


# ------------------------------------------------------------------ R-COM-05
def r_com_05_deadline(p: Proposal, ev: RequestEvidence, reference_date: dt.date) -> list[Finding]:
    """The deadline is mandatory only when the client states one; then it must be an absolute, valid date,
    equal to the email's and not before `reference_date`."""
    d = ev.deadline
    dates = d.dates
    quotes = {x.isoformat(): q for x, q in d.absolute}
    out: list[Finding] = []

    def f(sev: str, msg: str, **ev_) -> None:
        out.append(_f("R-COM-05", "invalid_deadline", "$.deadline", sev, msg, reference_date=reference_date.isoformat(),
                      proposal_deadline=p.deadline.isoformat() if p.deadline else None, **ev_))

    if d.invalid:
        f("needs_human", f"O email indica uma data impossível: «{d.invalid[0]}».", email_excerpts=list(d.invalid))
    if len(dates) > 1:
        f("needs_human", "O email indica vários prazos diferentes; não é possível escolher um com segurança.",
          email_dates=sorted(quotes))
    elif len(dates) == 1:
        (email_date,) = dates
        if email_date < reference_date:
            f("needs_human", f"O prazo pedido ({email_date.isoformat()}) é anterior à data de referência.",
              email_date=email_date.isoformat(), email_excerpt=quotes[email_date.isoformat()])
        elif p.deadline != email_date:
            f("fixable", f"O email pede {email_date.isoformat()} («{quotes[email_date.isoformat()]}»), mas a proposta "
              f"tem {p.deadline.isoformat() if p.deadline else 'nenhum prazo'}.",
              email_date=email_date.isoformat(), email_excerpt=quotes[email_date.isoformat()])
    elif p.deadline is not None:
        f("fixable", f"A proposta tem o prazo {p.deadline.isoformat()}, mas o email não contém nenhuma data absoluta "
          "que o suporte (data inventada ou derivada de uma expressão relativa).", email_relative=list(d.relative))
    else:
        relative = list(d.relative)
        if not relative and p.deadline_source_text:     # the email phrasing was not caught: check the quote
            q = deadline_evidence(norm(p.deadline_source_text))
            relative = list(q.relative) or ([p.deadline_source_text] if not q.dates else [])
        if relative:
            f("needs_human", f"O prazo do cliente não é uma data absoluta («{relative[0]}»); precisa de confirmação.",
              email_relative=relative, deadline_source_text=p.deadline_source_text)
    if p.deadline is not None and p.deadline < reference_date and not any(x.severity == "needs_human" for x in out):
        f("fixable", f"O prazo da proposta ({p.deadline.isoformat()}) é anterior à data de referência.")
    return out


# ------------------------------------------------------------------ R-COM-06
def r_com_06_ambiguities(p: Proposal, ev: RequestEvidence, world: World) -> list[Finding]:
    out = [_f("R-COM-06", "ambiguity_unflagged", f"$.ambiguities[{k}]", "needs_human",
              f"Ambiguidade declarada pelo produtor: {a}", declared_by_producer=True, ambiguity=a)
           for k, a in enumerate(p.ambiguities)]
    if not p.lines and not p.ambiguities:
        out.append(_f("R-COM-06", "ambiguity_unflagged", "$.lines", "needs_human",
                      "A proposta não tem linhas e não declara porquê: informação insuficiente para aprovar.",
                      declared_by_producer=False))
    # A per-unit service priced without the client ever stating how many units.
    for i, ln in enumerate(p.lines):
        svc = world.services.get(ln.service_id)
        if svc and svc.unidade_preco and not ev.unit_quantities.get(svc.unidade_preco):
            declared = [a for a in p.ambiguities if svc.unidade_preco in norm(a) or norm(ln.description) in norm(a)]
            if not declared:
                out.append(_f("R-COM-06", "ambiguity_unflagged", f"$.lines[{i}].quantity", "needs_human",
                              f"O email não indica a quantidade em {svc.unidade_preco} de «{svc.descricao}»; "
                              f"a proposta assume {ln.quantity} sem o declarar.", declared_by_producer=False,
                              service_id=ln.service_id, proposal_quantity=str(ln.quantity)))
    # The email both asks for and excludes the same service: no safe reading.
    by_service: dict[str, set[str]] = {}
    for m in ev.mentions:
        if (svc := world.service_for_tag(m.tag)):
            by_service.setdefault(svc.service_id, set()).add(m.status)
    for sid, st in sorted(by_service.items()):
        svc = world.services[sid]
        declared = [a for a in p.ambiguities if norm(svc.descricao) in norm(a) or svc.tipo in norm(a).replace(" ", "_")]
        if {"requested", "excluded"} <= st and not declared:
            out.append(_f("R-COM-06", "ambiguity_unflagged", "$.lines", "needs_human",
                          f"O email pede e exclui «{svc.descricao}» ({sid}) ao mesmo tempo; precisa de confirmação.",
                          declared_by_producer=False, service_id=sid))
    # A requested service that the catalogue does not offer, silently dropped.
    amb = " | ".join(norm(a) for a in p.ambiguities)
    seen = set()
    for m in ev.mentions:
        if m.status != "requested" or world.service_for_tag(m.tag) or m.tag in seen or m.pattern in amb:
            continue
        seen.add(m.tag)
        out.append(_f("R-COM-06", "ambiguity_unflagged", "$.requested_items", "needs_human",
                      f"O cliente pede algo que o catálogo não oferece («{m.pattern}») e a proposta não o declara.",
                      declared_by_producer=False, vocabulary_tag=m.tag, email_excerpt=m.clause))
    return out


# ------------------------------------------------------------------ all rules
def audit_proposal(p: Proposal, email: str, reference_date: dt.date, world: World) -> list[Finding]:
    """Run every rule in priority order and return all findings (the policy decides; see policy.py)."""
    ev = analyse_request(email, world)
    findings = r_com_01_services_exist(p, world)
    findings += r_com_02_requested_services(p, ev, world)
    financial, recomputed = r_com_03_financial(p, ev, world)
    findings += financial
    findings += r_com_04_budget(p, ev, recomputed)
    findings += r_com_05_deadline(p, ev, reference_date)
    findings += r_com_06_ambiguities(p, ev, world)
    return findings
