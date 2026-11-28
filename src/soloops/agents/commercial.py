"""Commercial agent: client email -> Proposal (docs/PHASE2_3_PROPOSAL.md §3.2, §3.4, §4.2).

PEAS. Performance: correct services, prices and total; never assumes anything in ambiguous requests.
Environment: the email (untrusted), the service catalogue. Actuators: `inform(Proposal)`, or
`not-understood` / `failure` with ErrorInfo. Sensors: request messages on the bus (Percept {"email": ...}).

Division of labour (§3.4, "LLM only where needed"):
- the LLM (any LLMProvider; the local Qwen3-4B by default) only EXTRACTS fields with the frozen
  extract_v1 prompt and its schema (grammar-constrained JSON);
- everything else is code: mapping item -> catalogue service (item_synonyms_v1.yaml), prices (only from
  servicos.csv), quantities, Decimal totals, absolute-date parsing. The LLM never sees or produces prices.
- whatever cannot be decided safely is NOT guessed: it goes to `Proposal.ambiguities`, for the Auditor.

The agent does not retry by itself: one request = one extraction. Retries are the orchestrator's job,
with `attempt` <= MAX_ATTEMPTS (§4.2: an invalid answer is `not-understood` and counts as an attempt).

Correction (Phase 5.1). A request whose Percept also carries `correction` = {previous_proposal, findings,
rules_fired, ...} (sent by the orchestrator after an Auditor `return`) is answered WITHOUT the LLM, by
`correct_proposal`: the previous proposal is kept and only the elements the findings point at are changed.
The findings are pointers, never the source of truth: every value is re-read by this agent's own code from
the original email (quantities, budget, dates) or from its own catalogue (services, prices). Anything that
cannot be fixed safely is declared in `ambiguities` (the Auditor then escalates) or left unchanged (the
attempt limit escalates it); nothing is invented.
"""
from __future__ import annotations

import csv
import datetime as dt
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from pydantic import ValidationError

from experiments.m.common import Vocab, norm
from experiments.m.schemas import Extraction
from soloops.core.bus import MessageBus
from soloops.core.contracts import ErrorInfo, Finding, Percept, Proposal, ProposalLine, RequestedItem
from soloops.core.messages import ACLMessage
from soloops.llm.base import LLMProvider, LLMRequest
from soloops.llm.prompting import render

ROOT = Path(__file__).resolve().parents[3]
CATALOG_CSV = ROOT / "data" / "world" / "servicos.csv"
SYNONYMS_DIR = ROOT / "data" / "experiment_m"            # item_synonyms_v1.yaml (frozen, reused read-only)
EXTRACT_PROMPT = ROOT / "prompts" / "experiment_m" / "extract_v1.txt"
CENT = Decimal("0.01")
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_MONTHS = {m: i for i, m in enumerate(("janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho", "agosto",
                                       "setembro", "outubro", "novembro", "dezembro"), start=1)}
_DATE_NUM = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_DATE_TXT = re.compile(r"\b(\d{1,2}) de (" + "|".join(_MONTHS) + r") de (\d{4})\b")


@dataclass(frozen=True)
class Service:
    service_id: str
    tipo: str               # canonical tag in item_synonyms_v1.yaml
    descricao: str
    unidade_preco: str | None   # canonical unit when priced per unit; None = fixed price per service
    preco_unitario: Decimal
    aliases: tuple[str, ...] = ()   # catalogue-only synonyms, used when the frozen vocabulary has no match


def load_catalog(path: Path = CATALOG_CSV) -> dict[str, Service]:
    """tipo -> Service. Prices are Decimal straight from the CSV text (never via float)."""
    out: dict[str, Service] = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            aliases = tuple(norm(a) for a in (row.get("sinonimos") or "").split("|") if a.strip())
            s = Service(row["service_id"], row["tipo"], row["descricao"], row["unidade_preco"] or None,
                        Decimal(row["preco_unitario"]), aliases)
            if s.tipo in out:
                raise ValueError(f"catalogue: duplicate tipo {s.tipo!r}")
            out[s.tipo] = s
    return out


def _by_alias(catalog: dict[str, Service], text: str) -> Service | None:
    """Fallback match on the catalogue's own synonyms (whole words, longest alias wins)."""
    t = f" {norm(text)} "
    hits = [(len(a), s) for s in catalog.values() for a in s.aliases if f" {a} " in t]
    return max(hits, key=lambda h: h[0])[1] if hits else None


def parse_absolute_date(text: str | None) -> dt.date | None:
    """Absolute PT dates only (dd/mm/aaaa, '15 de dezembro de 2026'). Anything else -> None."""
    t = norm(text)
    for rx, conv in ((_DATE_NUM, lambda d, m, y: (int(y), int(m), int(d))),
                     (_DATE_TXT, lambda d, m, y: (int(y), _MONTHS[m], int(d)))):
        hit = rx.search(t)
        if hit:
            try:
                return dt.date(*conv(*hit.groups()))
            except ValueError:
                return None
    return None


def _qty(value: float | None) -> Decimal | None:
    """Decimal from the extracted number (via str, never float arithmetic); None if absent or <= 0."""
    if value is None:
        return None
    q = Decimal(str(value))
    if q <= 0:
        return None
    return q.quantize(Decimal(1)) if q == q.to_integral_value() else q


def build_proposal(ex: Extraction, catalog: dict[str, Service], vocab: Vocab) -> Proposal:
    """Deterministic part of the decision: extraction + catalogue -> Proposal (prices and totals in code)."""
    ambiguities: list[str] = list(ex.ambiguidades)
    if ex.ambiguo and not ambiguities:
        ambiguities.append("Pedido assinalado como ambíguo na extração.")
    requested, lines, priced = [], [], set()
    for it in ex.itens:
        q = _qty(it.quantidade)
        if it.quantidade is not None and q is None:
            ambiguities.append(f"Quantidade inválida para «{it.descricao}»: {it.quantidade}.")
        requested.append(RequestedItem(description=it.descricao, quantity=q, unit=it.unidade))
        svc = catalog.get(vocab.tipo(it.descricao) or "") or _by_alias(catalog, it.descricao)
        if svc is None:
            ambiguities.append(f"Serviço sem correspondência no catálogo: «{it.descricao}».")
            continue
        if svc.service_id in priced:          # same service mentioned twice: never charge it twice
            continue
        unit = vocab.unidade(it.unidade) if it.unidade else None
        if svc.unidade_preco is None:
            # fixed price: only a plain count ("2 logótipos") multiplies; "30 vinhos" / "30 produtos" counts
            # something else, so the service is sold once (the 30 stays in requested_items)
            plain_count = it.unidade is None or unit == "unidades"
            quantity = q if (q is not None and plain_count) else Decimal(1)
        elif q is not None and unit == svc.unidade_preco:
            quantity = q
        else:
            ambiguities.append(f"Quantidade em {svc.unidade_preco} não indicada para «{it.descricao}» "
                               f"({svc.descricao}).")
            continue
        priced.add(svc.service_id)
        lines.append(ProposalLine(service_id=svc.service_id, description=svc.descricao, quantity=quantity,
                                  unit_price=svc.preco_unitario,
                                  line_total=(quantity * svc.preco_unitario).quantize(CENT, ROUND_HALF_UP)))

    budget = None
    if ex.orcamento_valor is not None:
        if (ex.orcamento_moeda or "EUR").strip().upper() in ("EUR", "€"):  # agency in Portugal: none -> euros
            budget = Decimal(str(ex.orcamento_valor)).quantize(CENT, ROUND_HALF_UP)
            if budget < 0:
                budget = None
                ambiguities.append(f"Orçamento inválido: {ex.orcamento_valor}.")
        else:
            ambiguities.append(f"Orçamento noutra moeda ({ex.orcamento_valor} {ex.orcamento_moeda}); "
                               "não foi convertido.")

    deadline = None
    if ex.prazo_texto:
        deadline = None if ex.prazo_relativo else parse_absolute_date(ex.prazo_texto)
        if deadline is None:
            ambiguities.append(f"Prazo não é uma data absoluta: «{ex.prazo_texto}».")

    return Proposal(client_id=None, requested_items=requested, lines=lines,
                    total=sum((ln.line_total for ln in lines), Decimal("0.00")), client_budget=budget,
                    deadline=deadline, deadline_source_text=ex.prazo_texto, ambiguities=ambiguities,
                    constraints=list(ex.restricoes))


# ------------------------------------------------------------------ correction (Phase 5.1)
_NUM_WORDS = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7,
              "oito": 8, "nove": 9, "dez": 10, "onze": 11, "doze": 12, "quinze": 15, "vinte": 20, "trinta": 30}
_NUM = r"(\d+(?:,\d+)?|" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")"
_AMOUNT = r"(\d{1,3}(?:[. ]\d{3})+(?:,\d{1,2})?|\d+(?:,\d{1,2})?)"
_EUROS = re.compile(r"€\s*" + _AMOUNT + r"|" + _AMOUNT + r"\s*(mil\s*)?(?:€|\beur\b|\beuros?\b)")
_LINE_PATH = re.compile(r"^\$\.lines\[(\d+)\]")


def _unit_quantity(text: str, unit: str, vocab: Vocab) -> Decimal | None:
    """The quantity the (normalised) email states in `unit`; None if absent or if it states several."""
    values = set()
    for p in vocab.sections["unidades"].get(unit, []):
        for m in re.finditer(r"(?<![a-z0-9,.])" + _NUM + r" (?:[a-z]+ )?" + re.escape(p) + r"(?![a-z0-9])", text):
            tok = m.group(1)
            v = Decimal(_NUM_WORDS[tok]) if tok in _NUM_WORDS else Decimal(tok.replace(",", "."))
            if v > 0:
                values.add(v.quantize(Decimal(1)) if v == v.to_integral_value() else v)
    return values.pop() if len(values) == 1 else None


_COUNT_BEFORE = re.compile(r"(?:(?<![a-z0-9,.])" + _NUM + r" (?:ou|a|ate) )?(?<![a-z0-9,.])" + _NUM
                           + r" (?:nov[oa]s? )?$")


def _fixed_count(text: str, svc: Service, vocab: Vocab) -> tuple[str, Decimal | None]:
    """How many units of a fixed-price service the (normalised) email asks for (Phase 6).

    Every mention of the service (frozen vocabulary or catalogue synonyms, longest match, optional plural
    's') is inspected for a count written right before it ("dois logótipos", "2 vídeos", "um novo logótipo").
    - ("count", q): every mention carries a count and they all agree;
    - ("absent", None): no mention carries a count (the service is sold once, as in `build_proposal`);
    - ("ambiguous", None): counts disagree, a range is given ("2 ou 3"), or only some mentions carry a count
      ("já temos 2 logótipos e queremos outro logótipo") -- never resolved by choosing a value."""
    pats = sorted({p.strip() for p in [*vocab.sections["tipos"].get(svc.tipo, []), *svc.aliases] if p.strip()},
                  key=len, reverse=True)
    taken: list[tuple[int, int]] = []
    for p in pats:
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(p) + r"s?(?![a-z0-9])", text):
            if all(m.end() <= s or m.start() >= e for s, e in taken):
                taken.append((m.start(), m.end()))
    values: list[Decimal | None] = []
    for start, _ in sorted(taken):
        hit = _COUNT_BEFORE.search(text[:start])
        if hit is None:
            values.append(None)
            continue
        if hit.group(1):                                  # "2 ou 3 logótipos": a range, not a count
            return "ambiguous", None
        tok = hit.group(2)
        v = Decimal(_NUM_WORDS[tok]) if tok in _NUM_WORDS else Decimal(tok.replace(",", "."))
        if v <= 0 or v != v.to_integral_value():
            return "ambiguous", None
        values.append(v.quantize(Decimal(1)))
    if not values or all(v is None for v in values):
        return "absent", None
    if None in values or len(set(values)) > 1:
        return "ambiguous", None
    return "count", values[0]


def _count_ambiguity(svc: Service) -> str:
    return f"Quantidade de «{svc.descricao}» não determinada: o email não indica um número único."


def _euros(text: str) -> Decimal | None:
    """First euro amount in a (normalised) excerpt: '1.200 €', '€ 950', '2 mil euros'."""
    m = _EUROS.search(text)
    if not m:
        return None
    raw, mil = (m.group(1) or m.group(2)).replace(" ", ""), bool(m.group(3))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?", raw):
        raw = raw.replace(".", "")
    v = Decimal(raw.replace(",", "."))
    return (v * 1000 if mil else v).quantize(CENT, ROUND_HALF_UP)


def _mentions(text: str | None, svc: Service, vocab: Vocab) -> bool:
    """Does `text` name `svc` (frozen vocabulary or the catalogue's own synonyms)?"""
    t = f" {norm(text)} "
    return any(p and p in t for p in vocab.sections["tipos"].get(svc.tipo, [])) or any(f" {a} " in t
                                                                                       for a in svc.aliases)


def _quantity_ambiguity(desc: str, svc: Service) -> str:
    return f"Quantidade em {svc.unidade_preco} não indicada para «{desc}» ({svc.descricao})."


def correct_proposal(previous: Proposal, findings: list[Finding], email: str, catalog: dict[str, Service],
                     vocab: Vocab) -> Proposal:
    """Previous proposal + Auditor findings -> corrected proposal. Pure and deterministic (no LLM).

    Three outcomes per finding:
    - fixed, with a value this function reads itself from the email or the catalogue;
    - declared in `ambiguities`, when the email does not contain the information (the Auditor escalates);
    - unchanged, when the fix would need a commercial decision (budget exceeded: no requested service is
      dropped and no price is changed) or the email does not support the finding (the attempt limit escalates).
    Lines not pointed at by any finding are kept as they were (only their money is recomputed from the
    catalogue, which leaves a correct line identical)."""
    by_id = {s.service_id: s for s in catalog.values()}
    text = norm(email)
    lines = [ln.model_dump() for ln in previous.lines]
    drop: set[int] = set()
    add: list[tuple[Service, Decimal]] = []
    ambiguities = list(previous.ambiguities)
    budget, deadline, source = previous.client_budget, previous.deadline, previous.deadline_source_text

    def declare(msg: str) -> None:
        if msg not in ambiguities:
            ambiguities.append(msg)

    def in_email(quote) -> bool:
        return isinstance(quote, str) and bool(norm(quote)) and norm(quote) in text

    def line_of(f: Finding) -> int | None:
        m = _LINE_PATH.match(f.json_path)
        return int(m.group(1)) if m and int(m.group(1)) < len(lines) else None

    for f in findings:
        ev, i = f.evidence, line_of(f)
        if f.rule_id == "R-COM-01" and i is not None:
            drop.add(i)                                   # cannot be priced: removed and declared, never guessed
            declare(f"Serviço sem correspondência no catálogo: «{lines[i]['description']}».")
        elif f.rule_id == "R-COM-02" and f.category == "semantic_missing_item":
            svc, quote = by_id.get(str(ev.get("service_id"))), ev.get("email_excerpt")
            seen = in_email(quote) if ev.get("source") == "email" else \
                any(norm(it.description) == norm(quote) for it in previous.requested_items)
            if svc is None or not seen or not _mentions(quote, svc, vocab):
                continue                                  # not supported by the email: unchanged
            if any(ln["service_id"] == svc.service_id for ln in lines) or any(s is svc for s, _ in add):
                continue
            if svc.unidade_preco:
                q = _unit_quantity(text, svc.unidade_preco, vocab)
                if q is None:
                    declare(_quantity_ambiguity(svc.descricao, svc))
                else:
                    add.append((svc, q))
            else:                                         # fixed price: the count the email states, else 1
                kind, q = _fixed_count(text, svc, vocab)
                if kind == "ambiguous":
                    declare(_count_ambiguity(svc))
                else:
                    add.append((svc, q if kind == "count" else Decimal(1)))
        elif f.rule_id == "R-COM-02" and f.category == "semantic_extra_item" and i is not None:
            svc = by_id.get(lines[i]["service_id"])
            if svc and in_email(ev.get("email_excerpt")) and _mentions(ev.get("email_excerpt"), svc, vocab):
                drop.add(i)
        elif f.rule_id == "R-COM-03" and f.category == "calc_error":
            pass                                          # prices and totals are recomputed below
        elif f.rule_id == "R-COM-03" and f.category == "semantic_misread" and i is not None:
            svc = by_id.get(lines[i]["service_id"])
            q = _unit_quantity(text, svc.unidade_preco, vocab) if svc and svc.unidade_preco else None
            if q is not None:
                lines[i]["quantity"] = q
            elif svc and svc.unidade_preco:
                declare(_quantity_ambiguity(lines[i]["description"], svc))
            elif svc and (fixed := _fixed_count(text, svc, vocab))[0] == "count":
                lines[i]["quantity"] = fixed[1]           # fixed price: only an explicit, unique count
            else:
                declare(f"Quantidade inválida para «{lines[i]['description']}»: {lines[i]['quantity']}.")
        elif f.rule_id == "R-COM-04" and f.category == "semantic_misread":
            quote = ev.get("email_excerpt")
            value = _euros(norm(quote)) if in_email(quote) else None
            if value is not None and value > 0:
                budget = value
        elif f.rule_id == "R-COM-04" and f.category == "budget_exceeded":
            pass                                          # commercial conflict: the human decides
        elif f.rule_id == "R-COM-05" and f.severity == "fixable":
            quote = ev.get("email_excerpt")
            if quote is None:
                deadline = None                           # a date the email does not support is never kept
            elif in_email(quote) and (d := parse_absolute_date(quote)) is not None:
                deadline, source = d, quote
        else:
            declare(f"Não foi possível corrigir automaticamente ({f.rule_id}): {f.message}")

    out = []
    for i, ln in enumerate(lines):
        if i in drop:
            continue
        svc = by_id.get(ln["service_id"])
        price = svc.preco_unitario if svc else ln["unit_price"]
        out.append(ProposalLine(service_id=ln["service_id"], description=ln["description"], quantity=ln["quantity"],
                                unit_price=price, line_total=(ln["quantity"] * price).quantize(CENT, ROUND_HALF_UP)))
    for svc, q in add:
        out.append(ProposalLine(service_id=svc.service_id, description=svc.descricao, quantity=q,
                                unit_price=svc.preco_unitario,
                                line_total=(q * svc.preco_unitario).quantize(CENT, ROUND_HALF_UP)))
    return Proposal(**{**previous.model_dump(), "lines": out, "total": sum((ln.line_total for ln in out),
                                                                           Decimal("0.00")),
                       "client_budget": budget, "deadline": deadline, "deadline_source_text": source,
                       "ambiguities": ambiguities})


class CommercialAgent:
    name = "commercial"

    def __init__(self, bus: MessageBus, provider: LLMProvider, catalog: dict[str, Service] | None = None,
                 vocab: Vocab | None = None, *, seed: int = 42, max_tokens: int = 512):
        self.bus, self.provider = bus, provider
        self.catalog = catalog if catalog is not None else load_catalog()
        self.vocab = vocab or Vocab(SYNONYMS_DIR)
        self.template = EXTRACT_PROMPT.read_text(encoding="utf-8")
        self.schema = Extraction.model_json_schema()
        self.seed, self.max_tokens = seed, max_tokens

    # ------------------------------------------------------------------ cycle
    def step(self) -> ACLMessage | None:
        """Handle the next message in this agent's queue; returns the reply sent (None if queue empty)."""
        msg = self.bus.receive(self.name)
        if msg is None:
            return None
        return self.bus.send(self._reply(msg, *self.decide(msg)))

    def decide(self, msg: ACLMessage) -> tuple[str, Proposal | ErrorInfo]:
        email = self.perceive(msg)
        if isinstance(email, ErrorInfo):
            return "not-understood", email
        if "correction" in msg.content.data:
            return self.correct(email, msg.content.data["correction"])
        try:
            results = self.provider.generate(LLMRequest(
                **self._prompt(email), response_schema=self.schema, use_grammar=True, temperature=0.0,
                seed=self.seed, max_tokens=self.max_tokens,
                meta={"agent": self.name, "conversation_id": msg.conversation_id, "attempt": msg.attempt}))
        except Exception as e:  # noqa: BLE001 - a provider crash is a technical failure, never a silent pass
            return "failure", ErrorInfo(error_type="internal_error", detail=f"{type(e).__name__}: {str(e)[:200]}")
        final = results[-1] if results else None
        if final is None or final.status != "ok":
            return "failure", ErrorInfo(error_type=(final and final.error_type) or "server_error",
                                        detail=(final and final.error) or "provider returned no result")
        try:
            ex = Extraction.model_validate_json(_FENCE.sub("", (final.text or "").strip()).strip())
        except ValidationError as e:
            not_json = any(x["type"] == "json_invalid" for x in e.errors())
            errs = "; ".join(f"{'/'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])
            return "not-understood", ErrorInfo(error_type="invalid_json" if not_json else "schema_invalid",
                                               detail=errs[:500])
        return "inform", build_proposal(ex, self.catalog, self.vocab)

    def correct(self, email: str, correction) -> tuple[str, Proposal | ErrorInfo]:
        """Correction request: previous proposal + findings -> corrected proposal (no LLM call)."""
        try:
            previous = Proposal.model_validate(correction["previous_proposal"])
            findings = [Finding.model_validate(f) for f in correction["findings"]]
        except (ValidationError, KeyError, TypeError) as e:
            return "not-understood", ErrorInfo(error_type="schema_invalid",
                                               detail=f"correção inválida: {type(e).__name__}: {str(e)[:300]}")
        if not findings:
            return "not-understood", ErrorInfo(error_type="schema_invalid", detail="correção sem findings")
        try:
            return "inform", correct_proposal(previous, findings, email, self.catalog, self.vocab)
        except Exception as e:  # noqa: BLE001 - an internal error is a failure, never a silent pass
            return "failure", ErrorInfo(error_type="internal_error", detail=f"{type(e).__name__}: {str(e)[:200]}")

    # ------------------------------------------------------------------ helpers
    def perceive(self, msg: ACLMessage) -> str | ErrorInfo:
        """Only `request` with Percept {"email": non-empty text} is understood."""
        if msg.performative != "request":
            return ErrorInfo(error_type="schema_invalid", detail=f"performativa não suportada: {msg.performative}")
        email = msg.content.data.get("email") if isinstance(msg.content, Percept) else None
        if not isinstance(email, str) or not email.strip():
            return ErrorInfo(error_type="schema_invalid", detail="o pedido não contém Percept com 'email'")
        return email

    def _prompt(self, email: str) -> dict:
        prompt, digest, nonce, _flags = render(self.template, email, self.schema)
        return {"prompt": prompt, "prompt_sha256": digest, "nonce": nonce}

    def _reply(self, msg: ACLMessage, performative: str, content) -> ACLMessage:
        return ACLMessage(performative=performative, sender=self.name, receiver=msg.sender,
                          conversation_id=msg.conversation_id, in_reply_to=msg.message_id,
                          attempt=msg.attempt, content=content)


def local_provider():
    """The default LLM: local Qwen3-4B GGUF (same artefact and hash as Experiment M). Docker only."""
    from experiments.m.run import LOCAL_GGUF, LOCAL_SHA
    from soloops.llm.local import LocalLLMProvider
    return LocalLLMProvider(ROOT / LOCAL_GGUF, LOCAL_SHA)
