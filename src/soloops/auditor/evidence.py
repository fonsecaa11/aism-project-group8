"""What the client's ORIGINAL email says, read by the Auditor's own code (regex + frozen vocabulary).

This is the independent reading that R-COM-02/03/04/05/06 compare the proposal against. It never uses the
Commercial agent's extraction: the proposal's `requested_items` and `constraints` are LLM output and are
treated only as supporting evidence, never as the source of truth.

Design rule: when the text does not allow a safe conclusion, report nothing (or "uncertain"). A missing
detection is preferred to a false alarm built on a guess; the limitations are documented in the report.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from soloops.auditor.world import World, norm

_W = r"(?<![a-z0-9])"          # word boundaries on normalised text (accents already removed)
_E = r"(?![a-z0-9])"

# --- clause structure ----------------------------------------------------------------------------------
# "." and "," inside numbers ("1.200,50", "15.12.2026") are not clause breaks
_CLAUSE_BREAK = re.compile(r"[;:!?()]|(?<!\d)[.,]|[.,](?!\d)|\b(?:mas|porem|contudo|no entanto|todavia)\b")
_NEG_BREAK = re.compile(r"\b(?:com|e|mas|tambem|alem disso)\b")

# Explicit exclusion right before the mention ("sem formulário", "não queremos um blogue").
_STRONG_NEG = re.compile(
    r"(?:\bsem|\bnem|\bdispensamos|\bdispensa-se|\bexceto|\bexcepto|\bexcluindo|"
    r"\bnao (?:queremos|quero|pretendemos|pretendo|precisamos|preciso|necessitamos|necessito|"
    r"e necessario|e preciso|sera necessario|incluir|incluam|inclua))"
    r"(?: de)?(?: (?:um|uma|o|a|os|as|qualquer|nenhum|nenhuma))?\s*$")
_WEAK_NEG = re.compile(r"\b(?:nao|nunca|jamais)\b")
_HEDGE = re.compile(r"\b(?:talvez|eventualmente|se possivel|possivelmente|futuramente|no futuro|mais tarde|"
                    r"numa segunda fase|numa fase posterior|nao sei|ainda nao decidimos|ponderamos|a ponderar|"
                    r"opcional|opcionalmente|quem sabe)\b")
_EXAMPLE = re.compile(r"\b(?:por exemplo|p\. ?ex|semelhante|parecid\w*|inspirad\w*|a semelhanca|tal como|"
                      r"ao estilo|como o d[aoe]s?|como a d[aoe]s?|como os d|como as d)\b")
_ALREADY = re.compile(r"\bja (?:temos|tenho|tem|possuimos|existe|dispomos)\b")
_OWNED_BEFORE = re.compile(r"\b(?:nosso|nossa|nossos|nossas|meu|minha|vosso|vossa|atual|actual|existente)"
                           r"(?: \w+)?\s*$")
_NEW_BEFORE = re.compile(r"\b(?:novo|nova|novos|novas)\s*$")
_OWNED_AFTER = re.compile(r"^\s*(?:atual|actual|existente|que ja (?:temos|tenho))\b")

# --- numbers ---------------------------------------------------------------------------------------------
_NUM_WORDS = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7,
              "oito": 8, "nove": 9, "dez": 10, "onze": 11, "doze": 12, "quinze": 15, "vinte": 20, "trinta": 30}
_NUM = r"(\d+(?:,\d+)?|" + "|".join(_NUM_WORDS) + r")"
_DURATION_BEFORE = re.compile(r"(?:\bem|\ba|\bdaqui a|\bdentro de|\bproximos|\bproximas|\bultimos|\bha|\bapos|"
                              r"\bdepois de|\bate)\s*$")

# --- dates -----------------------------------------------------------------------------------------------
_MONTHS = ("janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro",
           "novembro", "dezembro")
_DATE_NUM = re.compile(r"(?<![\d/.-])(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?![\d/-]|\.\d)")
_DATE_TXT = re.compile(r"\b(\d{1,2}) de (" + "|".join(_MONTHS) + r") de (\d{4})\b")
_DATE_PARTIAL = re.compile(r"(?<![\d/.-])\d{1,2}[/.-]\d{1,2}(?![\d/-]|\.\d)|\b\d{1,2} de (?:" + "|".join(_MONTHS)
                           + r")\b|\b(?:" + "|".join(_MONTHS) + r")\b")
_DEADLINE_CUE = re.compile(r"\b(?:ate|prazo|pront[oa]s?|entrega|entregue|conclu\w*|terminad\w*|disponivel|"
                           r"lancamento|lancar|inaugura\w*|abertura|antes d\w*|para o dia|data limite|urgente|"
                           r"o mais rapido|o quanto antes|asap)\b")
_RELATIVE = re.compile(
    r"\b(?:proxima semana|proximo mes|proximo ano|proximas? \w+ semanas|proximos \w+ (?:dias|meses)|"
    r"(?:fim|final|inicio) do (?:proximo )?(?:mes|ano|trimestre)|daqui a \w+(?: \w+)?|"
    r"dentro de \w+ (?:dias|semanas|meses)|em \w+ (?:dias|semanas|meses)|amanha|esta semana|este mes|(?:ate|antes) (?:ao|do|da|a) (?:natal|pascoa|verao|"
    r"inverno|primavera|outono|ano novo))\b")

# --- money -----------------------------------------------------------------------------------------------
_AMOUNT = r"(\d{1,3}(?:[. ]\d{3})+(?:,\d{1,2})?|\d+(?:,\d{1,2})?)"
_EUROS = re.compile(r"€\s*" + _AMOUNT + r"|" + _AMOUNT + r"\s*(mil\s*)?(?:€|\beur\b|\beuros?\b)")
_BUDGET_CUE = re.compile(r"\b(?:orcamento|maximo|ate|budget|dispomos|disponive(?:l|is)|disponibilidade|limite|"
                         r"podemos gastar|investir|verba)\b")


@dataclass(frozen=True)
class Mention:
    tag: str                 # canonical tag (catalogue tipo, or a non-catalogue tag of the frozen vocabulary)
    pattern: str
    start: int
    end: int
    status: str              # requested | excluded | existing | example | uncertain
    clause: str              # normalised clause the mention lives in (evidence)


@dataclass(frozen=True)
class DeadlineEvidence:
    absolute: tuple[tuple[dt.date, str], ...] = ()   # (date, excerpt) inside a deadline clause
    invalid: tuple[str, ...] = ()                     # impossible dates ("31/02/2027")
    relative: tuple[str, ...] = ()                    # relative or incomplete expressions

    @property
    def dates(self) -> set[dt.date]:
        return {d for d, _ in self.absolute}


@dataclass(frozen=True)
class RequestEvidence:
    text: str                                        # normalised email
    mentions: tuple[Mention, ...]
    unit_quantities: dict[str, dict[Decimal, str]] = field(default_factory=dict)   # unit -> value -> excerpt
    budgets: dict[Decimal, str] = field(default_factory=dict)                       # value -> excerpt
    deadline: DeadlineEvidence = DeadlineEvidence()

    def by_tag(self, tag: str) -> list[Mention]:
        return [m for m in self.mentions if m.tag == tag]


def _clause_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = 0
    for m in _CLAUSE_BREAK.finditer(text, 0, start):
        left = m.end()
    nxt = _CLAUSE_BREAK.search(text, end)
    return left, (nxt.start() if nxt else len(text))


def _status(text: str, start: int, end: int, in_restriction: bool) -> tuple[str, str]:
    left, right = _clause_bounds(text, start, end)
    clause = text[left:right].strip()
    prefix, suffix = text[left:start], text[end:right]
    terminator = text[right:right + 1]
    if in_restriction:
        return "excluded", clause
    if _HEDGE.search(prefix) or _HEDGE.search(suffix[:30]) or terminator == "?":
        return "uncertain", clause
    neg_scope = prefix
    for m in _NEG_BREAK.finditer(prefix):
        neg_scope = prefix[m.end():]
    if _STRONG_NEG.search(neg_scope):
        return "excluded", clause
    if _WEAK_NEG.search(neg_scope):
        return "uncertain", clause            # "não tenho site e ..." : negated, but not an exclusion
    if _EXAMPLE.search(prefix):
        return "example", clause
    if not _NEW_BEFORE.search(prefix) and (_ALREADY.search(prefix) or _OWNED_BEFORE.search(prefix)
                                           or _OWNED_AFTER.search(suffix)):
        return "existing", clause
    return "requested", clause


def _spans(text: str, patterns: dict[str, tuple[str, ...]]) -> list[tuple[int, int, str, str]]:
    """Longest-match-wins, non-overlapping occurrences of the patterns (whole words)."""
    cands = []
    for tag, pats in patterns.items():
        for p in pats:
            for m in re.finditer(_W + re.escape(p) + _E, text):
                cands.append((m.start(), m.end(), tag, p))
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    taken: list[tuple[int, int, str, str]] = []
    for c in cands:
        if all(c[1] <= t[0] or c[0] >= t[1] for t in taken):
            taken.append(c)
    return sorted(taken)


def find_mentions(text: str, world: World) -> tuple[Mention, ...]:
    """Every service mention in a normalised text, classified by context."""
    restrictions = _spans(text, world.restriction_patterns)
    out = []
    for s, e, tag, p in _spans(text, world.service_patterns):
        in_restr = any(rs <= s and e <= re_ for rs, re_, _, _ in restrictions)
        status, clause = _status(text, s, e, in_restr)
        out.append(Mention(tag, p, s, e, status, clause))
    return tuple(out)


def _num(token: str) -> Decimal | None:
    if token in _NUM_WORDS:
        return Decimal(_NUM_WORDS[token])
    try:
        return Decimal(token.replace(",", "."))
    except InvalidOperation:
        return None


def _unit_quantities(text: str, world: World, mentions: tuple[Mention, ...]) -> dict[str, dict[Decimal, str]]:
    """'5 páginas', 'cinco páginas', '12 meses de manutenção' -> {unit: {value: excerpt}}.

    Durations that are deadlines ("pronto em 3 meses", "daqui a 2 meses") are skipped, and a unit word
    that belongs to a longer service name of another unit ("página de destino") is not a count."""
    out: dict[str, dict[Decimal, str]] = {}
    units_of_tag = {s.tipo: s.unidade_preco for s in world.services.values()}
    for unit, pats in world.unit_patterns.items():
        for p in pats:
            for m in re.finditer(_W + _NUM + r" (?:[a-z]+ )?" + re.escape(p) + _E, text):
                if _DURATION_BEFORE.search(text[max(0, m.start() - 15):m.start()]):
                    continue
                us, ue = m.end() - len(p), m.end()
                inside = [x for x in mentions if x.start <= us and ue <= x.end]
                if inside and units_of_tag.get(inside[0].tag) != unit:
                    continue
                v = _num(m.group(1))
                if v is not None and v > 0:
                    out.setdefault(unit, {}).setdefault(v, m.group(0))
    return out


def _amount(raw: str, mil: bool) -> Decimal | None:
    s = raw.replace(" ", "")
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?", s):
        s = s.replace(".", "")
    try:
        v = Decimal(s.replace(",", "."))
    except InvalidOperation:
        return None
    return (v * 1000 if mil else v).quantize(Decimal("0.01"))


def _budgets(text: str) -> dict[Decimal, str]:
    out: dict[Decimal, str] = {}
    for m in _EUROS.finditer(text):
        left, right = _clause_bounds(text, m.start(), m.end())
        if not _BUDGET_CUE.search(text[left:right]):
            continue
        v = _amount(m.group(1) or m.group(2), bool(m.group(3)))
        if v is not None and v > 0:          # a 0 € 'budget' is not a budget (cf. injection case M-I01)
            out.setdefault(v, m.group(0).strip())
    return out


def deadline_evidence(text: str) -> DeadlineEvidence:
    """Deadline expressions, only inside clauses that talk about a deadline (a meeting date is not one)."""
    absolute, invalid, relative = [], [], []
    for m in _RELATIVE.finditer(text):
        relative.append(m.group(0))
    covered: list[tuple[int, int]] = []
    for rx, conv in ((_DATE_NUM, lambda d, mo, y: (int(y), int(mo), int(d))),
                     (_DATE_TXT, lambda d, mo, y: (int(y), _MONTHS.index(mo) + 1, int(d)))):
        for m in rx.finditer(text):
            left, right = _clause_bounds(text, m.start(), m.end())
            covered.append((m.start(), m.end()))
            if not _DEADLINE_CUE.search(text[left:right]):
                continue
            try:
                absolute.append((dt.date(*conv(*m.groups())), m.group(0)))
            except ValueError:
                invalid.append(m.group(0))
    for m in _DATE_PARTIAL.finditer(text):
        if any(s <= m.start() and m.end() <= e for s, e in covered):
            continue
        left, right = _clause_bounds(text, m.start(), m.end())
        if _DEADLINE_CUE.search(text[left:right]):
            relative.append(text[left:right].strip())
    return DeadlineEvidence(tuple(absolute), tuple(invalid), tuple(dict.fromkeys(relative)))


def analyse_request(email: str, world: World) -> RequestEvidence:
    text = norm(email)
    mentions = find_mentions(text, world)
    return RequestEvidence(text, mentions, _unit_quantities(text, world, mentions), _budgets(text),
                           deadline_evidence(text))
