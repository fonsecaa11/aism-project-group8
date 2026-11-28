"""The Auditor's own read-only view of the world: service catalogue and canonical vocabulary.

Deliberately independent from the Commercial agent (§6.1 "não reutiliza funções dos produtores"): the
CSV and the frozen item_synonyms_v1.yaml are read here again, with the Auditor's own code.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CATALOG_CSV = ROOT / "data" / "world" / "servicos.csv"
SYNONYMS_YAML = ROOT / "data" / "experiment_m" / "item_synonyms_v1.yaml"   # frozen; read-only

# Catalogue aliases the Auditor does NOT use to detect requests in an email: too generic to be evidence
# on their own ("temos uma loja física" is not a request for an online shop). The frozen vocabulary still
# covers the specific forms ("loja online", "loja virtual").
AMBIGUOUS_ALIASES = frozenset({"loja"})


def norm(text: str | None) -> str:
    """Lower case, no accents, single spaces (accent-insensitive matching on PT-PT text)."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKD", str(text).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t).strip()


@dataclass(frozen=True)
class CatalogService:
    service_id: str
    tipo: str
    descricao: str
    unidade_preco: str | None      # None = fixed price per service
    preco_unitario: Decimal


@dataclass(frozen=True)
class World:
    services: dict[str, CatalogService]          # service_id -> service
    by_tipo: dict[str, CatalogService]           # tipo -> service
    service_patterns: dict[str, tuple[str, ...]]  # tag -> normalised patterns (catalogue AND non-catalogue tags)
    unit_patterns: dict[str, tuple[str, ...]]     # unit tag -> normalised patterns
    restriction_patterns: dict[str, tuple[str, ...]]

    def service_for_tag(self, tag: str | None) -> CatalogService | None:
        return self.by_tipo.get(tag or "")


def load_world(catalog_csv: Path = CATALOG_CSV, synonyms_yaml: Path = SYNONYMS_YAML) -> World:
    services: dict[str, CatalogService] = {}
    aliases: dict[str, list[str]] = {}
    with Path(catalog_csv).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            s = CatalogService(row["service_id"].strip(), row["tipo"].strip(), row["descricao"].strip(),
                               (row["unidade_preco"] or "").strip() or None, Decimal(row["preco_unitario"].strip()))
            if s.service_id in services:
                raise ValueError(f"catalogue: duplicate service_id {s.service_id!r}")
            services[s.service_id] = s
            aliases[s.tipo] = [norm(a) for a in (row.get("sinonimos") or "").split("|")
                               if a.strip() and norm(a) not in AMBIGUOUS_ALIASES]
    by_tipo = {s.tipo: s for s in services.values()}
    if len(by_tipo) != len(services):
        raise ValueError("catalogue: duplicate tipo")

    voc = yaml.safe_load(Path(synonyms_yaml).read_text(encoding="utf-8"))

    def section(name: str) -> dict[str, tuple[str, ...]]:
        return {tag: tuple(sorted({norm(p) for p in pats if norm(p)}, key=len, reverse=True))
                for tag, pats in voc[name].items()}

    service_patterns = section("tipos")
    for tipo, extra in aliases.items():
        service_patterns[tipo] = tuple(sorted(set(service_patterns.get(tipo, ())) | set(extra), key=len,
                                              reverse=True))
    return World(services, by_tipo, service_patterns, section("unidades"), section("restricoes"))
