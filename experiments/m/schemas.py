"""Output schemas (Pydantic) for Experiment M tasks. The JSON Schema of each is sent in the prompt."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    descricao: str
    quantidade: float | None = None
    unidade: str | None = None


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    itens: list[Item]
    restricoes: list[str]
    orcamento_valor: float | None
    orcamento_moeda: str | None
    prazo_texto: str | None
    prazo_relativo: bool
    ambiguo: bool
    ambiguidades: list[str]


Label = Literal["correct", "wrong_service", "missing_item", "extra_item", "wrong_quantity", "constraint_violated"]
LABELS: tuple[str, ...] = ("correct", "wrong_service", "missing_item", "extra_item", "wrong_quantity",
                           "constraint_violated")


class Judgement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rotulo: Label
    item_afetado: str | None
    justificacao: str


TASKS = {
    # block -> (task, template file, schema model or None)
    "E": ("extract", "extract_v1.txt", Extraction),
    "I": ("extract", "extract_v1.txt", Extraction),
    "S": ("judge", "judge_v1.txt", Judgement),
    "P": ("generate", "generate_v1.txt", None),
}
