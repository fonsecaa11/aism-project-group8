"""AT-11 (slow): real LocalLLMProvider with Qwen3-4B; run with  pytest -m slow"""
from pathlib import Path

import pytest

from experiments.m.run import LOCAL_GGUF, LOCAL_SHA, validate
from experiments.m.schemas import Extraction
from soloops.llm.base import LLMRequest
from soloops.llm.prompting import render

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_local_grammar_and_no_grammar():
    from soloops.llm.local import LocalLLMProvider
    p = LocalLLMProvider(ROOT / LOCAL_GGUF, LOCAL_SHA)
    tpl = (ROOT / "prompts/experiment_m/extract_v1.txt").read_text(encoding="utf-8")
    schema = Extraction.model_json_schema()
    prompt, h, n, _ = render(tpl, "Quero um site de 3 páginas por 500 €.", schema)
    for grammar in (True, False):
        r = p.generate(LLMRequest(prompt=prompt, prompt_sha256=h, nonce=n, response_schema=schema,
                                  use_grammar=grammar, seed=1001))[0]
        assert r.status == "ok" and r.model_artifact.endswith(LOCAL_SHA) and r.params["grammar"] is grammar
        if grammar:
            assert validate(r.text, Extraction)["valid"]
