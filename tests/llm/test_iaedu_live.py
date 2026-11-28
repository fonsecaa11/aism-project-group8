"""AT-12 (manual, live): one synthetic request through IAEduProvider. Counts toward the daily limit.
Run inside the experiment-m container:  pytest -m live -o addopts="" tests/llm/test_iaedu_live.py"""
import os

import pytest

from soloops.llm.base import LLMRequest
from soloops.llm.iaedu import IAEduConfig, IAEduProvider


@pytest.mark.live
def test_live_single_request(tmp_path):
    if not os.environ.get("IAEDU_API_KEY"):
        pytest.skip("IAEDU_API_KEY not set")
    p = IAEduProvider(IAEduConfig.from_env(budget_file="results/experiment_m/iaedu_budget.json"))
    res = p.generate(LLMRequest(prompt="Responde apenas com a palavra: olá", prompt_sha256="live",
                                meta={"run_id": "liveAT12", "case_id": "AT12", "task": "smoke", "rep": 1}))
    assert res[-1].status == "ok" and res[-1].model_reported == "gpt-5.5"
    assert os.environ["IAEDU_API_KEY"] not in res[-1].model_dump_json()
