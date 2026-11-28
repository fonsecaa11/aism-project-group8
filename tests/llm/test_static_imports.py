"""AT-01: experiment code reaches LLMs only through LLMProvider implementations."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {ROOT / "src/soloops/llm/local.py", ROOT / "src/soloops/llm/iaedu.py"}
FORBIDDEN = re.compile(r"^\s*(import|from)\s+(llama_cpp|http\.client|urllib\.request|requests|httpx)\b", re.M)


def test_only_providers_touch_llm_runtimes():
    offenders = []
    for base in ("src", "experiments"):
        for p in (ROOT / base).rglob("*.py"):
            if p in ALLOWED:
                continue
            if FORBIDDEN.search(p.read_text(encoding="utf-8")):
                offenders.append(str(p.relative_to(ROOT)))
    assert offenders == []
