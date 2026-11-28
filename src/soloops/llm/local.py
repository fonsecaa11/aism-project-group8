"""Local provider: llama-cpp-python + GGUF (Qwen3-4B Q4_K_M), CPU only."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from soloops.llm.base import LLMRequest, LLMResult, ProviderCaps
from soloops.llm.iaedu import now_iso

NO_THINK = " /no_think"  # disables Qwen3's reasoning mode; documented execution difference (plan §3.4)


class LocalLLMProvider:
    name = "local"
    caps = ProviderCaps(grammar_json=True, seed=True, temperature=True, server_state=False, model_select=True)

    def __init__(self, model_path: str | Path, model_sha256: str, *, n_ctx: int = 4096, n_threads: int = 4,
                 n_batch: int = 512, total_timeout_s: float = 300.0, expected_model: str = "qwen3-4b-q4km"):
        from llama_cpp import Llama  # imported here so other modules never depend on llama_cpp

        self.model_path = Path(model_path)
        self.expected_model = expected_model
        self.artifact = f"{expected_model}@sha256:{model_sha256}"
        self.total_timeout_s = total_timeout_s
        t = time.perf_counter()
        self.llm = Llama(model_path=str(self.model_path), n_ctx=n_ctx, n_threads=n_threads,
                         n_threads_batch=n_threads, n_batch=n_batch, seed=0, verbose=False)
        self.load_s = round(time.perf_counter() - t, 2)
        self.reported = self.llm.metadata.get("general.name") or self.llm.metadata.get("general.architecture")
        self.params_base = {"n_ctx": n_ctx, "n_threads": n_threads, "n_batch": n_batch}

    @staticmethod
    def file_sha256(path: str | Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def generate(self, req: LLMRequest) -> list[LLMResult]:
        kw = {"temperature": req.temperature, "max_tokens": req.max_tokens, "seed": req.seed, "stream": True}
        if req.use_grammar and req.response_schema is not None:
            kw["response_format"] = {"type": "json_object", "schema": req.response_schema}
        params = {**self.params_base, "temperature": req.temperature, "seed": req.seed,
                  "max_tokens": req.max_tokens, "grammar": bool(kw.get("response_format"))}
        self.llm.reset()  # fresh context per execution (no state carried between cases/repetitions)
        ts0, t0 = now_iso(), time.perf_counter()
        ttft, parts, error_type, error = None, [], None, None
        try:
            for chunk in self.llm.create_chat_completion(
                    messages=[{"role": "user", "content": req.prompt + NO_THINK}], **kw):
                delta = chunk["choices"][0]["delta"].get("content")
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(delta)
        except Exception as e:  # noqa: BLE001 - any runtime failure of the local model
            error_type, error = "server_error", f"{type(e).__name__}: {str(e)[:300]}"
        total = time.perf_counter() - t0
        if error_type is None and total > self.total_timeout_s:
            error_type, error = "total_timeout", f"{total:.1f}s > {self.total_timeout_s}s"
        text = "".join(parts)
        # strip an (empty) reasoning block if the template still emits one
        if "</think>" in text:
            text = text.split("</think>", 1)[1].lstrip()
        return [LLMResult(provider="local", model_expected=self.expected_model, model_reported=self.reported,
                          model_artifact=self.artifact, attempt=1, status="ok" if error_type is None else "failure",
                          error_type=error_type, error=error, ts_start=ts0, ts_end=now_iso(),
                          ttft_s=round(ttft, 3) if ttft else None, total_s=round(total, 3), text=text,
                          params=params)]
