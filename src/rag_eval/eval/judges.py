"""LLM-as-judge evaluators: RAGAS faithfulness and Arize Phoenix faithfulness.

Both run against any OpenAI-compatible endpoint. The default is a local Ollama server, so
the whole eval is reproducible with no API key. The judge model is recorded with every result.

Hallucination definitions (an answer is a hallucination if...):
  * ragas:   RAGAS faithfulness < 0.5 (fewer than half its claims are supported by context)
  * phoenix: Phoenix FaithfulnessEvaluator labels it "unfaithful"
Abstentions ("I don't know") are not judged; they're reported separately as abstention rate.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass


@dataclass
class JudgeConfig:
    model: str = "mistral:latest"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"  # Ollama ignores it; the OpenAI client requires a value
    max_tokens: int = 1024
    ragas_threshold: float = 0.5


class Judges:
    def __init__(self, cfg: JudgeConfig) -> None:
        from openai import AsyncOpenAI
        from phoenix.evals import LLM
        from phoenix.evals.metrics.faithfulness import FaithfulnessEvaluator
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness

        self.cfg = cfg
        # One persistent loop: the async client binds to the loop it first runs on.
        self._loop = asyncio.new_event_loop()
        client = AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.api_key)
        ragas_llm = llm_factory(cfg.model, client=client, temperature=0, max_tokens=cfg.max_tokens)
        self._ragas = Faithfulness(llm=ragas_llm)
        phx_llm = LLM(provider="openai", model=cfg.model, base_url=cfg.base_url, api_key=cfg.api_key)
        self._phoenix = FaithfulnessEvaluator(llm=phx_llm, temperature=0.0)

    def ragas_faithfulness(self, question: str, answer: str, contexts: list[str]) -> dict:
        try:
            r = self._loop.run_until_complete(
                self._ragas.ascore(user_input=question, response=answer, retrieved_contexts=contexts)
            )
            v = float(r.value) if r.value is not None else math.nan
            return {"score": v, "error": None}
        except Exception as e:  # noqa: BLE001 — judge failures are recorded, never dropped
            return {"score": math.nan, "error": f"{type(e).__name__}: {str(e)[:200]}"}

    def phoenix_faithfulness(self, question: str, answer: str, contexts: list[str]) -> dict:
        try:
            s = self._phoenix.evaluate(
                {"input": question, "output": answer, "context": "\n\n".join(contexts)}
            )[0]
            return {"label": s.label, "score": s.score, "explanation": s.explanation, "error": None}
        except Exception as e:  # noqa: BLE001
            return {"label": None, "score": None, "explanation": None,
                    "error": f"{type(e).__name__}: {str(e)[:200]}"}

    def judge(self, question: str, answer: str, contexts: list[str]) -> dict:
        ragas = self.ragas_faithfulness(question, answer, contexts)
        phx = self.phoenix_faithfulness(question, answer, contexts)
        ragas_halluc = None if math.isnan(ragas["score"]) else ragas["score"] < self.cfg.ragas_threshold
        phx_halluc = None if phx["label"] is None else phx["label"] != "faithful"
        return {
            "ragas_faithfulness": ragas["score"],
            "ragas_error": ragas["error"],
            "ragas_hallucination": ragas_halluc,
            "phoenix_label": phx["label"],
            "phoenix_explanation": phx["explanation"],
            "phoenix_error": phx["error"],
            "phoenix_hallucination": phx_halluc,
        }


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Agreement between two binary raters, corrected for chance."""
    n = len(a)
    if n == 0 or n != len(b):
        return math.nan
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
