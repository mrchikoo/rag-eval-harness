"""Grounded answer generation with a local Ollama model (no API key needed).

Uses Ollama structured outputs (JSON schema) so the answer and its citations come back
machine-parseable, then validates citation numbers against the passages actually shown.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import asdict, dataclass

from rag_eval.eval.qa_metrics import ABSTAIN

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered passages provided. "
    "Give the shortest possible answer: a name, a number, a date, a short phrase, or yes/no. "
    "Do not explain. "
    f'If the passages do not contain the answer, set answer to exactly "{ABSTAIN}". '
    "In citations, list the numbers of the passages that support your answer."
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "citations"],
}


@dataclass
class Generation:
    answer: str
    citations: list[str]      # doc ids, validated
    raw: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    parse_ok: bool

    def to_dict(self) -> dict:
        return asdict(self)


def format_passages(passages: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"[{i}] {title}\n{text}" for i, (title, text) in enumerate(passages, 1))


class OllamaGenerator:
    def __init__(
        self,
        model: str = "llama3.2:3b",
        temperature: float = 0.0,
        seed: int = 42,
        num_ctx: int = 4096,
        max_tokens: int = 128,
        base_url: str = "http://localhost:11434",
        timeout_s: int = 180,
    ) -> None:
        self.model = model
        self.options = {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": max_tokens,
        }
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def build_messages(self, question: str, passages: list[tuple[str, str]]) -> list[dict]:
        user = f"Passages:\n\n{format_passages(passages)}\n\nQuestion: {question}"
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def generate(self, question: str, passages: list[tuple[str, str]]) -> Generation:
        body = {
            "model": self.model,
            "messages": self.build_messages(question, passages),
            "format": ANSWER_SCHEMA,
            "stream": False,
            "options": self.options,
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out = json.loads(resp.read())
        latency_ms = (time.perf_counter() - t0) * 1000

        raw = out.get("message", {}).get("content", "")
        answer, cited, parse_ok = parse_answer(raw, len(passages))
        return Generation(
            answer=answer,
            citations=[passages[i - 1][0] for i in cited],
            raw=raw,
            prompt_tokens=int(out.get("prompt_eval_count", 0)),
            completion_tokens=int(out.get("eval_count", 0)),
            latency_ms=latency_ms,
            parse_ok=parse_ok,
        )


def parse_answer(raw: str, n_passages: int) -> tuple[str, list[int], bool]:
    """Return (answer, valid 1-based citation indices, parsed_ok). Never raises."""
    try:
        obj = json.loads(raw)
        answer = str(obj.get("answer", "")).strip()
        cites = obj.get("citations", []) or []
        valid = []
        for c in cites:
            try:
                c = int(c)
            except (TypeError, ValueError):
                continue
            if 1 <= c <= n_passages and c not in valid:
                valid.append(c)
        return answer, valid, True
    except (json.JSONDecodeError, AttributeError):
        return raw.strip(), [], False
