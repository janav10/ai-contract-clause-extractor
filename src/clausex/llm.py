"""LLM-based clause extraction (Anthropic Claude or OpenAI).

The model reads the full contract and returns, for each clause, whether it is
present and the exact sentences that contain it. Every quote is then checked
against the contract text ("grounding"): quotes the model invented or
paraphrased are dropped, so the tool never shows text that isn't in the contract.

Set ANTHROPIC_API_KEY (default provider) or OPENAI_API_KEY and run:
    python -m clausex.cli llm --provider anthropic
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from .config import CACHE_DIR, CLAUSES, CLAUSE_NAMES
from .data import Contract
from .metrics import Prediction

DEFAULT_MODELS = {
    "anthropic": os.getenv("CLAUSEX_ANTHROPIC_MODEL", "claude-haiku-5-5"),
    "openai": os.getenv("CLAUSEX_OPENAI_MODEL", "gpt-4o-mini"),
}
MAX_CONTRACT_CHARS = 300_000  # ~75k tokens; longer contracts are truncated

SYSTEM_PROMPT = (
    "You are a meticulous contract review assistant working for a law firm. "
    "You identify specific clause types in commercial contracts and quote them verbatim. "
    "Never paraphrase or invent text. If a clause is not in the contract, say so."
)


def build_prompt(contract_text: str, clauses: list[str] = CLAUSE_NAMES) -> str:
    clause_list = "\n".join(f'- "{c}": {CLAUSES[c]["description"]}' for c in clauses)
    schema = ",\n".join(f'  "{c}": {{"present": true|false, "quotes": ["..."]}}' for c in clauses)
    return (
        "Review the contract below and find each of these clause types:\n"
        f"{clause_list}\n\n"
        "Rules:\n"
        "1. quotes must be copied EXACTLY from the contract (same words, same order). "
        "Quote the full sentence(s) that contain the clause, at most 3 quotes per clause.\n"
        "2. If a clause is not present, set present to false and quotes to [].\n"
        "3. Respond with JSON only, in exactly this shape:\n"
        f"{{\n{schema}\n}}\n\n"
        f"<contract>\n{contract_text[:MAX_CONTRACT_CHARS]}\n</contract>"
    )


def parse_response(raw: str, clauses: list[str] = CLAUSE_NAMES) -> dict[str, dict]:
    """Extract the JSON object from a model reply, tolerating code fences or extra prose."""
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        raise ValueError("No JSON object in model response")
    data = json.loads(match.group(0))
    out = {}
    for c in clauses:
        item = data.get(c) or {}
        quotes = [q for q in item.get("quotes", []) if isinstance(q, str) and q.strip()]
        out[c] = {"present": bool(item.get("present")), "quotes": quotes}
    return out


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def ground_quotes(quotes: list[str], contract_text: str) -> list[str]:
    """Keep only quotes that actually appear in the contract (whitespace/case-insensitive)."""
    norm_text = _normalize(contract_text)
    return [q for q in quotes if _normalize(q) and _normalize(q) in norm_text]


class LLMExtractor:
    def __init__(self, provider: str = "anthropic", model: str | None = None,
                 clauses: list[str] = CLAUSE_NAMES, cache_dir: Path = CACHE_DIR, client=None):
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self.clauses = clauses
        self.cache_dir = cache_dir
        self.client = client or self._make_client()

    def _make_client(self):
        if self.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic()
        if self.provider == "openai":
            import openai
            return openai.OpenAI()
        raise ValueError(f"Unknown provider: {self.provider}")

    def _call(self, prompt: str) -> str:
        if self.provider == "anthropic":
            msg = self.client.messages.create(
                model=self.model, max_tokens=4000, temperature=0, system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content

    def _cache_path(self, contract: Contract) -> Path:
        key = hashlib.sha1(f"{self.provider}|{self.model}|{contract.title}".encode()).hexdigest()[:16]
        return self.cache_dir / f"{key}.json"

    def raw_extract(self, contract: Contract) -> dict[str, dict]:
        """Call the model once per contract; responses are cached so reruns cost nothing."""
        path = self._cache_path(contract)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        result = parse_response(self._call(build_prompt(contract.text, self.clauses)), self.clauses)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"title": contract.title, **result}, indent=1), encoding="utf-8")
        return result

    def predict(self, contract: Contract) -> dict[str, Prediction]:
        raw = self.raw_extract(contract)
        preds = {}
        for c in self.clauses:
            grounded = ground_quotes(raw.get(c, {}).get("quotes", []), contract.text)
            preds[c] = Prediction(present=bool(raw.get(c, {}).get("present")) and bool(grounded),
                                  extracted=grounded)
        return preds
