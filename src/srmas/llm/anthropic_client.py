"""Claude client (official `anthropic` SDK) with structured JSON outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import anthropic

from .base import LLM, LLMResult, Oracle, UnusableResponse

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_api_key() -> str | None:
    """ANTHROPIC_API_KEY if set, else ./api.txt at the project root (gitignored)."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    path = PROJECT_ROOT / "api.txt"
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


class AnthropicLLM(LLM):
    def __init__(self, model: str | None = None, effort: str = "low",
                 max_tokens: int = 8000, cache_dir: str | Path | None = None):
        super().__init__(cache_dir=cache_dir)
        self.model = model or os.environ.get("SRMAS_MODEL", "claude-haiku-5-5")
        self.name = self.model
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(api_key=load_api_key(), max_retries=8)

    def _call(self, system: str, user: str, schema: dict[str, Any],
              oracle: Oracle | None) -> LLMResult:
        # The raw response says how many times the client retried (rate limits, overload) and how
        # long the request that answered took, so a wait for the provider is not counted as the
        # model's time.
        raw = self.client.messages.with_raw_response.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        )
        response = raw.parse()
        timing = {"retries": int(raw.retries_taken), "attempt_s": raw.elapsed.total_seconds()}
        usage = response.usage
        served_by = str(getattr(response, "model", "") or "")
        if response.stop_reason == "refusal":
            return LLMResult({}, usage.input_tokens, usage.output_tokens, refused=True, served_by=served_by,
                             **timing)
        if response.stop_reason == "max_tokens":
            raise UnusableResponse(f"{self.model} hit max_tokens={self.max_tokens}", usage.input_tokens,
                                   usage.output_tokens, timing["attempt_s"], timing["retries"], served_by)
        text = next((b.text for b in response.content if b.type == "text"), None)
        try:
            data = json.loads(text) if text is not None else None
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            raise UnusableResponse(f"{self.model} answered without a JSON object", usage.input_tokens,
                                   usage.output_tokens, timing["attempt_s"], timing["retries"], served_by)
        return LLMResult(data, usage.input_tokens, usage.output_tokens, served_by=served_by, **timing)
