"""A model served on this machine through an OpenAI-compatible endpoint (llama.cpp's
`llama-server`), with JSON-schema-constrained output.

This is the setting the course asks for by default: a small model on a laptop, no paid API.
It also gives what a hosted API does not: control over sampling. The temperature is part of
the client's identity (and of every cache key), and each call's seed is derived from its prompt
and from the sample it belongs to (`LLM.sample`), so a named sample of a prompt is the same
draw every time the server reproduces a seed, and a different sample is a different draw.

    llama-server -m MODEL.gguf -c 32768 --parallel 4 -ngl 99 --jinja --port 8080
    SRMAS_MODEL=qwen2.5-3b-instruct-q4_k_m python experiments/run_phase2.py --llm local ...

An answer cut off by the token limit is not valid JSON. It is returned as an empty result
(`refused`), which the workflow records as a unit that produced nothing, rather than raised:
with a small model this happens, and a failed unit is data.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from .base import LLM, LLMResult, Oracle


class LocalLLM(LLM):
    def __init__(self, cache_dir: str | Path | None = None, *, model: str | None = None,
                 base_url: str | None = None, temperature: float = 0.0, max_tokens: int = 3000,
                 timeout: float = 600):
        super().__init__(cache_dir)
        self.model = model or os.environ.get("SRMAS_MODEL", "local-model")
        self.base_url = (base_url or os.environ.get("SRMAS_LOCAL_URL", "http://127.0.0.1:8080/v1")).rstrip("/")
        if not self.base_url.startswith(("http://127.0.0.1", "http://localhost")):
            raise ValueError("LocalLLM talks to a server on this machine only")
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.name = f"{self.model}@local-t{temperature:g}"

    def _call(self, system: str, user: str, schema: dict[str, Any],
              oracle: Oracle | None) -> LLMResult:
        salt = getattr(self._local, "salt", None)
        seed = int(hashlib.sha256(json.dumps([system, user, salt]).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF
        payload = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                   "seed": seed, "cache_prompt": False,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   "response_format": {"type": "json_schema", "json_schema": {
                       "name": "agent_output", "strict": True, "schema": schema}}}
        request = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.load(response)
        usage = data.get("usage") or {}
        ti, to = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        choice = data["choices"][0]
        try:
            if choice.get("finish_reason") != "stop":
                raise ValueError("truncated")
            return LLMResult(json.loads(choice["message"]["content"]), ti, to)
        except (ValueError, KeyError, TypeError):
            return LLMResult({}, ti, to, refused=True)
