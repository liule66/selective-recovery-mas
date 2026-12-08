"""Deterministic mock LLM: returns whatever the agent's oracle computes.

Each agent passes an oracle that produces the "ideal" answer from the agent's
structured inputs (which may already contain injected faults), so the full
pipeline can be exercised without API calls.

With `jitter`, a call made under a sample salt (see `LLM.sample`) is reworded the way a
re-sampled model answer is: a fresh plan restates every step's instruction, and an email is
phrased differently. The values stay the same. This lets the tests exercise recovery when
re-execution does not reproduce the earlier text, which is the normal case for a real model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import LLM, LLMResult, Oracle


class MockLLM(LLM):
    name = "mock"

    def __init__(self, cache_dir: str | Path | None = None, jitter: bool = False):
        super().__init__(cache_dir=cache_dir)
        self.jitter = jitter

    def _call(self, system: str, user: str, schema: dict[str, Any],
              oracle: Oracle | None) -> LLMResult:
        if oracle is None:
            raise ValueError("MockLLM needs an oracle for every call")
        data = oracle()
        salt = getattr(self._local, "salt", None)
        if self.jitter and salt:
            props = schema.get("properties", {})
            if "steps" in props:  # a fresh plan: same actions, new wording
                data = {"steps": [dict(s, instruction=f"({salt}) {s['tool']} {s['target']}")
                                  for s in data["steps"]]}
            elif "tool" in props and data.get("tool") == "send_email":
                data = dict(data, content=f"Hello. {data['content']} Regards.")
        return LLMResult(data, (len(system) + len(user)) // 4, len(json.dumps(data)) // 4)
