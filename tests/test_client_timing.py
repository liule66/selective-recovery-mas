"""The live client keeps a wait for the provider out of the model's time (no network: a mock
transport answers, and the key is a dummy)."""

from __future__ import annotations

import json

import pytest

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

from srmas.llm.anthropic_client import AnthropicLLM  # noqa: E402

SCHEMA = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}


def answer() -> "httpx2.Response":
    return httpx2.Response(200, json={
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": json.dumps({"answer": 1})}],
        "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}})


def test_a_retried_call_counts_only_the_request_that_answered(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key-for-tests")
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx2.Response(429, headers={"retry-after": "0"},
                                   json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}})
        return answer()

    llm = AnthropicLLM(cache_dir=tmp_path)
    llm.client = anthropic.Anthropic(api_key="dummy-key-for-tests", max_retries=2,
                                     http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    res = llm.complete("system", "user", SCHEMA)
    assert len(requests) == 2 and res.data == {"answer": 1}
    assert res.retries == 1 and llm.stats.retried_calls == 1 and llm.stats.retries == 1
    assert res.model_s < res.elapsed_s  # the wait before the retry is wall time, not model time
    rec = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert rec["retries"] == 1 and rec["served_by"] == "claude-haiku-5-5"
    assert rec["elapsed_s"] <= rec["wall_s"]
    again = llm.complete("system", "user", SCHEMA)  # now from the cache: no request, the model time kept
    assert len(requests) == 2 and again.cached and again.model_s == rec["elapsed_s"]
