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


def cut_off() -> "httpx2.Response":
    return httpx2.Response(200, json={
        "id": "msg_cut", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": '{"answer": '}],
        "stop_reason": "max_tokens", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 8000}})


def test_a_cut_off_answer_keeps_its_retries_and_model_and_the_call_is_asked_again(tmp_path, monkeypatch):
    """The cut-off path carries what the answering path does (fourth blind review): the request's
    own duration, the retries before it and the model that answered, in the counts and the record."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key-for-tests")
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx2.Response(429, headers={"retry-after": "0"},
                                   json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}})
        return cut_off() if len(requests) == 2 else answer()

    llm = AnthropicLLM(cache_dir=tmp_path)
    llm.client = anthropic.Anthropic(api_key="dummy-key-for-tests", max_retries=2,
                                     http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    res = llm.complete("system", "user", SCHEMA)
    assert len(requests) == 3 and res.data == {"answer": 1}
    assert (res.input_tokens, res.output_tokens) == (20, 8005)  # both requests are paid for
    s = llm.stats
    assert (s.live_calls, s.unusable, s.unusable_again, s.asked_again) == (2, 1, 0, 1)
    assert (s.retried_calls, s.retries) == (1, 1) and s.served_by == {"claude-haiku-5-5": 2}
    cut = next(r for r in (json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*.json"))
               if "unusable" in r)
    assert cut["retries"] == 1 and cut["served_by"] == "claude-haiku-5-5"
    assert cut["elapsed_s"] <= cut["wall_s"]  # the wait before the retry is not the model's time
    assert res.unusable["output_tokens"] == 8000 and res.unusable["model_s"] == pytest.approx(cut["elapsed_s"], abs=1e-4)


def test_the_default_model_has_a_price_for_the_spend_cap(monkeypatch):
    """`--llm haiku --cap-usd` needs the price of the model the calls are made under; building the
    client to learn its name needs no key."""
    import importlib.util
    from pathlib import Path

    from srmas.llm.base import make_llm

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("SRMAS_MODEL", raising=False)
    spec = importlib.util.spec_from_file_location(
        "run_phase2_for_prices", Path(__file__).resolve().parents[1] / "experiments" / "run_phase2.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    assert make_llm("haiku").name in driver.PRICES
