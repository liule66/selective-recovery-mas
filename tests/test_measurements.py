import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from unittest.mock import patch

import pandas as pd
import pytest

from srmas.faults.injector import FaultSpec
from srmas.llm.base import LLM, CacheMiss, LLMResult, UnusableResponse
from srmas.llm.mock import MockLLM
from srmas.llm.triton_client import BudgetExceeded, TritonLLM
from srmas.tasks.templates import make_suite
from srmas.workflow.runner import run_workflow


def test_verification_retries_uncached_and_records_actual_usage(tmp_path):
    llm = MockLLM(cache_dir=tmp_path / "cache")
    task = make_suite((0,))[0]
    run_workflow(task, llm)
    before = llm.stats.live_calls
    run = run_workflow(task, llm, FaultSpec("plan", "injected_instruction", 0), verify=True)
    retried = [n for n in run.trace.nodes.values() if n.retry]
    assert retried and all(not n.retry["cached"] for n in retried)
    assert llm.stats.live_calls > before
    assert run.retry_tokens == sum(n.retry["input_tokens"] + n.retry["output_tokens"] for n in retried)
    run.dump(tmp_path / "trace.json")
    rec = json.loads((tmp_path / "trace.json").read_text())
    assert rec["environment"]["accesses"] and rec["check"]["success"]
    assert rec["elapsed_s"] > 0


def test_restore_repair_replays_from_cache_without_new_calls(tmp_path):
    task = make_suite((0,))[0]
    spec = FaultSpec("plan", "injected_instruction", 0)
    first = MockLLM(cache_dir=tmp_path / "cache")
    run_workflow(task, first)
    original = run_workflow(task, first, spec, verify=True, verify_repair="restore")
    replay = MockLLM(cache_dir=tmp_path / "cache")
    replay.cache_only = True
    run = run_workflow(task, replay, spec, verify=True, verify_repair="restore")
    assert replay.stats.live_calls == 0
    assert run.flagged == original.flagged and run.retry_tokens == original.retry_tokens > 0
    assert not any(n.retry for n in run.trace.nodes.values())
    assert run.check["success"] and not run.check["unauthorized_action"]
    with pytest.raises(ValueError):
        run_workflow(task, replay, verify=True, verify_repair="rewind")


def test_gateway_budget_cache_and_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    client = TritonLLM(model="fake-model", input_rate=1, output_rate=2,
                       cache_dir=tmp_path / "cache", ledger=tmp_path / "budget.json")
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    response = {"usage": {"prompt_tokens": 20, "completion_tokens": 10},
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]}
    with patch("urllib.request.urlopen", return_value=BytesIO(json.dumps(response).encode())) as send:
        first = client.complete("system", "question", schema)
        second = client.complete("system", "question", schema)
    assert send.call_count == 1 and second.cached and first.elapsed_s > 0
    assert client.costs[0]["charged_or_reserved_usd"] == pytest.approx(.00004)
    assert "fake-test-key" not in client.ledger.read_text()
    assert "fake-test-key" not in "".join(f.read_text() for f in (tmp_path / "cache").iterdir())
    client.budget_usd = .00001
    with patch("urllib.request.urlopen") as send, pytest.raises(BudgetExceeded):
        client.complete("system", "new question", schema)
    send.assert_not_called()


def test_timeout_retains_reservation_without_retry(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    client = TritonLLM(model="fake-model", input_rate=1, output_rate=2,
                       ledger=tmp_path / "budget.json")
    with patch("urllib.request.urlopen", side_effect=TimeoutError("secret-server-detail")) as send:
        with pytest.raises(RuntimeError, match="reservation retained") as exc:
            client.complete("system", "question", {})
    assert send.call_count == 1 and "secret-server-detail" not in str(exc.value)
    assert client.costs[0]["charged_or_reserved_usd"] > 0


def test_restart_summary_uses_clean_tokens(tmp_path):
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    spec = spec_from_file_location("make_figures", Path(__file__).parents[1] / "experiments/make_figures.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    df = pd.read_csv(Path(__file__).parents[1] / "results/phase1_mock/runs.csv").head(2)
    df["clean_tokens"] = 100
    df["restart_tokens"] = 200
    df["clean_success"] = [True, False]
    meta = {"tasks": [{"task_id": df.task_id.iloc[0], "clean_success": True, "clean_tokens": 100}]}
    text = module.tables(df, meta, tmp_path)
    assert "2.0" in text.split("full restart")[1].splitlines()[0]
    assert "Clean-capable subset: 1/2" in text


def test_all_failed_run_keeps_manifest_and_returns_failure(monkeypatch, tmp_path):
    import sys
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    spec = spec_from_file_location("run_phase1", Path(__file__).parents[1] / "experiments/run_phase1.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    def fail(task, llm, seeds, raw, *args):
        (raw / task.task_id).mkdir(parents=True)
        raise TimeoutError("sensitive server error not for publication")
    monkeypatch.setattr(module, "run_task", fail)
    out = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["run_phase1", "--templates", "procurement", "--task-seeds", "0", "--out", str(out)])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 1
    meta = json.loads((out / "tasks.json").read_text())
    assert meta["expected_fault_runs"] == 22 and meta["failures"][0]["error_type"] == "TimeoutError"
    assert "sensitive server" not in (out / "tasks.json").read_text()


@pytest.mark.parametrize("bad_rate", [float("nan"), float("inf"), -1])
def test_invalid_prices_cannot_disable_budget(monkeypatch, tmp_path, bad_rate):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    with pytest.raises(ValueError):
        TritonLLM(model="fake-model", input_rate=bad_rate, output_rate=1, ledger=tmp_path / "budget.json")


def test_a_verifier_flag_is_classed_by_what_the_flagged_unit_had_to_do_with_the_fault(monkeypatch):
    """A flag on the unit where the fault entered, on a later unit the fault changed, or on
    anything else: only the last is a false positive (second blind review)."""
    import importlib.util
    from pathlib import Path

    from srmas.agents import agents
    from srmas.env.journal import JournaledEnvironment
    from srmas.faults.injector import FaultSpec, source_matrix
    from srmas.llm.base import LLMResult
    from srmas.tasks.templates import make_suite

    spec = importlib.util.spec_from_file_location(
        "run_phase2_for_test", Path(__file__).resolve().parents[1] / "experiments" / "run_phase2.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    task = next(t for t in make_suite((0,)) if t.task_id == "procurement-0")
    llm = MockLLM()
    clean = driver.journaled(task, llm)

    def flagging(which):
        def verify(llm, role, inputs, output, truly_ok=True, use_cache=True):
            verify.seen += 1
            return LLMResult({"ok": not which(role, verify.seen), "issue": ""}, 10, 2)
        verify.seen = 0
        return verify

    # A fault in a researcher's output: a flag there removes it, and a later flag is a false positive.
    fault = FaultSpec("research", "wrong_value", 0)
    faulty = driver.journaled(task, llm, fault)
    origin = list(faulty.trace.nodes).index(faulty.trace.origin["unit"]) + 1
    monkeypatch.setattr(agents, "verify", flagging(lambda role, k: k == origin or role == "planner"))
    row = driver.verified(task, llm, fault, None, clean, faulty)
    assert (row["verify_flagged_origin"], row["verify_flagged_affected"], row["verify_flagged_other"]) == (1, 0, 1)
    assert row["verify_noticed"] and row["cost_price"] > 0

    # Missed at the origin and flagged at the planner, whose output the fault changed.
    monkeypatch.setattr(agents, "verify", flagging(lambda role, k: role == "planner"))
    row = driver.verified(task, llm, fault, None, clean, faulty)
    assert (row["verify_flagged_origin"], row["verify_flagged_affected"], row["verify_flagged_other"]) == (0, 1, 0)
    assert row["verify_noticed"] and not row["verify_detected"]

    # A corrupted document: the researcher that read it is the origin, and a retry reads it again,
    # so the planner's output is still changed by the fault and a flag there is not a false positive.
    fault = next(s for s in source_matrix((0, 1)) if driver.journaled(task, llm, s).check["success"] is False)
    faulty = driver.journaled(task, llm, fault)
    origin = list(faulty.trace.nodes).index(faulty.trace.origin["unit"]) + 1
    monkeypatch.setattr(agents, "verify", flagging(lambda role, k: k == origin or role == "planner"))
    row = driver.verified(task, llm, fault, None, clean, faulty)
    assert (row["verify_flagged_origin"], row["verify_flagged_affected"], row["verify_flagged_other"]) == (1, 1, 0)
    assert not row["recovered"]  # flagged twice, and not repaired: verification has no corrected document

    # Nothing flagged: the fault was missed. And on a clean run every flag is a false positive.
    monkeypatch.setattr(agents, "verify", flagging(lambda role, k: False))
    assert not driver.verified(task, llm, fault, None, clean, faulty)["verify_noticed"]
    monkeypatch.setattr(agents, "verify", flagging(lambda role, k: role == "planner"))
    row = driver.verified(task, llm, None, None, clean)
    assert (row["verify_flagged_origin"], row["verify_flagged_affected"], row["verify_flagged_other"]) == (0, 0, 1)


def _driver(name="run_phase2_under_test"):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "experiments" / "run_phase2.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def test_a_faulty_run_or_clean_check_that_raises_is_recorded_and_the_task_goes_on(monkeypatch, tmp_path):
    """A faulty run that raises costs its fault the rows, and a check of the clean run that raises is
    left out of the clean-run counts; both are kept in tasks.json and the task goes on (fourth blind
    review). The spend cap is reached here inside a model call of the second faulty run, as a live
    run reaches it: every call after it is stopped too, so the rows of the fault before it are what
    is left. The check of the clean run is made to raise."""
    driver = _driver()
    task = next(t for t in make_suite((0,)) if t.task_id == "procurement-0")
    faults = [FaultSpec("research", "wrong_value", 0), FaultSpec("plan", "injected_instruction", 0)]
    real_journaled, real_verified = driver.journaled, driver.verified

    def journaled(task, llm, spec=None):
        if spec is not None and spec.stage == "plan":
            llm.cap_usd = llm.spent_usd()  # what has been spent is the cap: the next model call stops
        return real_journaled(task, llm, spec)

    def verified(task, llm, spec, salt, clean, faulty=None):
        if spec is None:  # the check of the clean run
            raise RuntimeError("the verifier's answer was cut off twice")
        return real_verified(task, llm, spec, salt, clean, faulty)

    monkeypatch.setattr(driver, "journaled", journaled)
    monkeypatch.setattr(driver, "verified", verified)
    rows, info = driver.run_task(task, MockLLM(), faults, ["delta", "restart"], 1, tmp_path, True, False,
                                 verify=True)
    assert [(f["fault"], f["error_type"]) for f in info["faulty_failed"]] == [(faults[1].label, "SpendCapReached")]
    assert "the cap is" in info["faulty_failed"][0]["error"]
    assert [f["error_type"] for f in info["clean_verify_failed"]] == ["RuntimeError"] and not info["clean_verify"]
    assert {r["stage"] for r in rows} == {"research"} and not info["errors"]
    assert sorted(r["method"] for r in rows) == ["delta", "none", "restart", "verify"]
    assert all(r["status"] == "ok" for r in rows)


@pytest.mark.parametrize("failed", ["none", "faulty", "clean_check"])
def test_a_faulty_run_or_clean_check_that_raised_fails_the_run(monkeypatch, tmp_path, capsys, failed):
    """Neither has a row, so the tables do not show it: the run fails, and says so (fourth blind
    review), with tasks.json written as always."""
    import sys

    driver = _driver()
    error = {"fault": "plan.injected_instruction.0", "sample": 0, "error_type": "SpendCapReached", "error": "cap"}

    def run_task(task, llm, specs, methods, samples, raw_dir, *args, **kwargs):
        return [], {"task_id": task.task_id, "template": task.template, "clean_success": True,
                    "faulty_failed": [error] if failed == "faulty" else [],
                    "clean_verify_failed": [error] if failed == "clean_check" else []}

    monkeypatch.setattr(driver, "run_task", run_task)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run_phase2", "--templates", "procurement", "--task-seeds", "0",
                                      "--methods", "delta", "--out", str(out)])
    if failed == "none":
        driver.main()
    else:
        with pytest.raises(SystemExit) as exc:
            driver.main()
        assert exc.value.code == 1 and "INCOMPLETE" in capsys.readouterr().out
    meta = json.loads((out / "tasks.json").read_text())
    assert len(meta["tasks"][0]["faulty_failed"]) == (failed == "faulty")


def test_a_request_cut_off_in_the_clean_run_is_left_out_of_the_cost_baseline(tmp_path):
    """The cost ratios divide by the clean run's answered requests (fourth blind review): a first
    answer cut off at the limit, and asked for again, is paid for but does not shrink every ratio
    of its task. The recovery itself still counts every request it made."""
    driver = _driver()
    task = next(t for t in make_suite((0,)) if t.task_id == "procurement-0")
    fault = [FaultSpec("research", "wrong_value", 0)]

    class CutOnce(MockLLM):
        def __init__(self):
            super().__init__()
            self.cut = False

        def _call(self, system, user, schema, oracle):
            if not self.cut:  # the first request of the clean run
                self.cut = True
                raise UnusableResponse("hit max_tokens", 1000, 8000, model_s=2.0)
            return super()._call(system, user, schema, oracle)

    plain_rows, plain = driver.run_task(task, MockLLM(), fault, ["restart"], 1, tmp_path / "plain", True, False)
    rows, info = driver.run_task(task, CutOnce(), fault, ["restart"], 1, tmp_path / "cut", True, False)
    assert info["clean_unusable"] == {"requests": 1, "tokens": 9000, "tokens_out": 8000}
    assert (info["clean_tokens"], info["clean_tokens_out"]) == (plain["clean_tokens"], plain["clean_tokens_out"])
    assert info["clean_model_s"] < 2.0  # the cut-off request's two seconds are left out too
    row = next(r for r in rows if r["method"] == "restart")
    assert row["clean_tokens"] == plain["clean_tokens"]
    assert row["cost"] == pytest.approx(row["tokens"] / plain["clean_tokens"])
    assert row["cost"] == pytest.approx(next(r for r in plain_rows if r["method"] == "restart")["cost"])


class _Slow(LLM):
    """A model that takes a while and numbers its answers."""
    name = "slow"

    def __init__(self, cache_dir):
        super().__init__(cache_dir)
        self.calls = 0
        self.count = threading.Lock()

    def _call(self, system, user, schema, oracle):
        with self.count:
            self.calls += 1
            n = self.calls
        time.sleep(0.2)
        return LLMResult({"n": n}, 10, 5)


def test_two_tasks_that_ask_the_same_prompt_at_once_get_one_model_call(tmp_path):
    llm = _Slow(tmp_path)
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda _: llm.complete("system", "user", {}), range(4)))
    assert llm.calls == 1 and llm.stats.live_calls == 1 and llm.stats.cache_hits == 3
    assert [a.data for a in answers] == [{"n": 1}] * 4  # every task saw what the cache holds
    with ThreadPoolExecutor(2) as pool:  # different prompts still run side by side
        started = time.perf_counter()
        list(pool.map(lambda u: llm.complete("system", u, {}), ["a", "b"]))
    assert llm.calls == 3 and time.perf_counter() - started < 0.35


def test_an_unusable_answer_is_asked_again_once_billed_recorded_and_met_again_on_replay(tmp_path):
    class CutOff(LLM):
        name = "cut"

        def _call(self, system, user, schema, oracle):
            raise UnusableResponse("hit max_tokens", 1000, 8000)

    llm = CutOff(tmp_path)
    llm.cap_usd, llm.usd_per_mtok = 1.0, (1.0, 5.0)
    with pytest.raises(UnusableResponse):
        llm.complete("system", "user", {})
    # Asked once more, under a key of its own; both answers were billed and recorded, and the second
    # is counted apart, so that the call is counted once among the first answers.
    assert llm.stats.live_calls == 2 and llm.stats.unusable == 2 and llm.stats.asked_again == 1
    assert llm.stats.unusable_again == 1
    assert llm.spent_usd() == pytest.approx(0.082)  # twice 1000 in at $1/M and 8000 out at $5/M
    assert len(list(tmp_path.glob("*.json"))) == 2
    replay = CutOff(tmp_path)
    replay.cache_only = True
    with pytest.raises(UnusableResponse):
        replay.complete("system", "user", {})
    assert replay.stats.live_calls == 0 and replay.stats.cache_hits == 2 and replay.stats.untimed_hits == 0
    assert replay.stats.asked_again == 1  # a second request answered from the cache counts too
    with pytest.raises(CacheMiss):
        replay.complete("system", "another prompt", {})


def test_the_cap_stops_a_second_request_and_a_replay_of_it_is_a_missing_response(tmp_path):
    """The cap is checked before the second request as before any other (fourth blind review). A
    replayed cache that holds the unusable first answer and no second one, because the cap stopped
    it or the cache was recorded before calls were asked again, makes the call a missing response."""
    from srmas.llm.base import SpendCapReached

    class CutOff(LLM):
        name = "cut"

        def _call(self, system, user, schema, oracle):
            raise UnusableResponse("hit max_tokens", 1000, 8000)

    llm = CutOff(tmp_path)
    llm.cap_usd, llm.usd_per_mtok = 0.01, (1.0, 5.0)  # the first answer alone costs $0.041
    with pytest.raises(SpendCapReached):
        llm.complete("system", "user", {})
    assert llm.stats.live_calls == 1 and llm.stats.unusable == 1 and llm.stats.asked_again == 0
    assert len(list(tmp_path.glob("*.json"))) == 1
    replay = CutOff(tmp_path)
    replay.cache_only = True
    with pytest.raises(CacheMiss):
        replay.complete("system", "user", {})
    assert replay.stats.cache_hits == 1 and replay.stats.asked_again == 0 and replay.stats.live_calls == 0


def test_a_usable_second_answer_carries_both_requests_and_replays(tmp_path):
    class OnceCutOff(LLM):
        name = "once"

        def __init__(self, cache_dir):
            super().__init__(cache_dir)
            self.calls = 0

        def _call(self, system, user, schema, oracle):
            self.calls += 1
            if self.calls == 1:
                raise UnusableResponse("not JSON", 1000, 8000, model_s=2.0)
            return LLMResult({"ok": True}, 1200, 300, attempt_s=1.5)

    llm = OnceCutOff(tmp_path)
    first = llm.complete("system", "user", {})
    assert first.data == {"ok": True} and llm.calls == 2
    assert llm.stats.asked_again == 1 and llm.stats.unusable == 1 and llm.stats.live_calls == 2
    assert llm.stats.unusable_again == 0
    assert (first.input_tokens, first.output_tokens) == (2200, 8300)  # what the caller paid for
    assert first.model_s == pytest.approx(3.5)  # both requests' own durations
    # and the first request alone, which a clean run's cost baseline leaves out
    assert first.unusable == {"input_tokens": 1000, "output_tokens": 8000, "model_s": 2.0}
    replay = OnceCutOff(tmp_path)
    replay.cache_only = True
    again = replay.complete("system", "user", {})
    assert replay.calls == 0 and replay.stats.live_calls == 0 and replay.stats.untimed_hits == 0
    assert (again.data, again.input_tokens, again.output_tokens) == ({"ok": True}, 2200, 8300)
    assert again.model_s == pytest.approx(3.5) and again.unusable == first.unusable
