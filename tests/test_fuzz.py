"""A small slice of the randomized differential check, so that a change which breaks recovery on
plans the task suite does not have is caught by the test run. The full check is
`experiments/fuzz_recovery.py`."""

import pytest

from srmas.recovery import fuzz


@pytest.mark.parametrize("mode", ["plain", "after", "during"])
def test_recovery_reproduces_the_fault_free_run_on_random_plans(mode):
    report = fuzz.MODES[mode](range(0, 12))
    assert report.recoveries > 500
    assert not report.problems, report.examples


def test_the_random_plans_have_what_the_task_suite_lacks():
    plans = [fuzz._run(fuzz.random_task(seed), fuzz.MockLLM()).trace.nodes["plan"].output for seed in range(40)]
    twice = sum(len({s["target"] for s in p if s["tool"] == "kv_set"}) < sum(s["tool"] == "kv_set" for s in p) for p in plans)
    readers = sum(any(s["reads_state"] for s in p) for p in plans)
    assert twice >= 5 and readers >= 10  # keys written more than once, steps that read state
