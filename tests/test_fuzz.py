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


def test_a_difference_is_either_in_what_recovery_did_or_in_what_it_reported():
    import inspect
    import re

    kinds = set(re.findall(r'[(\[]\("([a-z][^"]* [^"]*)",', inspect.getsource(fuzz)))  # the sentences
    did = {k for k in kinds if not fuzz.about_report(k)}
    assert did == {
        "payments differ from the fault-free run", "an email of the fault-free run is missing",
        "recovery sent an email the fault-free run does not send", "recovery left suspended or old versions behind",
        "a payment was refunded twice", "state differs from the fault-free run",
        "a payment that could stay was refunded", "an email that was already sent was sent again",
        "an outside write was lost", "an outside payment was refunded",
        "recovery paid what the fault-free run does not pay", "a payment an outside actor refunded was made again",
        "a payment an outside actor made for the run was made again, or one was not made"}
    assert len(kinds - did) == 12
    report = fuzz.Report()
    report.add(("a",), [("a conflict is not reported", None)])
    report.add(("b",), [("a conflict is not reported", None), ("an outside write was lost", "kv:x")])
    report.add(("c",), [])
    assert (report.recoveries, report.differing, report.acted) == (3, 2, 1)
