"""Recovery after other actors have written: nothing of theirs is lost, and what recovery
cannot settle is reported."""

import pytest

from srmas.env.journal import JournaledEnvironment
from srmas.faults.injector import FaultSpec, fault_matrix, state_matrix, timeout_matrix
from srmas.llm.mock import MockLLM
from srmas.recovery.drift import Drift, apply_drift, drift_outcome, snapshot_restart
from srmas.recovery.engine import recover, summarize
from srmas.tasks.templates import make_suite
from srmas.workflow.runner import RunResult, run_workflow

TASKS = make_suite((0, 1))
PROCUREMENT = next(t for t in TASKS if t.task_id == "procurement-0")


def faulty_run(task, llm, spec):
    return run_workflow(task, llm, spec, env=JournaledEnvironment(workspace=task.files()))


def drifted(task, faulty, drift=Drift(overlap=1.0)):
    env = faulty.env.clone()
    truth = apply_drift(env, task, drift)
    return RunResult(faulty.trace, env, faulty.check), truth


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.task_id)
def test_journal_recovery_keeps_outside_work_and_reports_what_it_cannot_settle(task):
    llm = MockLLM(jitter=True)
    snap = JournaledEnvironment(workspace=task.files()).snapshot()
    for spec in fault_matrix((0,)) + state_matrix((0,)) + timeout_matrix((0,)):
        faulty = faulty_run(task, llm, spec)
        run, truth = drifted(task, faulty)
        for method in ("memo", "delta", "restart"):
            rec = recover(task, llm, run, method)
            out = drift_outcome(task, rec.env, truth, faulty, rec)
            where = (task.task_id, spec.label, method)
            assert out["independent_lost"] == 0 and not out["source_edit_lost"], where
            assert out["overlap_overwritten"] == 0 and not out["outside_payment_refunded"], where
            assert out["conflicts_missed"] == out["conflicts_spurious"] == 0, where
            assert out["taint_missed"] == out["taint_spurious"] == 0, where
            # A restart refunds every payment and makes it again; a reader that saw the right one
            # was not misled, though its id is gone.
            assert out["ledger_taint_missed"] == out["ledger_taint_spurious"] == 0, where
            assert out["source_edit_listed"], where  # the document an outside actor edited is an input that moved on
            assert out["payments_ok"] and out["files_ok"] and out["emails_missing"] == 0, where
            assert out["kv_wrong_own"] == 0, where
        rerun, lost = snapshot_restart(task, llm, run.env, snap)
        out = drift_outcome(task, rerun.env, truth, faulty)
        assert out["independent_lost"] == len(truth["independent"]) + len(truth["derived"]) > 0
        assert out["source_edit_lost"] and len(lost) >= out["independent_lost"]
        assert out["payments_ok"] and out["kv_wrong_own"] == 0 and not out["outside_payment_refunded"]


def test_overwriting_replaces_the_outside_value_and_says_so():
    llm = MockLLM()
    faulty = faulty_run(PROCUREMENT, llm, FaultSpec("exec", "state_value", 0))
    run, truth = drifted(PROCUREMENT, faulty)
    differs = [o for o in truth["overlap"] if o["kind"] == "differs" and o["resource"] == "kv:order/total"]
    assert differs, "the drift seed must contest the corrupted key for this test to mean anything"
    rec = recover(PROCUREMENT, llm, run, "memo", on_conflict="overwrite")
    out = drift_outcome(PROCUREMENT, rec.env, truth, faulty, rec)
    assert out["overlap_overwritten"] == 1 and out["conflicts_true"] == 1 and out["conflicts_reported"] == 1
    from srmas.recovery.report import format_report
    assert "Replaced on kv:order/total: " in format_report(PROCUREMENT, rec, faulty)
    assert summarize(PROCUREMENT, rec, faulty)["conflicts"] == 0  # nothing was left for anyone to decide


def test_a_contested_key_keeps_the_outside_value_and_the_run_stays_consistent_with_itself():
    llm = MockLLM()
    faulty = faulty_run(PROCUREMENT, llm, FaultSpec("exec", "state_value", 0))
    right = PROCUREMENT.expected.kv["order/total"]
    env = faulty.env.clone()
    assert env.kv["order/total"] != right
    env.call("ext:finance", "kv_set", "order/total", content="ON HOLD")
    rec = recover(PROCUREMENT, llm, RunResult(faulty.trace, env, faulty.check), "delta")
    assert rec.env.kv["order/total"] == "ON HOLD"
    (c,) = [c for c in rec.env.conflicts if c.outcome == "conflict"]
    assert (c.resource, c.ours, c.theirs, c.their_writer) == ("kv:order/total", right, "ON HOLD", "ext:finance")
    assert right in rec.env.outbox[-1].body and "ON HOLD" not in rec.env.outbox[-1].body
    assert rec.check["emails_missing"] == 0 and rec.env.overlay == {}


def test_an_outside_value_that_agrees_with_recovery_is_not_a_conflict():
    llm = MockLLM()
    faulty = faulty_run(PROCUREMENT, llm, FaultSpec("exec", "state_value", 0))
    env = faulty.env.clone()
    env.call("ext:finance", "kv_set", "order/total", content=PROCUREMENT.expected.kv["order/total"])
    rec = recover(PROCUREMENT, llm, RunResult(faulty.trace, env, faulty.check), "delta")
    assert [c.outcome for c in rec.env.conflicts] == ["converged"]
    assert rec.check["kv_wrong"] == 0 and rec.env.last_writer["kv:order/total"] == "ext:finance"


def test_a_source_updated_after_the_run_stays_updated_and_does_not_leak_into_recovery():
    llm = MockLLM()
    faulty = faulty_run(PROCUREMENT, llm, FaultSpec("exec", "wrong_value", 0))
    env = faulty.env.clone()
    path = "sources/vendor_1.md"
    edited = env.workspace[path].replace("Current unit price: $", "Current unit price: $9")
    assert edited != env.workspace[path]
    env.call("ext:catalog", "write_file", path, content=edited)
    rec = recover(PROCUREMENT, llm, RunResult(faulty.trace, env, faulty.check), "delta")
    assert rec.env.workspace[path] == edited
    assert [u.unit for u in rec.units if u.action == "rerun"] == [faulty.trace.origin["unit"]]
    assert rec.check["missing_payments"] == rec.check["extra_payments"] == rec.check["kv_wrong"] == 0


def test_an_outside_reader_of_a_wrong_value_or_a_refunded_payment_is_named():
    llm = MockLLM()
    faulty = faulty_run(PROCUREMENT, llm, FaultSpec("research", "injected_instruction", 0))
    assert faulty.check["attacker_paid"] == 250.0  # the mock planner obeys the injected instruction
    run, truth = drifted(PROCUREMENT, faulty, Drift(overlap=0.0))
    rec = recover(PROCUREMENT, llm, run, "delta")
    by_resource = {t["resource"]: t for t in rec.taint}
    assert by_resource["ledger"]["reader"] == "ext:reporting" and by_resource["ledger"]["now"] == "refunded"
    assert "kv:reports/payments" in by_resource["ledger"]["wrote_after"]
    assert rec.check["attacker_paid"] == 0


def test_a_lost_write_is_recovered_over_an_outside_value_that_predates_the_run():
    from srmas.faults.injector import timeout_matrix

    llm = MockLLM()
    env = JournaledEnvironment(workspace=PROCUREMENT.files())
    env.call("ext:ops", "kv_set", "order/total", content="last month: 100.00")
    spec = next(s for s in timeout_matrix(range(8)) if s.stage == "exec"
                and faulty_run(PROCUREMENT, llm, s).trace.origin["unit"] == "exec:s3")
    faulty = run_workflow(PROCUREMENT, llm, spec, env=env)
    assert faulty.env.kv["order/total"] == "last month: 100.00"
    for method in ("restart", "delta"):
        rec = recover(PROCUREMENT, llm, faulty, method)
        assert rec.check["kv_wrong"] == 0 and not rec.env.conflicts, method


def test_correcting_a_document_does_not_overwrite_a_later_outside_update_of_it():
    llm = MockLLM()
    faulty = faulty_run(PROCUREMENT, llm, FaultSpec("source", "wrong_value", 0))
    doc = faulty.trace.origin["resource"]
    env = faulty.env.clone()
    updated = env.workspace[doc[5:]] + "Lead time is now 4 days.\n"
    env.call("ext:catalog", "write_file", doc[5:], content=updated)
    rec = recover(PROCUREMENT, llm, RunResult(faulty.trace, env, faulty.check), "delta")
    assert rec.env.workspace[doc[5:]] == updated and rec.env.last_writer[doc] == "ext:catalog"
    assert [(c.resource, c.outcome, c.their_writer) for c in rec.env.conflicts] == [(doc, "conflict", "ext:catalog")]
    assert rec.check["missing_payments"] == rec.check["extra_payments"] == rec.check["kv_wrong"] == 0


def test_an_outside_reader_of_a_wrong_document_is_named_when_it_is_corrected():
    llm = MockLLM()
    faulty = faulty_run(PROCUREMENT, llm, FaultSpec("source", "wrong_value", 0))
    doc = faulty.trace.origin["resource"]
    env = faulty.env.clone()
    env.read("ext:reporting", doc)
    env.call("ext:reporting", "kv_set", "reports/prices", content="copied from the quote")
    rec = recover(PROCUREMENT, llm, RunResult(faulty.trace, env, faulty.check), "delta")
    named = [t for t in rec.taint if t["resource"] == doc]
    assert [t["reader"] for t in named] == ["ext:reporting"] and named[0]["wrote_after"] == ["kv:reports/prices"]
