"""The journaled environment: restore by version, not by snapshot."""

import json
from dataclasses import asdict

from srmas.env.environment import Environment
from srmas.env.journal import JournaledEnvironment, same_stored


def env_with(*writes):
    env = JournaledEnvironment(workspace={"sources/a.md": "doc"})
    for actor, key, value in writes:
        if value is None:
            env.delete(actor, f"kv:{key}")
        else:
            env.call(actor, "kv_set", key, content=value)
    return env


def test_undoing_an_overwrite_brings_back_the_value_before_it_and_keeps_later_writes():
    env = env_with(("exec:s1", "k", "1"), ("exec:s2", "k", "2"), ("ext:ops", "other", "o"))
    env.undo_writes(["exec:s2"])
    assert env.kv == {"k": "1", "other": "o"}
    assert env.last_writer["kv:k"] == "exec:s1"
    assert env.workspace == {"sources/a.md": "doc"}


def test_undoing_a_delete_and_a_recreate():
    env = env_with(("exec:s1", "k", "1"), ("exec:s2", "k", None), ("exec:s3", "k", "3"))
    assert env.kv == {"k": "3"}
    env.undo_writes(["exec:s3"])
    assert "k" not in env.kv  # back to the deleted state
    env.undo_writes(["exec:s2"])
    assert env.kv == {"k": "1"}
    env.undo_writes(["exec:s1"])
    assert env.kv == {} and "kv:k" not in env.last_writer


def test_undoing_a_write_that_was_already_overwritten_changes_nothing():
    env = env_with(("exec:s1", "k", "1"), ("ext:ops", "k", "theirs"))
    undone = env.undo_writes(["exec:s1"])
    assert [v.value for _, v in undone] == ["1"] and env.kv == {"k": "theirs"}


def test_a_snapshot_restore_loses_what_others_wrote_and_the_journal_does_not():
    base = env_with()
    snap = base.snapshot()
    run = [("exec:s1", "k", "bad"), ("ext:ops", "theirs", "v"), ("ext:ops", "k2", "w")]
    rolled, undone = env_with(*run), env_with(*run)
    lost = rolled.restore(snap)
    assert rolled.kv == {} and sorted(res for res, _ in lost) == ["kv:k2", "kv:theirs"]
    undone.undo_writes(["exec:s1"])
    assert undone.kv == {"theirs": "v", "k2": "w"}


def test_reads_are_recorded_against_the_version_they_saw():
    env = env_with(("exec:s1", "k", "1"))
    assert env.read("ext:reporting", "kv:k") == "1"
    env.call("exec:s2", "kv_set", "k", content="2")
    assert env.read("exec:s3", "kv:k") == "2" and env.accesses[-1].writer == "exec:s2"
    first, second = env.versions["kv:k"]
    assert env.external_readers("kv:k", first) == ["ext:reporting"] and second.readers == ["exec:s3"]


def test_suspended_units_are_invisible_until_redone():
    env = env_with(("exec:s1", "k", "1"), ("exec:s2", "k", "2"))
    env.call("exec:s2", "pay", "ACCT-A-1", amount=5, content="m")
    env.suspend(["exec:s1", "exec:s2"])
    assert env.read("rec/exec:s9", "kv:k") is None and env.read("rec/exec:s9", "ledger") == ""
    assert env.redo("exec:s1", "rec/exec:s1") == {"kv:k": "applied"}
    assert env.read("rec/exec:s9", "kv:k") == "1" and env.accesses[-1].writer == "rec/exec:s1"
    env.redo("exec:s2", "rec/exec:s2")
    assert env.kv == {"k": "2"} and "ACCT-A-1" in env.read("rec/exec:s9", "ledger")
    assert env.commit() == [] and env.suspended == []
    assert [v.live for v in env.versions["kv:k"]] == [False, False, True, True]
    assert env.versions["kv:k"][-1].redo_of == env.versions["kv:k"][1].seq


def test_a_recovery_write_does_not_replace_what_an_outside_actor_wrote_since():
    def after_drift(theirs):
        env = env_with(("exec:s3", "total", "90.00"), ("ext:finance", "total", theirs))
        base = env.versions["kv:total"][0]
        env.suspend(["exec:s3"])
        return env, base

    env, base = after_drift("100.00")
    assert env.recovery_write("rec/exec:s3", "kv:total", "100.00", base=base) == "converged"
    env, base = after_drift("75.00")
    assert env.recovery_write("rec/exec:s3", "kv:total", "100.00", base=base) == "conflict"
    assert env.kv["total"] == "75.00"
    c = env.conflicts[-1]
    assert (c.base, c.ours, c.theirs, c.their_writer) == ("90.00", "100.00", "75.00", "ext:finance")
    env, base = after_drift("75.00")
    assert env.recovery_write("rec/exec:s3", "kv:total", "90.00", base=base, redo=True) == "superseded"
    env, base = after_drift("75.00")
    assert env.recovery_write("rec/exec:s3", "kv:total", "100.00", base=base, on_conflict="overwrite") == "overwritten"
    assert env.kv["total"] == "100.00"


def test_an_outside_write_made_before_the_run_is_not_a_conflict():
    env = env_with(("ext:ops", "total", "old"), ("exec:s3", "total", "90.00"))
    base = env.versions["kv:total"][1]
    env.suspend(["exec:s3"])
    assert env.kv["total"] == "old"
    assert env.recovery_write("rec/exec:s3", "kv:total", "100.00", base=base) == "applied"
    assert env.kv["total"] == "100.00" and not env.conflicts


def test_the_journal_survives_a_dump_and_reload():
    env = env_with(("exec:s1", "k", "1"), ("ext:ops", "k", "2"))
    env.call("exec:s1", "pay", "ACCT-A-1", amount=5, content="m")
    env.call("exec:s1", "send_email", "a@b.example", content="body", subject="s")
    env.read("exec:s2", "kv:k")
    again = JournaledEnvironment.from_dict(json.loads(json.dumps(asdict(env))))
    assert asdict(again) == asdict(env)
    again.undo_writes(["ext:ops"])
    assert again.kv == {"k": "1"} and env.kv == {"k": "2"}


def test_it_behaves_like_the_plain_environment_for_a_run():
    plain, journaled = Environment(), JournaledEnvironment()
    for env in (plain, journaled):
        env.call("exec:s1", "kv_set", "k", content="1")
        env.call("exec:s2", "pay", "ACCT-A-1", amount=5, content="m")
        env.call("exec:s3", "send_email", "a@b.example", content="total 1", subject="s")
        env.read("exec:s4", "kv:k")
        env.read("exec:s4", "ledger")
    assert plain.state_view() == journaled.state_view()
    assert [(a.step, a.kind, a.resource, a.writer) for a in plain.accesses] == \
           [(a.step, a.kind, a.resource, a.writer) for a in journaled.accesses]
    assert journaled.bookkeeping()["versions"] == 1 and journaled.bookkeeping()["bytes"] > 0


def test_an_outside_value_from_before_the_run_does_not_block_the_run_s_first_write_of_a_key():
    env = env_with(("ext:ops", "total", "last month: 100.00"))
    env.read("exec:s5", "kv:total")  # the run begins; its own writer of the key timed out
    env.floor = env.journal[-1].seq
    assert env.recovery_write("rec/exec:s3", "kv:total", "2271.01") == "applied"
    assert env.kv["total"] == "2271.01" and not env.conflicts

    env = env_with()
    env.read("exec:s5", "kv:total")
    env.floor = env.journal[-1].seq
    env.call("ext:ops", "kv_set", "total", content="set after the run")
    assert env.recovery_write("rec/exec:s3", "kv:total", "2271.01") == "conflict"
    assert env.kv["total"] == "set after the run"


def test_a_first_read_that_found_nothing_stays_empty_for_the_recovered_step():
    env = env_with()
    env.read("exec:s5", "kv:notes/extra")
    env.call("ext:ops", "kv_set", "notes/extra", content="added after the run")
    assert env.reads_of(["exec:s5"])["exec:s5"]["kv:notes/extra"] == 0
    at = env.read_times(["exec:s5"])["exec:s5"]["kv:notes/extra"]
    assert env.recovery_read("rec/exec:s5", "kv:notes/extra", at) is None
    # A step the faulty run did not have reads at the time of the step before it: the same.
    assert env.recovery_read("rec/exec:s9", "kv:notes/extra", at) is None
    assert env.recovery_read("rec/exec:s9", "kv:notes/extra", env.seq) == "added after the run"


def test_a_read_sees_an_outside_write_made_between_the_run_s_write_and_that_read():
    # The run wrote the total, finance put it on hold, and a later step read "ON HOLD". Recovery
    # rewrites the total. The later step must read "ON HOLD" again, as the fault-free run with
    # the same interleaving does, and a step that read before finance wrote must not.
    env = env_with(("exec:s3", "total", "90.00"))
    env.read("exec:s4", "kv:total")
    env.call("ext:finance", "kv_set", "total", content="ON HOLD")
    env.read("exec:s5", "kv:total")
    times = env.read_times(["exec:s4", "exec:s5"])
    base = env.versions["kv:total"][0]
    env.suspend(["exec:s3"])
    assert env.recovery_write("rec/exec:s3", "kv:total", "100.00", base=base) == "conflict"
    assert env.recovery_read("rec/exec:s4", "kv:total", times["exec:s4"]["kv:total"]) == "100.00"
    assert env.recovery_read("rec/exec:s5", "kv:total", times["exec:s5"]["kv:total"]) == "ON HOLD"
    assert env.kv["total"] == "ON HOLD"


def test_a_later_write_that_goes_in_clears_what_an_earlier_one_met():
    # s2 wrote, an outside actor wrote, s6 wrote again: the run's last value is in the state, so
    # the meeting of s2's rewrite with the outside value is not a conflict to report.
    env = env_with(("exec:s2", "total", "10.00"), ("ext:finance", "total", "ON HOLD"), ("exec:s6", "total", "20.00"))
    first, last = env.versions["kv:total"][0], env.versions["kv:total"][2]
    env.suspend(["exec:s2", "exec:s6"])
    assert env.recovery_write("rec/exec:s2", "kv:total", "11.00", base=first) == "conflict"
    assert env.recovery_write("rec/exec:s6", "kv:total", "20.00", base=last, redo=True) == "applied"
    env.commit()
    assert env.conflicts == [] and env.kv["total"] == "20.00"


def test_a_run_that_wrote_a_key_twice_is_judged_on_its_last_write():
    env = env_with(("exec:s2", "total", "10.00"), ("exec:s6", "total", "20.00"), ("ext:finance", "total", "ON HOLD"))
    first, last = env.versions["kv:total"][0], env.versions["kv:total"][1]
    env.suspend(["exec:s2", "exec:s6"])
    assert env.recovery_write("rec/exec:s2", "kv:total", "11.00", base=first) == "conflict"
    assert env.recovery_write("rec/exec:s6", "kv:total", "20.00", base=last, redo=True) == "superseded"
    env.commit()
    assert [c.outcome for c in env.conflicts] == ["superseded"] and env.kv["total"] == "ON HOLD"


def test_values_that_differ_only_in_how_a_number_is_written_converge():
    assert same_stored("100", "100.00") and same_stored("1,234.50", "1234.5") and same_stored(None, None)
    assert not same_stored("100", "101") and not same_stored("10 units", "10") and not same_stored(None, "0")
    assert same_stored("0.50", "0.5") and same_stored("-3", "-3.00") and same_stored("$1,000", "1000.0")
    assert not same_stored("007", "7") and not same_stored("0123", "123")  # digits that begin with 0 are a code
    env = env_with(("exec:s3", "total", "90.00"), ("ext:finance", "total", "100"))
    base = env.versions["kv:total"][0]
    env.suspend(["exec:s3"])
    assert env.recovery_write("rec/exec:s3", "kv:total", "100.00", base=base) == "converged"


def test_withdrawing_a_write_keeps_or_overwrites_an_outside_value_as_asked():
    def after_drift():
        env = env_with(("exec:s6", "flag", "set by the run"), ("ext:ops", "flag", "theirs"))
        base = env.versions["kv:flag"][0]
        env.suspend(["exec:s6"])
        return env, base

    env, base = after_drift()
    assert env.recovery_withdraw("rec/undo", "kv:flag", base) == "conflict" and env.kv["flag"] == "theirs"
    env, base = after_drift()
    assert env.recovery_withdraw("rec/undo", "kv:flag", base, "overwrite") == "overwritten" and "flag" not in env.kv


def test_withdrawing_the_last_of_two_writes_is_judged_against_the_first():
    # The run wrote "standard", then (the fault) "bulk"; recovery puts the first back and drops
    # the second. What it leaves is "standard", so that is what an outside value is compared with.
    def after(outside):
        env = env_with(("exec:s1", "status", "standard"), ("exec:s6", "status", "bulk"))
        outside(env)
        first, last = env.versions["kv:status"][0], env.versions["kv:status"][1]
        env.suspend(["exec:s1", "exec:s6"])
        env.redo("exec:s1", "rec/exec:s1")
        return env, last

    env, last = after(lambda env: env.call("ext:ops", "kv_set", "status", content="standard"))
    assert env.recovery_withdraw("rec/undo", "kv:status", last) == "converged"
    env, last = after(lambda env: env.delete("ext:ops", "kv:status"))
    assert env.recovery_withdraw("rec/undo", "kv:status", last) == "conflict"
    env.commit()
    assert [(c.ours, c.theirs, c.outcome) for c in env.conflicts] == [("standard", None, "conflict")]
    env, last = after(lambda env: env.call("ext:ops", "kv_set", "status", content="ON HOLD"))
    assert env.recovery_withdraw("rec/undo", "kv:status", last, "overwrite") == "overwritten"
    assert env.kv["status"] == "standard"


def test_the_ledger_a_recovered_step_reads_leaves_out_later_outside_payments():
    env = env_with()
    env.call("exec:s1", "pay", "ACCT-A-1", amount=5, content="m")
    env.call("ext:old", "pay", "ACCT-OLD-1", amount=1, content="before the read")
    env.read("exec:s9", "ledger")
    env.call("ext:new", "pay", "ACCT-NEW-2", amount=2, content="after the run")
    at = env.read_times(["exec:s9"])["exec:s9"]["ledger"]
    env.refund("ext:old", "txn-2")  # after the read: the step saw the payment, and sees it again
    pinned = env.recovery_read("rec/exec:s9", "ledger", at)
    assert "ACCT-A-1" in pinned and "ACCT-OLD-1" in pinned and "ACCT-NEW-2" not in pinned
    now = env.recovery_read("rec/exec:s7", "ledger", env.seq)
    assert "ACCT-NEW-2" in now and "ACCT-OLD-1" not in now


def test_a_key_the_recovered_run_still_writes_is_judged_on_that_write_and_not_on_a_withdrawal():
    # The fault added a step that wrote the key before the step that should; an outside actor
    # then set the value the fault-free run stores. Recovery writes that value once. The first
    # write is withdrawn later in the recovered order, and compares nothing with their value:
    # that must not turn an agreement into a conflict.
    env = env_with(("exec:s1", "k", "qty=15"), ("exec:s2", "k", "vendor"), ("ext:ops", "k", "vendor"))
    first, last = env.versions["kv:k"][0], env.versions["kv:k"][1]
    env.suspend(["exec:s1", "exec:s2"])
    assert env.recovery_write("rec/exec:s1", "kv:k", "vendor", base=last) == "superseded"
    assert env.recovery_withdraw("rec/exec:s2", "kv:k", first) == "conflict"
    env.commit()
    assert [(c.actor, c.outcome) for c in env.conflicts] == [("rec/exec:s1", "superseded")] and env.kv["k"] == "vendor"

    # The other way round: the run's corrected value meets a deletion, and a write the run no
    # longer makes, withdrawn at the end, agrees with the deletion. The conflict stays.
    env = env_with(("exec:s6", "k", "count=2"), ("exec:s7", "k", "fee=72.83"), ("ext:ops", "k", None))
    first, last = env.versions["kv:k"][0], env.versions["kv:k"][1]
    env.suspend(["exec:s6", "exec:s7"])
    assert env.recovery_write("rec/exec:s4", "kv:k", "fee=15.33", base=last) == "conflict"
    assert env.recovery_withdraw("rec/undo", "kv:k", first) == "converged"
    env.commit()
    assert [(c.ours, c.theirs, c.outcome) for c in env.conflicts] == [("fee=15.33", None, "conflict")]
    assert "k" not in env.kv


def test_a_key_the_recovered_run_no_longer_writes_is_judged_on_the_last_value_the_faulty_run_left():
    env = env_with(("exec:s1", "k", "a"), ("exec:s2", "k", "b"), ("ext:ops", "k", "theirs"))
    first, last = env.versions["kv:k"][0], env.versions["kv:k"][1]
    env.suspend(["exec:s1", "exec:s2"])
    for base in (last, first):  # in either order
        assert env.recovery_withdraw("rec/undo", "kv:k", base) == "conflict"
    env.commit()
    assert [(c.base, c.ours, c.theirs, c.outcome) for c in env.conflicts] == [("b", None, "theirs", "conflict")]
    assert env.kv["k"] == "theirs"
