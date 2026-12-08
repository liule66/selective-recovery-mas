"""The on-disk write log must restore exactly as the in-memory journal does."""

import random

from srmas.env.journal import JournaledEnvironment
from srmas.env.sqlite_store import SqliteStore
from srmas.faults.injector import FaultSpec
from srmas.llm.mock import MockLLM
from srmas.tasks.templates import make_suite
from srmas.workflow.runner import run_workflow

ACTORS = ["exec:s1", "exec:s2", "exec:s3", "ext:ops", "ext:finance"]


def view(env):
    return {f"kv:{k}": v for k, v in env.kv.items()} | {f"file:{k}": v for k, v in env.workspace.items()}


def test_random_histories_restore_the_same_in_both_stores(tmp_path):
    for trial in range(30):
        rng = random.Random(trial)
        env, store = JournaledEnvironment(), SqliteStore(tmp_path / f"{trial}.db")
        for i in range(rng.randint(5, 40)):
            actor, key = rng.choice(ACTORS), f"kv:k{rng.randint(0, 5)}"
            if rng.random() < 0.2:
                env.delete(actor, key)
                store.delete(actor, key)
            else:
                env.call(actor, "kv_set", key[3:], content=f"v{i}")
                store.write(actor, key, f"v{i}")
        assert store.state() == view(env)
        gone = rng.sample(ACTORS, rng.randint(1, 3))
        assert store.undo(gone) == len(env.undo_writes(gone))
        assert store.state() == view(env), (trial, gone)
        store.close()


def test_a_run_loaded_from_the_journal_is_undone_without_touching_later_writes(tmp_path):
    task = make_suite((0,))[0]
    run = run_workflow(task, MockLLM(), FaultSpec("research", "wrong_value", 0),
                       env=JournaledEnvironment(workspace=task.files()))
    env = run.env
    env.read("ext:reporting", "kv:order/total")
    env.call("ext:ops", "kv_set", "ops/ticket", content="open")
    store = SqliteStore.from_env(env, tmp_path / "run.db")
    assert store.state() == view(env)
    writers = run.trace.units("exec")
    assert ("ext:reporting", "kv:order/total") in store.readers_of(writers)
    store.undo(writers)
    env.undo_writes(writers)
    assert store.state() == view(env) and store.state()["kv:ops/ticket"] == "open"
    assert "kv:order/total" not in store.state()


def test_a_snapshot_takes_everyone_back_and_costs_the_whole_database(tmp_path):
    store = SqliteStore(tmp_path / "shared.db")
    store.write_many("ext:tenant", ((f"kv:t/{i}", "x" * 64) for i in range(2000)))
    store.commit()
    size = store.snapshot(tmp_path / "before.db")
    for i in range(5):
        store.write("exec:s1", f"kv:run/{i}", "bad")
    store.write("ext:ops", "kv:ops/ticket", "open")
    assert store.read("ext:ops", "kv:t/7") == "x" * 64
    log = store.log_bytes(["exec:s1"])
    assert size > 50 * log > 0  # the snapshot holds every tenant's rows, the log only this run's
    store.restore_snapshot(tmp_path / "before.db")
    state = store.state()
    assert len(state) == 2000 and "kv:ops/ticket" not in state and "kv:run/0" not in state


def test_a_bulk_load_touches_only_the_keys_it_writes(tmp_path):
    store = SqliteStore(tmp_path / "s.db")
    store.write("ext:tenant", "kv:a", "tenant-1")
    store.write("exec:s1", "kv:a", "run-2")
    store.write_many("ext:tenant", [("kv:b", "x"), ("kv:b", "y")])
    assert store.state() == {"kv:a": "run-2", "kv:b": "y"}
