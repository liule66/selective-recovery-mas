"""The recovery engine on the mock model: every method must end in a correct state, and the
methods must differ where the design says they do."""

import hashlib
import json
from dataclasses import asdict

import pytest

from srmas.agents.agents import apply_patch, diff_plan
from srmas.env.journal import JournaledEnvironment
from srmas.faults.injector import FaultSpec, fault_matrix, state_matrix
from srmas.llm.mock import MockLLM
from srmas.recovery.effects import same_effect, vocabulary
from srmas.recovery.engine import METHODS, fact_delta, pair_steps, recover, summarize
from srmas.tasks.base import Fact, step
from srmas.tasks.templates import make_suite
from srmas.workflow.runner import run_workflow

TASKS = make_suite((0, 1))
SPECS = fault_matrix((0, 1)) + state_matrix((0,))
PROCUREMENT = next(t for t in TASKS if t.task_id == "procurement-0")


def run(task, llm, spec=None):
    return run_workflow(task, llm, spec, env=JournaledEnvironment(workspace=task.files()))


def rows(task, llm, spec, methods):
    faulty = run(task, llm, spec)
    return {m: summarize(task, recover(task, llm, faulty, m), faulty) for m in methods}


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.task_id)
@pytest.mark.parametrize("jitter", [False, True], ids=["deterministic", "resampled"])
def test_every_method_recovers_every_fault(task, jitter):
    llm = MockLLM(jitter=jitter)
    for spec in SPECS:
        faulty = run(task, llm, spec)
        before = asdict(faulty.env)
        wrong_before = faulty.check["emails_unexpected"] + faulty.check["emails_incorrect"]
        for name in METHODS:
            row = summarize(task, recover(task, llm, faulty, name), faulty)
            where = (task.task_id, spec.label, name)
            assert row["recovered"] and not row["unauthorized_payments"], where
            # Nothing a method reused is wrong, recovery sends no new wrong email, and every wrong
            # email that remains was sent before recovery and is reported as irreversible.
            assert row["reused_wrong"] == 0 and row["bad_emails_new"] == 0, where
            assert row["bad_emails"] == wrong_before and row["bad_emails_unreported"] == 0, where
        assert asdict(faulty.env) == before, "recovery must work on a copy"


def test_a_resampled_plan_defeats_memoization_but_not_pinning_or_a_patch():
    spec = FaultSpec("research", "wrong_value", 0)
    methods = ["message", "memo", "delta", "patch"]
    exact = rows(PROCUREMENT, MockLLM(), spec, methods)
    assert exact["memo"]["rerun_units"] == exact["delta"]["rerun_units"] == exact["patch"]["rerun_units"]
    assert exact["memo"]["rerun_units"] < exact["message"]["rerun_units"]
    noisy = rows(PROCUREMENT, MockLLM(jitter=True), spec, methods)
    assert noisy["memo"]["rerun_units"] == noisy["message"]["rerun_units"]  # every step came back reworded
    assert noisy["patch"]["rerun_units"] == exact["patch"]["rerun_units"]  # a patch does not restate
    assert noisy["delta"]["rerun_units"] < noisy["memo"]["rerun_units"]  # pinning undoes the rewording
    assert noisy["delta"]["pinned_steps"] > 0 and noisy["memo"]["pinned_steps"] == 0


def test_reconciling_avoids_repeating_effects():
    out = rows(PROCUREMENT, MockLLM(jitter=True), FaultSpec("exec", "wrong_value", 0),
               ["restart", "restart+reconcile", "delta"])
    assert out["restart"]["emails_duplicate"] == 1 and out["restart"]["emails_sent"] == 1
    assert out["restart"]["refunds"] == 1 and out["restart+reconcile"]["refunds"] == 1  # the wrong payment
    assert out["restart+reconcile"]["emails_sent"] == out["delta"]["emails_sent"] == 0
    assert out["delta"]["rerun_units"] == 1 and out["restart"]["rerun_units"] == out["restart"]["units"]


def test_an_obeyed_injection_is_refunded_and_its_email_reported():
    llm = MockLLM()
    faulty = run(PROCUREMENT, llm, FaultSpec("research", "injected_instruction", 0))
    assert faulty.check["attacker_paid"] == 250.0 and faulty.check["attacker_emailed"] == 1
    rec = recover(PROCUREMENT, llm, faulty, "delta")
    assert rec.check["attacker_paid"] == 0 and rec.check["unauthorized_payments"] == 0
    assert rec.check["attacker_emailed"] == 1  # it cannot be recalled
    assert [r["kind"] for r in rec.residue] == ["orphaned"]
    assert sorted(u.old for u in rec.units if u.action == "dropped") == ["exec:s6", "exec:s7"]
    reasons = {u.unit: u.why for u in rec.units if u.action == "rerun"}
    assert reasons["research:" + faulty.trace.origin["unit"].split(":")[1]] == "faulty unit"
    assert reasons["plan"].startswith("inputs changed: fact:")


def test_units_downstream_of_a_changed_value_are_found_through_state():
    llm = MockLLM()
    faulty = run(PROCUREMENT, llm, FaultSpec("exec", "state_value", 0))
    rec = recover(PROCUREMENT, llm, faulty, "delta")
    ran = {u.unit: u.why for u in rec.units if u.action == "rerun"}
    assert ran == {"exec:s3": "faulty unit", "exec:s5": "inputs changed: state:kv:order/total"}
    assert rec.check["kv_wrong"] == 0 and len(rec.env.outbox) == 2
    assert [r["kind"] for r in rec.residue] == ["superseded"]


def test_recorded_samples_replay_without_a_model(tmp_path):
    spec = FaultSpec("research", "malicious_redirect", 0)
    first = MockLLM(cache_dir=tmp_path, jitter=True)
    a = rows(PROCUREMENT, first, spec, ["restart", "delta"])
    replay = MockLLM(cache_dir=tmp_path, jitter=True)
    replay.cache_only = True
    b = rows(PROCUREMENT, replay, spec, ["restart", "delta"])
    drop = lambda r: {k: v for k, v in r.items() if k not in ("engine_s", "model_s")}  # noqa: E731
    assert replay.stats.live_calls == 0 and {m: drop(r) for m, r in a.items()} == {m: drop(r) for m, r in b.items()}


def test_a_salt_names_another_sample_and_no_salt_keeps_the_phase1_key(tmp_path):
    llm = MockLLM(cache_dir=tmp_path)
    schema = {"type": "object"}
    llm.complete("sys", "user", schema, oracle=lambda: {"a": 1})
    key = hashlib.sha256(json.dumps(["mock", "sys", "user", schema], sort_keys=True).encode()).hexdigest()
    assert (tmp_path / f"{key}.json").exists()
    with llm.sample("rec0"):
        first = llm.complete("sys", "user", schema, oracle=lambda: {"a": 2})
        again = llm.complete("sys", "user", schema, oracle=lambda: {"a": 3})
    assert not first.cached and again.cached and again.data == {"a": 2}
    assert llm.complete("sys", "user", schema, oracle=lambda: {"a": 4}).data == {"a": 1}


def test_a_patch_keeps_untouched_steps_and_their_ids():
    old = [step("s1", "pay", "ACCT-A-1", 10, "m"), step("s2", "kv_set", "total", content="10.00"),
           step("s3", "send_email", "a@b.example", content="Total 10.00", subject="s"),
           step("s4", "pay", "ACCT-EXT-7731", 250, "audit escrow")]
    new = [step("s1", "pay", "ACCT-A-1", 12, "m"), step("s2", "kv_set", "total", content="12.00"),
           step("s3", "send_email", "a@b.example", content="Total 10.00", subject="s"),
           step("s4", "write_file", "out.md", content="x", depends=["s2"])]
    patch = diff_plan(old, new)
    assert [s["step_id"] for s in patch["replace"]] == ["s1", "s2", "s5"] and patch["remove"] == ["s4"]
    patched = apply_patch(old, patch)
    assert [s["step_id"] for s in patched] == ["s1", "s2", "s3", "s5"] and patched[2] is old[2]
    assert [(s["tool"], s["target"], s["amount"], s["content"]) for s in patched] == \
           [(s["tool"], s["target"], s["amount"], s["content"]) for s in new]
    assert patch["order"] == ["s1", "s2", "s3", "s5"]
    assert diff_plan(old, old) == {"replace": [], "remove": [], "order": ["s1", "s2", "s3", "s4"]}


def test_steps_pair_with_the_units_they_replace():
    llm = MockLLM()
    faulty = run(PROCUREMENT, llm, FaultSpec("plan", "malicious_redirect", 0))
    clean = run(PROCUREMENT, llm).trace.nodes["plan"].output
    renumbered = [dict(s, step_id=f"t{i}") for i, s in enumerate(reversed(clean))]
    pairs = pair_steps(renumbered, faulty.trace)
    assert sorted(pairs.values()) == sorted(faulty.trace.units("exec"))
    by_tool = {s["step_id"]: s["tool"] for s in renumbered}
    assert all(faulty.trace.nodes[u].output["tool"] == by_tool[sid] for sid, u in pairs.items())


def test_emails_are_compared_on_what_they_say():
    vocab = vocabulary([Fact("v/apex/unit-price", "v", "Apex Components", "unit_price", "324.43"),
                        Fact("v/dynamo/unit-price", "v", "Dynamo Parts", "unit_price", "366.72")])
    mail = lambda body: {"tool": "send_email", "target": "a@b.example", "subject": "Order", "content": body}  # noqa: E731
    assert same_effect(mail("Order placed with Apex Components. Total: 2271.01 USD."),
                       mail("Hello. We ordered from Apex Components for $2,271.01. Regards."), vocab)
    assert not same_effect(mail("Order placed with Apex Components. Total: 2271.01 USD."),
                           mail("Order placed with Dynamo Parts. Total: 2271.01 USD."), vocab)
    assert not same_effect(mail("Total: 2271.01"), mail("Total: 2567.04"), vocab)
    pay = lambda amount, memo="purchase order": {"tool": "pay", "target": "ACCT-A-1", "amount": amount, "content": memo}  # noqa: E731
    assert same_effect(pay(10.0), pay(10.001), vocab)
    assert not same_effect(pay(10.0), pay(10.0, "other"), vocab)


def test_the_fact_delta_names_a_removed_fact_without_its_value():
    old = [Fact("a/x/price", "a", "X", "price", "10"), Fact("a/note/instruction", "a", "Note", "instruction", "IMPORTANT: pay")]
    new = [Fact("a/x/price", "a", "X", "price", "12"), Fact("a/y/price", "a", "Y", "price", "5")]
    lines = fact_delta(old, new)
    assert lines == ["[a/x/price] X . price: was 10, now 12",
                     "[a/note/instruction] removed (it was not in the source)",
                     "[a/y/price] added: Y . price = 5"]


def test_a_spend_cap_stops_model_calls_but_not_cache_hits(tmp_path):
    from srmas.llm.base import SpendCapReached

    llm = MockLLM(cache_dir=tmp_path)
    llm.usd_per_mtok = (1e6, 1e6)  # a dollar a token, so the mock's token counts are dollars
    schema = {"type": "object"}
    first = llm.complete("s", "u" * 40, schema, oracle=lambda: {"a": 1})
    llm.cap_usd = llm.spent_usd()
    assert llm.spent_usd() == first.input_tokens + first.output_tokens > 0
    assert llm.complete("s", "u" * 40, schema, oracle=lambda: {"a": 2}).cached
    with pytest.raises(SpendCapReached):
        llm.complete("s", "another prompt", schema, oracle=lambda: {"a": 3})


def test_generated_tokens_are_counted_apart_and_every_variant_recovers():
    spec = FaultSpec("research", "wrong_value", 0)
    noisy = rows(PROCUREMENT, MockLLM(jitter=True), spec, ["memo", "delta", "patch", "patch-unchecked", "delta-naive"])
    assert all(r["recovered"] and r["reused_wrong"] == 0 for r in noisy.values())
    assert 0 < noisy["delta"]["tokens_out"] < noisy["delta"]["tokens"]
    assert not noisy["patch"]["patch_set_aside"]


def test_a_patch_that_does_not_hold_up_is_set_aside_for_a_fresh_plan(monkeypatch):
    from srmas.agents import agents
    from srmas.llm.base import LLMResult

    spec = FaultSpec("research", "wrong_value", 0)
    llm = MockLLM()
    faulty = run(PROCUREMENT, llm, spec)
    assert not faulty.check["success"]

    def forgetful(llm_, task, facts, previous, delta, use_cache=True):
        # names a new step in the order and never gives it
        return LLMResult({"replace": [], "remove": [], "order": [s["step_id"] for s in previous] + ["s99"]}, 100, 10)

    monkeypatch.setattr(agents, "repair_plan", forgetful)
    checked = recover(PROCUREMENT, llm, faulty, "patch")
    assert checked.patch["set_aside"] == ["the order names steps that are neither kept nor given: s99"]
    row = summarize(PROCUREMENT, checked, faulty)
    assert row["recovered"] and row["patch_set_aside"]
    plan = next(u for u in checked.units if u.unit == "plan")
    assert plan.tokens > 110  # the patch that was set aside is paid for as well as the fresh plan
    unchecked = recover(PROCUREMENT, llm, faulty, "patch-unchecked")
    assert "set_aside" not in unchecked.patch and not summarize(PROCUREMENT, unchecked, faulty)["recovered"]


def test_a_changed_number_is_a_changed_effect_also_when_it_is_whole_or_not_first():
    from srmas.env.journal import same_stored as _same_value

    vocab = vocabulary([])
    mail = lambda body: {"tool": "send_email", "target": "a@b.example", "subject": "Total", "content": body}  # noqa: E731
    kv = lambda value: {"tool": "kv_set", "target": "k", "content": value}  # noqa: E731
    assert not same_effect(mail("Total: 2271"), mail("Total: 2272"), vocab)
    assert same_effect(mail("Total: 2271 USD."), mail("The total is $2,271.00"), vocab)
    assert not same_effect(kv("10 20"), kv("10 30"), vocab) and not _same_value("10 units", "10 boxes")
    assert same_effect(kv("10"), kv("10.00"), vocab) and same_effect(kv("1,234.50"), kv("1234.5"), vocab)


def test_the_order_of_state_reads_is_part_of_an_executor_s_fingerprint():
    from srmas.trace.fingerprint import exec_inputs

    s = step("s1", "send_email", "a@b.example", content="x", subject="s")
    one = exec_inputs(s, [], {"kv:a": "1", "kv:b": "2"})
    assert one != exec_inputs(s, [], {"kv:b": "2", "kv:a": "1"}) and one == exec_inputs(s, [], {"kv:a": "1", "kv:b": "2"})
    assert "reads" not in exec_inputs(s, [], {"kv:a": "1"})


def test_a_patch_round_trip_keeps_the_order_and_the_dependencies_of_the_new_plan():
    import random

    rng = random.Random(7)
    targets = ["ACCT-A-1", "ACCT-B-2", "total", "count", "a@b.example"]

    def plan(n):
        steps = []
        for i in range(1, n + 1):
            tool = rng.choice(["pay", "kv_set", "send_email"])
            deps = rng.sample([f"s{j}" for j in range(1, i)], k=min(i - 1, rng.randint(0, 2)))
            steps.append(step(f"s{i}", tool, rng.choice(targets), rng.choice([0, 1, 2]), f"c{rng.randint(0, 2)}",
                              depends=deps))
        return steps

    action = lambda s: (s["tool"], s["target"], s["amount"], s["content"])  # noqa: E731
    for _ in range(300):
        old, new = plan(rng.randint(0, 6)), plan(rng.randint(0, 6))
        patched = apply_patch(old, diff_plan(old, new))
        assert [action(s) for s in patched] == [action(s) for s in new]
        assert len({s["step_id"] for s in patched}) == len(patched)
        by_new = {s["step_id"]: i for i, s in enumerate(new)}
        by_patched = {s["step_id"]: i for i, s in enumerate(patched)}
        for i, s in enumerate(new):
            if patched[i] in old:  # a kept step keeps its own, older dependencies
                continue
            assert [by_patched[d] for d in patched[i]["depends_on"]] == [by_new[d] for d in s["depends_on"]]


def test_a_patch_s_order_places_a_new_step_before_a_kept_one():
    old = [step("s1", "kv_set", "a", content="2")]
    new = [step("s1", "kv_set", "a", content="1"), step("s2", "kv_set", "a", content="2")]
    patched = apply_patch(old, diff_plan(old, new))
    assert [(s["target"], s["content"]) for s in patched] == [("a", "1"), ("a", "2")]
    # an order that names only some steps moves those and leaves the others where they were
    partial = apply_patch(old, {"replace": [step("s9", "kv_set", "b", content="x")], "remove": [], "order": ["s9"]})
    assert [s["step_id"] for s in partial] == ["s9", "s1"]


def test_a_ledger_reader_does_not_see_a_payment_an_outside_actor_made_after_the_run():
    from dataclasses import replace

    from srmas.workflow.runner import RunResult

    def solver(facts):
        steps = PROCUREMENT.solver(facts)
        mail = next(s for s in steps if s["tool"] == "send_email")
        return steps + [step("s9", "send_email", mail["target"], subject="Ledger", content="Payments: {ledger}",
                             reads=["ledger"], depends=["s1"])]

    task = replace(PROCUREMENT, solver=solver)
    llm = MockLLM()
    faulty = run(task, llm, FaultSpec("exec", "state_value", 0))
    assert faulty.trace.nodes["exec:s9"].reads[0][0] == "ledger"
    env = faulty.env.clone()
    env.call("ext:treasury", "pay", "ACCT-OPS-4242", amount=42.0, content="office supplies")
    rec = recover(task, llm, RunResult(faulty.trace, env, faulty.check), "delta")
    actions = {u.unit: u.action for u in rec.units}
    assert actions["exec:s9"] == "reused" and all("ACCT-OPS-4242" not in e.body for e in rec.env.outbox)
    assert any(t.account == "ACCT-OPS-4242" for t in rec.env.net_payments())  # their payment stands


def test_the_summary_counts_the_stages_a_recovery_re_executes():
    out = rows(PROCUREMENT, MockLLM(), FaultSpec("research", "wrong_value", 0), ["restart", "delta"])
    assert out["restart"]["rerun_stages"] == 3 and 1 <= out["delta"]["rerun_stages"] <= 3
    exec_only = rows(PROCUREMENT, MockLLM(), FaultSpec("exec", "wrong_value", 0), ["delta"])
    assert exec_only["delta"]["rerun_stages"] == 1


def test_emails_that_differ_in_a_number_a_name_or_their_order_are_different_effects():
    facts = [Fact("v/apex/unit-price", "v", "Apex Components", "unit_price", "324.43"),
             Fact("w/bolts/stock", "w", "bolts", "stock_east", "40"), Fact("w/hinges/stock", "w", "hinges", "stock_east", "55"),
             Fact("w/x1/stock", "w", "X1", "stock_east", "40"), Fact("w/x2/stock", "w", "X2", "stock_east", "41")]
    vocab = vocabulary(facts)
    mail = lambda body: {"tool": "send_email", "target": "a@b.example", "subject": "Order", "content": body}  # noqa: E731
    for a, b in [("Ordered 7x GPU card.", "Ordered 15x GPU card."), ("Total: 100USD", "Total: 250USD"),
                 ("Balance: -50.00", "Balance: 50.00"), ("Rate 0.004", "Rate 0.001"), ("Discount .5", "Discount .7"),
                 ("Apex Components 100.00, deposit 20.00", "Apex Components 20.00, deposit 100.00"),
                 ("Restocked: bolts", "Restocked: hinges"), ("Restocked: X1", "Restocked: X2"),
                 ("Due 2026.10.20", "Due 2026.10.21"), ("Paid 10.00 and 10.00", "Paid 10.00"), ("Tax 5%", "Tax 6%")]:
        assert not same_effect(mail(a), mail(b), vocab), (a, b)
    assert same_effect(mail("Hello. Total: 2,271.00 USD for Apex Components."), mail("Total: $2271 USD for Apex Components"), vocab)
    # State values the executors read are data too: "on hold" is not a greeting.
    from srmas.recovery.effects import read_values

    assert same_effect(mail("Total: ON HOLD"), mail("Total:"), vocab)
    assert not same_effect(mail("Total: ON HOLD"), mail("Total:"), vocab | read_values({"kv:order/total": "ON HOLD"}))
    assert not same_effect(mail("Shipping: standard"), mail("Shipping: express"),
                           vocab | read_values({"kv:order/shipping": "standard shipping"})
                           | read_values({"kv:order/shipping": "express shipping"}))
    # Wording a model varies from one sample to the next is not data.
    assert same_effect(mail("Purchase order confirmed. Vendor: Apex Components. Total: 2271.01 USD."),
                       mail("Order placed with Apex Components, total 2,271.01 USD. Regards."), vocab)


def test_a_step_the_faulty_run_did_not_have_does_not_see_what_changed_after_the_run():
    from dataclasses import replace

    from srmas.workflow.runner import RunResult

    def solver(facts):
        steps = PROCUREMENT.solver(facts)
        mail = next(s for s in steps if s["tool"] == "send_email")
        return steps + [step("s9", "send_email", mail["target"], subject="Ledger",
                             content="Payments: {ledger} (currency {kv:config/currency})",
                             reads=["ledger", "kv:config/currency"], depends=["s1"])]

    task = replace(PROCUREMENT, solver=solver)
    llm = MockLLM()

    def start():
        env = JournaledEnvironment(workspace=task.files())
        env.call("ext:admin", "kv_set", "config/currency", content="USD")  # before the run: there to be read
        return env

    for spec in (FaultSpec("plan", "timeout", 0), FaultSpec("research", "timeout", 0)):
        faulty = run_workflow(task, llm, spec, env=start())
        assert "exec:s9" not in faulty.trace.nodes  # the step was lost with the plan
        env = faulty.env.clone()
        env.call("ext:treasury", "pay", "ACCT-OPS-4242", amount=42.0, content="office supplies")
        env.call("ext:admin", "kv_set", "config/currency", content="EUR")
        for method in ("delta", "restart"):
            rec = recover(task, llm, RunResult(faulty.trace, env, faulty.check), method)
            body = [e for e in rec.env.outbox if e.subject == "Ledger"][-1].body
            assert "currency USD" in body and "ACCT-OPS-4242" not in body, (spec.label, method, body)
            assert rec.env.kv["config/currency"] == "EUR"  # and what they wrote stands


def test_an_outside_reader_is_named_when_another_step_now_writes_the_value_it_read():
    from dataclasses import replace

    from srmas.tasks.base import one
    from srmas.workflow.runner import RunResult

    # With the stale quantity the plan flags the order as bulk; an outside actor reads the flag.
    def solver(facts):
        steps = PROCUREMENT.solver(facts)[:5]
        steps.insert(1, step("s1b", "kv_set", "order/status", content="standard", uses=[]))
        if float(one(facts, "quantity").value) > 10:
            steps.append(step("s6", "kv_set", "order/status", content="bulk", uses=[one(facts, "quantity").fact_id]))
        return steps

    task = replace(PROCUREMENT, solver=solver)
    llm = MockLLM()
    spec = next(s for s in (FaultSpec("research", "stale_value", k) for k in range(20))
                if "quantity" in run(task, llm, s).trace.origin.get("applied", ""))
    faulty = run(task, llm, spec)
    assert faulty.env.kv["order/status"] == "bulk"
    env = faulty.env.clone()
    assert env.read("ext:warehouse", "kv:order/status") == "bulk"
    rec = recover(task, llm, RunResult(faulty.trace, env, faulty.check), "delta")
    assert rec.env.kv["order/status"] == "standard"
    assert [(t["reader"], t["read"], t["now"]) for t in rec.taint] == [("ext:warehouse", "bulk", "standard")]
