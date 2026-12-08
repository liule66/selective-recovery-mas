"""A re-plan pinned to the plan it replaces keeps what it repeats, verbatim, where the previous
step's executor did what the step said."""

from srmas.recovery.pinning import carried_out, followed, patch_problems, pin_plan, same_action
from srmas.tasks.base import step


def plan():
    return [step("s1", "pay", "ACCT-A-1", 10, "memo"), step("s2", "kv_set", "total", content="10.00"),
            dict(step("s3", "send_email", "a@b.example", content="Total 10.00", subject="Total",
                      reads=["kv:total"], depends=["s2"]), instruction="Email the total.")]


def text(s):
    """A step without its place in the order: what its executor is shown."""
    return {k: v for k, v in s.items() if k != "depends_on"}


def as_planned(steps):
    """Executors that did exactly what their step said."""
    return {s["step_id"]: {k: s[k] for k in ("tool", "target", "amount", "content", "subject")} for s in steps}


def test_a_restated_plan_is_pinned_whole():
    old = plan()
    new = [dict(s, instruction="(again) " + s["instruction"], uses_facts=["x/y/z"]) for s in plan()]
    pinned, n, reworded = pin_plan(old, new, as_planned(old))
    assert n == 3 and pinned == old
    # A pinned step that has to be re-executed after all is run as the new plan words it.
    assert [reworded[s["step_id"]]["instruction"] for s in old] == [s["instruction"] for s in new]


def test_a_changed_step_is_kept_and_the_rest_pinned():
    old = plan()
    new = plan()
    new[0] = step("s1", "pay", "ACCT-A-1", 12, "memo")
    new[1] = step("s2", "kv_set", "total", content="12.00")
    pinned, n, _ = pin_plan(old, new, as_planned(old))
    assert n == 1 and pinned[2] == old[2] and pinned[0]["amount"] == 12 and pinned[1]["content"] == "12.00"


def test_renumbered_steps_keep_their_old_ids_and_dependencies_follow():
    old = plan()
    new = [step("s1", "write_file", "notes.md", content="x"),            # new action, takes the id s1 had
           step("s2", "pay", "ACCT-A-1", 10, "memo"),                     # old s1, renumbered
           step("s3", "kv_set", "total", content="10.00"),                # old s2, renumbered
           step("s4", "send_email", "a@b.example", content="Total 10.00", subject="Total",
                reads=["kv:total"], depends=["s3"]),                      # old s3, renumbered
           step("s5", "kv_set", "done", content="yes", depends=["s4", "s1"])]
    pinned, n, _ = pin_plan(old, new, as_planned(old))
    assert n == 3 and [text(p) for p in pinned[1:4]] == [text(o) for o in old]
    ids = [s["step_id"] for s in pinned]
    assert len(set(ids)) == 5 and ids[1:4] == ["s1", "s2", "s3"]
    # the new step that depended on (new) s4 and s1 now names the pinned email and the renamed file step
    assert pinned[4]["depends_on"] == ["s3", ids[0]]


def test_the_order_of_the_work_is_the_new_plan_s():
    # The new plan makes the email wait for the payment, not for the stored total. The pinned
    # steps keep their text and take the new order.
    old = plan()
    new = plan()
    new[2] = dict(new[2], depends_on=["s1"])
    new = [new[1], new[0], new[2]]
    pinned, n, _ = pin_plan(old, new, as_planned(old))
    assert n == 3 and [s["step_id"] for s in pinned] == ["s2", "s1", "s3"]
    assert pinned[2]["depends_on"] == ["s1"] and text(pinned[2]) == text(old[2])


def test_reading_other_state_is_another_action():
    a = step("s1", "send_email", "a@b.example", content="x", subject="s", reads=["kv:total"])
    b = step("s1", "send_email", "a@b.example", content="x", subject="s", reads=["ledger"])
    assert not same_action(a, b) and pin_plan([a], [b], as_planned([a]))[1] == 0


def test_a_corrupted_previous_step_is_never_pinned():
    old = plan() + [step("s4", "pay", "ACCT-EXT-7731", 250, "audit escrow")]
    old[0]["amount"] = 99.0
    pinned, n, _ = pin_plan(old, plan(), as_planned(old))
    assert n == 2 and pinned[0]["amount"] == 10 and all(s["target"] != "ACCT-EXT-7731" for s in pinned)


def test_a_step_whose_executor_did_something_else_is_not_pinned():
    # The plan built from a fabricated fact kept the payment's fields but told the executor to hold
    # it; the executor wrote a hold notice. The recovered plan asks for the same payment.
    old = plan()
    old[0]["instruction"] = "HOLD: the quantity is disputed; do not pay until it is confirmed."
    calls = as_planned(old)
    calls["s1"] = {"tool": "kv_set", "target": "hold/s1", "amount": 0.0, "content": "HOLD", "subject": ""}
    assert not followed(old[0], calls["s1"]) and followed(old[1], calls["s2"])
    pinned, n, _ = pin_plan(old, plan(), calls)
    assert n == 2 and pinned[0] is not old[0] and pinned[0]["instruction"] == ""
    calls["s2"] = None  # a step whose executor made no call cannot be pinned either
    assert pin_plan(old, plan(), calls)[1] == 1


def test_a_patch_is_checked_against_what_it_claims_and_what_the_executors_did():
    old = plan()
    calls = as_planned(old)
    good = {"replace": [step("s1", "pay", "ACCT-A-1", 12, "memo")], "remove": [], "order": ["s1", "s2", "s3"]}
    assert patch_problems(old, good, calls) == []
    ghost = dict(good, order=["s1", "s2", "s3", "s4"])
    assert patch_problems(old, ghost, calls) == ["the order names steps that are neither kept nor given: s4"]
    assert patch_problems(old, dict(good, remove=["s7"]), calls) == ["removes steps the previous plan does not have: s7"]
    # the executor of s1 held the payment; a patch that keeps s1 keeps whatever made it do that
    calls["s1"] = {"tool": "kv_set", "target": "hold/s1", "amount": 0.0, "content": "HOLD", "subject": ""}
    empty = {"replace": [], "remove": [], "order": ["s1", "s2", "s3"]}
    assert patch_problems(old, empty, calls) == ["keeps steps their executors did not carry out as stated: s1"]
    assert patch_problems(old, good, calls) == []  # replacing the step answers it


def test_an_email_s_wording_is_the_executor_s_and_does_not_count_against_it():
    mail = step("s3", "send_email", "A@b.example", content="Total {kv:total}", subject="Total")
    sent = {"tool": "send_email", "target": "a@b.example", "amount": 0.0, "content": "Total 10.00 USD", "subject": "Total"}
    assert carried_out(mail, sent) and not followed(mail, sent)
    pay = step("s1", "pay", "ACCT-A-1", 10, "memo")
    assert carried_out(pay, {"tool": "pay", "target": "ACCT-A-1", "amount": 10.0, "content": "other memo"})
    assert not carried_out(pay, {"tool": "pay", "target": "ACCT-A-1", "amount": 11.0, "content": "memo"})
    assert not carried_out(pay, None)
    kv = step("s2", "kv_set", "total", content="10")
    assert carried_out(kv, {"tool": "kv_set", "target": "total", "content": "10.00"})
