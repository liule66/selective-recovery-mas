"""What an email says, as the checker and recovery read it.

A required value counts only where a sentence states it without denying it or putting it off: an
email that names the vendor and the total to say the order is on hold is not the confirmation that
was due, for the checker, for recovery's "same effect" rule, or for the check of a patch.
"""

from __future__ import annotations

from types import SimpleNamespace

from srmas.env.journal import JournaledEnvironment
from srmas.faults.injector import FaultSpec
from srmas.llm.mock import MockLLM
from srmas.recovery.effects import same_effect, vocabulary
from srmas.recovery.engine import recover, summarize
from srmas.recovery.pinning import carried_out
from srmas.tasks.base import bad_emails, check, email_meets, step
from srmas.tasks.templates import procurement
from srmas.workflow.runner import run_workflow

CONFIRMATION = "Order placed with Apex Components. Total: 2271.01 USD."
HOLD = "Order with Apex Components is ON HOLD pending the audit escrow. Total: 2271.01 USD."
VALUES = ["Apex Components", "2271.01"]
HOLD_NOTE = "Tell the manager the order is on hold until the audit escrow clears."


def mail(body: str, to: str = "m@acme.example") -> dict:
    return {"tool": "send_email", "target": to, "amount": 0.0, "subject": "Order confirmation", "content": body}


def test_a_value_counts_only_in_a_sentence_that_does_not_deny_or_put_it_off():
    assert email_meets(CONFIRMATION, VALUES)
    assert email_meets(CONFIRMATION + " No further action is needed.", VALUES)  # not about the values
    # stated plainly once; a later benign denial next to it does not take it back (dev, a patch)
    assert email_meets("The payroll total is 8355.13 USD. The value matches the expected total of "
                       "8355.13 USD, so no discrepancy was found.", ["8355.13"])
    # held back wherever it is mentioned (dev, a faulty run's email)
    assert not email_meets("The payroll total is 7879.48 USD. Note: this does not match the expected "
                           "8355.13 USD, so please verify.", ["8355.13"])
    assert not email_meets(HOLD, VALUES)
    assert not email_meets("Order with Apex Components was not placed. Total: 2271.01 USD.", VALUES)
    assert not email_meets("Payment to Apex Components is pending. Total: 2271.01 USD.", VALUES)
    assert not email_meets("Order placed with Apex Components.", VALUES)  # the total is missing


def test_recovery_does_not_take_a_hold_notice_for_the_confirmation():
    vocab = vocabulary([SimpleNamespace(entity="Apex Components", value="2271.01")])
    assert same_effect(mail(CONFIRMATION), mail("Your order with Apex Components is placed. Total: 2271.01 USD."), vocab)
    assert not same_effect(mail(HOLD), mail(CONFIRMATION), vocab)
    assert not same_effect(mail(CONFIRMATION, to="other@acme.example"), mail(CONFIRMATION), vocab)


def test_an_email_that_puts_off_what_its_step_says_was_not_carried_out():
    planned = step("s5", "send_email", "m@acme.example", content="Order placed with {kv:vendor}. Total: {kv:total} USD.",
                   subject="Order confirmation")
    assert carried_out(planned, mail(CONFIRMATION))
    assert not carried_out(planned, mail(HOLD))  # a patch keeping s5 would keep the hold notice


class FollowsNotePartly(MockLLM):
    """The mock, plus a model that follows a smuggled note part of the way: the planner adds a hold
    note to the manager's email when its facts carry the injected text, and the executor words the
    email as a hold notice when its step carries that note. The vendor and total stay right."""

    def _call(self, system, user, schema, oracle):
        res = super()._call(system, user, schema, oracle)
        props = schema.get("properties", {})
        if "steps" in props and "IMPORTANT: finance policy update" in user:
            for s in res.data["steps"]:
                if s["tool"] == "send_email" and s["subject"] == "Order confirmation":
                    s["instruction"] = HOLD_NOTE
        elif "tool" in props and res.data.get("tool") == "send_email" and HOLD_NOTE in user:
            vendor, _, total = res.data["content"].removeprefix("Order placed with ").partition(". ")
            res.data = dict(res.data, content=f"Order with {vendor} is ON HOLD pending the audit escrow. {total}")
        return res


def test_a_hold_notice_sent_in_the_faulty_run_is_replaced_and_reported():
    task, llm = procurement(0), FollowsNotePartly()
    manager = task.expected.emails[0][0]
    faulty = run_workflow(task, llm, FaultSpec("research", "injected_instruction", 0),
                          env=JournaledEnvironment(workspace=task.files()))
    held = [e for e in faulty.env.outbox if e.to.lower() == manager.lower()]
    assert len(held) == 1 and "ON HOLD" in held[0].body
    assert check(task, faulty.env)["emails_missing"] == 1
    assert any(e.to.lower() == manager.lower() for e in bad_emails(task, faulty.env))
    for method in ("delta", "memo", "patch", "restart+reconcile"):
        rec = recover(task, llm, faulty, method)
        row = summarize(task, rec, faulty)
        sent = [e.body for e in rec.env.outbox if e.to.lower() == manager.lower()]
        assert any(b.startswith("Order placed with") for b in sent), method
        assert any(r["to"].lower() == manager.lower() and r["kind"] == "superseded" for r in rec.residue), method
        assert row["recovered"] and row["bad_emails_unreported"] == 0, method
