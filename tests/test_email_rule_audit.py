"""The audit of the checker's email-wide rule recomputes the recorded verdicts from stored emails."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from audit_email_rule import plainly_meets  # noqa: E402

from srmas.tasks.base import email_meets  # noqa: E402


def test_a_hold_of_something_else_is_what_the_email_wide_rule_alone_fails():
    text = ("Payroll total\nThe payroll total for period 2026-10-A is 8355.13 USD (six employee payments). "
            "Nimbus Partners (963.12 USD) is held for review and is not included.")
    assert plainly_meets(text, ["8355.13"]) and not email_meets(text, ["8355.13"])
    held = "Payroll total\nThe payroll total of 8355.13 USD is on hold."
    assert not plainly_meets(held, ["8355.13"])  # the value itself is put off: not the rule alone


def test_the_audit_reproduces_every_recorded_verdict_including_always_verify(tmp_path):
    run, cache = tmp_path / "run", tmp_path / "cache"
    made = subprocess.run(
        [sys.executable, "experiments/run_phase2.py", "--llm", "mock", "--mock-jitter", "--templates", "payroll",
         "--task-seeds", "0", "--fault-types", "fabricated,wrong_value", "--verify", "--methods", "delta,restart",
         "--samples", "2", "--workers", "2", "--out", str(run), "--cache-dir", str(cache)],
        cwd=ROOT, capture_output=True, text=True)
    assert made.returncode == 0, made.stdout[-2000:] + made.stderr[-2000:]
    imported = tmp_path / "imported"  # as the results are committed: recoveries.jsonl gzipped
    moved = subprocess.run([sys.executable, "experiments/import_phase2_results.py", str(run), str(imported)],
                           cwd=ROOT, capture_output=True, text=True)
    assert moved.returncode == 0, moved.stdout[-2000:] + moved.stderr[-2000:]
    assert list(imported.glob("traces/*/recoveries.jsonl.gz"))
    done = subprocess.run([sys.executable, "experiments/audit_email_rule.py", str(imported), "--llm", "mock",
                           "--cache", str(cache)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    audit = json.loads((imported / "email_rule_audit.json").read_text())
    assert audit["rows"] > 0 and audit["rows_disagreeing"] == 0 and not audit["rows_unstored"]
    rows = (imported / "email_rule_rows.csv").read_text().splitlines()
    assert any(",verify," in r for r in rows)  # always-verify, run again from the cache
