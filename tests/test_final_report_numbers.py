"""The final report's numbers are the ones the committed Phase 2 results give.

Regenerating `report/final/numbers.tex` from `results/` must change nothing, the report may use no
macro the results do not give, and the count of tests it prints must be the count there is.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / "report" / "final" / "numbers.tex"
needs_results = pytest.mark.skipif(
    not all((ROOT / "results" / d / "recovery.csv").exists() for d in ("phase2_dev", "phase2_heldout")),
    reason="the Phase 2 results are not in this checkout")


def macros(text: str) -> dict[str, str]:
    return dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", text, flags=re.M))


@needs_results
def test_regenerating_the_report_numbers_changes_nothing(tmp_path):
    out = tmp_path / "numbers.tex"
    done = subprocess.run([sys.executable, "experiments/make_report_numbers.py", "--out", str(out),
                           "--check", "report/final/main.tex", "--no-tests"],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr  # also: no macro the results do not give
    fresh, committed = macros(out.read_text(encoding="utf-8")), macros(NUMBERS.read_text(encoding="utf-8"))
    committed.pop("TestsTotal", None)  # counted by collecting the tests, which --no-tests leaves out
    changed = {k: (committed.get(k), fresh.get(k)) for k in set(fresh) | set(committed)
               if fresh.get(k) != committed.get(k)}
    assert not changed


@needs_results
def test_the_report_counts_the_tests_there_are():
    listed = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                            capture_output=True, text=True)
    count = sum("::" in line for line in listed.stdout.splitlines())
    assert macros(NUMBERS.read_text(encoding="utf-8")).get("TestsTotal") == str(count)


def test_the_sentence_on_unusable_answers_counts_a_call_once():
    """A call whose two answers were both unusable is one call asked again, not two (fourth blind
    review): the second answers are counted apart."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_report_numbers_under_test",
                                                  ROOT / "experiments" / "make_report_numbers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    say = module.unusable_sentence
    assert say({"unusable": 0}) == "No answer was cut off or malformed."
    assert say({"unusable": 1}) == "1 answer was cut off or not JSON and asked for again; every request is counted."
    assert say({"unusable": 62, "unusable_again": 31}) == (
        "31 answers were cut off or not JSON and asked for again, and 31 second answers too, which failed "
        "those calls; every request is counted.")
    assert say({"unusable": 3, "unusable_again": 1}).startswith("2 answers were cut off")
    assert "1 second answer too, which failed the call;" in say({"unusable": 3, "unusable_again": 1})
