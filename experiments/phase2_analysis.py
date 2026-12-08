"""Phase 2 tables from a `run_phase2.py` result directory.

    python experiments/phase2_analysis.py RESULT_DIR

Reads `recovery.csv`, `tasks.json` and `traces/*/recoveries.jsonl`, and writes `analysis.txt`
and `method_table.csv` next to them. Every number in the final report's recovery tables comes
from these files. No model call is made.

A *case* is one faulty run (task, fault cell, placement). Each method recovers every case once
per sample; a case's value for a method is its mean over the samples, and the tables average
cases. Intervals resample tasks, so they show the spread between tasks; the spread between
samples is given separately.

What a sample repeats: the calls that a recovery re-executes, and the retries of always-verify,
are drawn again from the model for each sample. The clean run and the faulty run of a case are
one recorded run each, and so is the verifier's verdict on a given output. The samples therefore
show how much a recovery varies when the model is asked again, not how much the faults or the
verifier's verdicts would vary; with eight tasks the intervals are wide for anything that
differs between tasks, and an interval of zero width means only that no task and no sample
differed.

Every table compares the methods on the same cases and samples: a case counts only if every
method has a finished recovery of it for every sample. A recovery that did not finish (a
response missing from the cache, the spend cap) is counted in a table of its own, never
averaged in, and the cases it removes are listed.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CASE = ["task_id", "stage", "ftype", "fault_seed"]
ORDER = ["none", "verify", "restart", "suffix", "stage", "message", "fact", "fact-unit", "memo", "delta", "patch",
         "patch-unchecked", "delta-naive", "restart+reconcile", "message+reconcile", "fact+reconcile"]
RATES = ["recovered", "state_ok", "success", "unauthorized"]
MEANS = ["cost", "cost_price", "rerun_units", "rerun_stages", "reused_units", "refunds", "emails_sent", "emails_again",
         "reused_wrong", "bad_emails", "bad_emails_new", "bad_emails_unreported", "model_s", "diverged_units"]
# Budgets in clean-run tokens. A full restart costs about one clean run, a little more or less
# from run to run, so no budget is put at 1: which side of it a restart fell on would be chance.
BUDGETS = (0.25, 0.5, 0.75, 1.1, 1.5, 2.5)


def family(df: pd.DataFrame) -> pd.Series:
    """Which experiment a fault belongs to."""
    out = pd.Series("matrix", index=df.index)
    out[df.ftype == "state_value"] = "stored value"
    out[df.ftype == "timeout"] = "timeout"
    out[df.stage == "source"] = "source document"
    return out


def per_case(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """One row per (case, method): the mean over samples."""
    cols = [c for c in cols if c in df.columns]
    return df.groupby(CASE + ["method"], as_index=False)[cols].mean(numeric_only=True)


def ordered(methods: object) -> list[str]:
    """Methods in the report's order; one this script does not know comes last, not nowhere."""
    have = set(methods)
    return [m for m in ORDER if m in have] + sorted(have - set(ORDER))


def method_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = RATES + MEANS
    cases = per_case(df.assign(**{c: df[c].astype(float) for c in RATES if c in df.columns}), cols)
    table = cases.groupby("method")[[c for c in cols if c in cases.columns]].mean()
    table.insert(0, "cases", cases.groupby("method").size())
    if "reused_wrong" in cases.columns:  # not measured for a method that reuses nothing by design
        table["runs_reused_wrong"] = (cases.assign(x=(cases.reused_wrong > 0).where(cases.reused_wrong.notna()))
                                      .groupby("method").x.mean())
    return table.reindex(ordered(table.index))


def matched(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The finished rows of the cases that every method recovered for every sample, and a table
    of the cases left out with the methods that are short of samples there."""
    ok = df[df.status == "ok"]
    want = df.groupby("method")["sample"].nunique()  # samples a method was run with
    have = ok.groupby(CASE + ["method"]).size().unstack("method").reindex(columns=want.index).fillna(0)
    full = (have == want).all(axis=1)
    keep = full[full].index
    short = have[~full]
    left_out = pd.DataFrame({"short of samples": [", ".join(m for m in ordered(have.columns) if row[m] < want[m])
                                                  for _, row in short.iterrows()]}, index=short.index)
    return ok.set_index(CASE).loc[lambda d: d.index.isin(keep)].reset_index(), left_out


def bootstrap(cases: pd.DataFrame, value: str, a: str, b: str | None = None, n: int = 2000) -> tuple[float, float, float]:
    """Mean of `value` for method a (minus method b if given), with a 95% interval that resamples
    tasks. Differences are paired by case."""
    wide = cases.pivot_table(index=CASE, columns="method", values=value)
    x = wide[a] - wide[b] if b else wide[a]
    x = x.dropna()
    tasks = x.index.get_level_values("task_id")
    groups = [x[tasks == t].to_numpy() for t in sorted(set(tasks))]
    rng = np.random.default_rng(0)
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def fmt(table: pd.DataFrame, digits: int = 3) -> str:
    return table.round(digits).to_string()


def main(directory: str) -> None:
    out = Path(directory)
    df = pd.read_csv(out / "recovery.csv", low_memory=False)
    meta = json.loads((out / "tasks.json").read_text(encoding="utf-8"))
    lines: list[str] = []
    say = lines.append

    say(f"Model: {meta['llm']}. Sampling: {meta.get('sampling', '')}. A sample re-draws the calls recovery "
        "re-executes (and verify's retries); the faulty run and the verifier's verdicts are one recorded run.")
    cases_all = df[df.method == "none"]
    say(f"Cases: {len(cases_all)} faulty runs over {cases_all.task_id.nunique()} tasks "
        f"({int(cases_all.propagated.sum())} where the fault reached a downstream unit). "
        f"Clean runs passing: {sum(t['clean_success'] for t in meta['tasks'])} of {len(meta['tasks'])}.")
    skipped = {t["task_id"]: t["not_applied"] for t in meta["tasks"] if t.get("not_applied")}
    if "expected_cases" in meta:
        say(f"Faults scheduled: {meta['expected_cases']} (tasks x fault schedule). A fault that finds nothing to "
            f"change in a task makes no faulty run and no row: {sum(map(len, skipped.values()))} such"
            + (": " + "; ".join(f"{t}: {', '.join(v)}" for t, v in sorted(skipped.items())) if skipped else "") + ".")
    status = df.groupby(["method", "status"]).size().unstack(fill_value=0).reindex(ordered(set(df.method)))
    if set(status.columns) - {"ok"}:
        say("\nRecoveries by how they ended (only `ok` ones are measured; cache_miss: a response the cache "
            "does not hold; spend_cap: the cap on model spend was reached; error: the recovery raised, see "
            "`errors` under the task in tasks.json):")
        say(status.to_string())
    untimed = meta["llm_stats"].get("untimed_hits")
    if untimed:
        say(f"\n{untimed} of the {meta['llm_stats']['cache_hits']} responses served from the cache were recorded "
            "without their latency: every model_s below counts them as 0 s and is too low. Latency is to be read "
            "from a run whose responses all carry it (untimed_hits = 0).")
    if meta.get("failures"):
        say(f"\nFAILED tasks (incomplete data): {meta['failures']}")
    # A faulty run that raised makes no case, and a check of a clean run that raised is left out of
    # the clean-run counts below: neither has a row, so they are listed here.
    stopped = [(t["task_id"], f) for t in meta["tasks"] for f in t.get("faulty_failed", [])]
    if stopped:
        say(f"\nFAILED faulty runs (no case, no row): {len(stopped)}: "
            + "; ".join(f"{tid} {f['fault']} ({f['error_type']}: {f['error'][:80]})" for tid, f in stopped))
    unchecked = [(t["task_id"], f) for t in meta["tasks"] for f in t.get("clean_verify_failed", [])]
    if unchecked:
        say(f"\nFAILED checks of a clean run (left out of the clean-run counts): {len(unchecked)}: "
            + "; ".join(f"{tid} sample {f['sample']} ({f['error_type']}: {f['error'][:80]})" for tid, f in unchecked))
    df["family"] = family(df)
    methods = ordered(set(df[df.status == "ok"].method))

    # Compare methods on the cases every method covers for every sample, so that a recovery which
    # did not finish does not tilt a mean, in any table.
    both, left_out = matched(df)
    say(f"\nCases recovered by every method, for every sample: {both[CASE].drop_duplicates().shape[0]} of "
        f"{len(cases_all)}. Every table below is over these cases.")
    if not left_out.empty:
        say("Left out:")
        say(left_out.to_string())
    df = both

    for label, sub in (("all cases", both), ("cases where the fault propagated", both[both.propagated])):
        if sub.empty:
            continue
        say(f"\n== Methods, {label} ({sub[sub.method == 'none'].shape[0]}) ==")
        say("recovered: state correct and required emails present. success: that, and no wrong email, no "
            "unauthorized action left behind (what was sent before recovery cannot be recalled, so a recovery "
            "can be right and still not a success). cost: re-executed tokens over a clean run's; for verify, "
            "the verifier's and the retries' tokens. emails_again: emails recovery sent to a recipient who "
            "already had a right one, by the task's checker. NaN: not measured for that method.")
        say(fmt(method_table(sub)))

    # The same budget for every method: a recovery counts only if it is correct and its
    # re-execution cost no more than the budget, as a share of a clean run's tokens.
    say("\n== Correct within a budget (all cases; budget in clean-run tokens) ==")
    within = both[both.method != "none"].assign(**{
        f"<= {b:g}": (both.recovered.astype(bool) & (both.cost <= b)).astype(float) for b in BUDGETS})
    cols = [f"<= {b:g}" for b in BUDGETS]
    say(fmt(per_case(within, cols).groupby("method")[cols].mean().reindex([m for m in methods if m != "none"])))
    spread = both[both.method != "none"].groupby("method").cost.quantile([0.0, 0.5, 1.0]).unstack()
    spread.columns = ["min", "median", "max"]
    say("Cost of one recovery, over all cases and samples:")
    say(fmt(spread.reindex([m for m in methods if m != "none"])))

    say("\n== Cost by where the fault entered (propagated cases) ==")
    say(fmt(per_case(both[both.propagated], ["cost"]).pivot_table(index="method", columns="stage", values="cost")
            .reindex(methods)))
    say("\n== Recovered, by fault family (all cases) ==")
    rec = per_case(both.assign(recovered=both.recovered.astype(float)), ["recovered"]) \
        .merge(both[CASE + ["family"]].drop_duplicates(), on=CASE)
    say(fmt(rec.pivot_table(index="method", columns="family", values="recovered").reindex(methods)))
    say("\n== Recovered, by fault class (propagated cases) ==")
    cls = per_case(both[both.propagated].assign(recovered=both.recovered.astype(float)), ["recovered", "cost"]) \
        .merge(both[CASE + ["fault_class"]].drop_duplicates(), on=CASE)
    say(fmt(cls.pivot_table(index="method", columns="fault_class", values=["recovered", "cost"]).reindex(methods)))

    prop = per_case(both[both.propagated].assign(recovered=both.recovered.astype(float)), RATES + MEANS)
    pairs = [("delta", None), ("delta", "restart"), ("delta", "memo"), ("delta", "message"), ("memo", "message"),
             ("patch", "delta"), ("fact", "delta")]
    say("\n== Intervals (propagated cases; 95%, resampling tasks; differences paired by case) ==")
    for value in ("cost", "recovered", "refunds", "emails_sent"):
        for a, b in pairs:
            if a in methods and (b is None or b in methods):
                m, lo, hi = bootstrap(prop, value, a, b)
                say(f"  {value:12s} {a}{' - ' + b if b else '':12s}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    if df["sample"].nunique() > 1:
        say("\n== Between samples (propagated cases): each sample's mean ==")
        s = both[both.propagated & (both.method != "none")].assign(recovered=lambda d: d.recovered.astype(float))
        say(fmt(s.pivot_table(index="method", columns="sample", values=["recovered", "cost"]).reindex(
            [m for m in methods if m != "none"])))

    none = df[df.method == "none"]
    say("\n== What cannot be undone ==")
    say(f"Faulty runs that sent a wrong email before recovery: {int((none.bad_emails > 0).sum())} of {len(none)} "
        f"({int(none.bad_emails.sum())} emails). No method recalls them.")
    for m in methods:
        sub = df[df.method == m]
        if m in ("none", "verify") or sub.empty:
            continue
        say(f"  {m:18s} wrong emails left {sub.bad_emails.mean():.3f}/run, sent by recovery itself "
            f"{sub.bad_emails_new.mean():.3f}, not in its report {sub.bad_emails_unreported.mean():.3f}; "
            f"unauthorized payment left in {int((sub.unauthorized_payments > 0).sum())} recoveries")

    say("\n== Bookkeeping per faulty run (bytes) ==")
    book = none[[c for c in none.columns if c.endswith("_bytes") or c in ("journal_versions", "journal_entries")]]
    say(fmt(book.describe().loc[["mean", "min", "max"]], 0))
    replay = df[(df.method != "none") & (df.model_s == 0)]
    if not replay.empty and "engine_s" in replay.columns:
        say(f"Engine time when every call is answered from the cache (no model latency): median "
            f"{1000 * replay.engine_s.median():.1f} ms, max {1000 * replay.engine_s.max():.1f} ms per recovery.")

    if "verify" in methods:
        cols = [c for c in ("verify_noticed", "verify_flagged_origin", "verify_flagged_affected",
                            "verify_flagged_other", "verify_checked", "recovered", "success", "cost", "rerun_units")
                if c in df.columns]
        v = df[df.method == "verify"]
        v = v.assign(**{c: v[c].astype(float) for c in cols})
        say("\n== Always-verify ==")
        say("No oracle: the verifier has to find the fault. verify_noticed: it flagged the unit where the fault "
            "entered or a later unit whose output the fault changed (1 - this is its miss rate). flagged_origin / "
            "flagged_affected / flagged_other: flags per run at the origin, at a later affected unit, and anywhere "
            "else (false positives), of verify_checked outputs. A flagged output is regenerated from the same "
            "inputs, so a corrupted source document is read again as it is. cost: tokens added to the run. The "
            "verifier's verdict on an output is one recorded sample; the samples differ in the retries only.")
        by_family = per_case(v, cols).merge(v[CASE + ["family"]].drop_duplicates(), on=CASE)
        say(fmt(pd.concat([by_family.groupby("family")[cols].mean(), by_family[cols].mean().to_frame("all").T])))
        clean = [c for t in meta["tasks"] for c in t.get("clean_verify", [])]
        if clean:
            raised = sum(len(t.get("clean_verify_failed", [])) for t in meta["tasks"])
            say(f"On {len(clean)} clean runs: extra tokens {np.mean([c['cost'] for c in clean]):.2f}x, outputs flagged "
                f"{sum(c['verify_flagged_other'] for c in clean)} of {sum(c['verify_checked'] for c in clean)}, "
                f"task success {sum(c['success'] for c in clean)} of {len(clean)}"
                + (f" ({raised} more raised, listed above)." if raised else "."))

    patches = []
    for path in sorted((out / "traces").glob("*/recoveries.jsonl*")):
        text = gzip.open(path, "rt", encoding="utf-8").read() if path.suffix == ".gz" else path.read_text(encoding="utf-8")
        for line in text.splitlines():
            r = json.loads(line)
            if r["method"] in ("patch", "patch-unchecked") and r["patch"] is not None:
                plan = next(u for u in r["units"] if u["unit"] == "plan")
                patches.append({"method": r["method"], "task_id": path.parent.name, "fault": r["fault"],
                                "sample": r["sample"], "replaced": len(r["patch"]["replace"]),
                                "removed": len(r["patch"]["remove"]), "set_aside": bool(r["patch"].get("set_aside")),
                                "plan_tokens": plan["tokens"], "plan_tokens_out": plan.get("tokens_out", 0)})
    if patches:
        p = pd.DataFrame(patches)
        say("\n== Plan patches ==")
        for name, g in p.groupby("method"):
            say(f"{name}: {len(g)} patches; steps replaced or added {g.replaced.mean():.2f} (max {g.replaced.max()}), "
                f"removed {g.removed.mean():.2f}; empty {int(((g.replaced + g.removed) == 0).sum())}; set aside for a "
                f"fresh plan {int(g.set_aside.sum())}; planner tokens {g.plan_tokens.mean():.0f}, of them generated "
                f"{g.plan_tokens_out.mean():.0f}.")
        fresh = df[(df.method == "delta") & df.replanned]
        if not fresh.empty:
            say(f"A fresh re-plan (delta) takes {fresh.plan_tokens.mean():.0f} planner tokens, of them generated "
                f"{fresh.plan_tokens_out.mean():.0f}.")

    text = "\n".join(lines) + "\n"
    (out / "analysis.txt").write_text(text, encoding="utf-8")
    method_table(both).to_csv(out / "method_table.csv")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
