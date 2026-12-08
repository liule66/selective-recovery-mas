"""Figures for the final report, drawn at their printed size.

    python experiments/make_phase2_figures.py --recovery RESULT_DIR --out report/final/figures
    python experiments/make_phase2_figures.py --bench BENCH_DIR --out report/final/figures
    python experiments/make_phase2_figures.py --resample LIVE_DIR --deterministic DET_DIR --out ...

  fig_methods    what each method re-executes and repeats, on the cases where the fault propagated
  fig_restore    restoring from the write log against a whole-database snapshot, by database size
  fig_resample   re-executed tokens when the model repeats itself against when it is re-sampled

Colors come from one validated palette (three categorical hues, checked for color-vision
deficiency against a white page); a single method is picked out in the first hue and the rest
are gray. Every bar carries its value, so nothing is read from color alone.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # font-file chatter while embedding
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from phase2_analysis import matched  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CONTEXT, LIGHT_BLUE = "#c3c2b7", "#9ec5f4"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CASE = ["task_id", "stage", "ftype", "fault_seed"]
NAMES = {"restart": "Full restart", "suffix": "Suffix replay", "message": "Message closure",
         "fact": "Fact closure", "memo": "Memoized replay", "delta": "Delta recovery", "patch": "Patch"}
OURS = "delta"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": INK,
    "axes.labelcolor": INK2, "text.color": INK, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out / name}.pdf")


def barh(ax, y: float, width: float, height: float, color: str, span: float) -> None:
    """A horizontal bar that is square at the baseline and rounded at the data end."""
    if width <= 0:
        return
    box = ax.get_window_extent()
    r_y = height / 2 * 0.55
    r_x = min(width, r_y * (span / box.width) * (box.height / (ax.get_ylim()[0] - ax.get_ylim()[1] or 1)) * -1)
    r_x = abs(r_x)
    lo, hi = y - height / 2, y + height / 2
    verts = [(0, lo), (width - r_x, lo), (width, lo), (width, lo + r_y), (width, hi - r_y), (width, hi),
             (width - r_x, hi), (0, hi), (0, lo)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
             MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=2))


def panel(ax, values: pd.Series, title: str, fmt: str, labels: bool) -> None:
    methods = list(values.index)
    span = max(float(values.max()), 1e-9) * 1.32
    ax.set_xlim(0, span)
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.figure.canvas.draw()
    for i, m in enumerate(methods):
        v = float(values[m])
        barh(ax, i, v, 0.56, BLUE if m == OURS else CONTEXT, span)
        ax.text(v + span * 0.025, i, fmt.format(v), va="center", ha="left", fontsize=7,
                color=INK, fontweight="bold" if m == OURS else "normal")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([NAMES.get(m, m) for m in methods] if labels else [])
    for tick, m in zip(ax.get_yticklabels(), methods):
        tick.set_fontweight("bold" if m == OURS else "normal")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", color=INK2, pad=5)


def per_case(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.groupby(CASE + ["method"], as_index=False)[cols].mean(numeric_only=True)


def covered(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """The rows the report's tables are computed from (`phase2_analysis.matched`: the cases every
    method of the run recovered for every sample), for the methods drawn."""
    return matched(df)[0].loc[lambda d: d.method.isin(methods)]


def fig_methods(recovery: Path, out: Path) -> None:
    df = pd.read_csv(recovery / "recovery.csv")
    methods = [m for m in NAMES if m in set(df.method)]
    df = covered(df, methods)
    df = df[df.propagated]
    cases = per_case(df.assign(kept_wrong=(df.reused_wrong > 0).astype(float) * 100),
                     ["cost", "refunds", "emails_sent", "kept_wrong"])
    table = cases.groupby("method").mean(numeric_only=True).reindex(methods)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 0.36 + 0.27 * len(methods)), gridspec_kw={"wspace": 0.16})
    panel(axes[0], table.cost, "Re-executed tokens\n(share of a clean run)", "{:.2f}", True)
    panel(axes[1], table.refunds, "Payments refunded\n(per recovery)", "{:.2f}", False)
    panel(axes[2], table.emails_sent, "Emails sent\n(per recovery)", "{:.2f}", False)
    panel(axes[3], table.kept_wrong, "Recoveries that keep\na wrong result (%)", "{:.1f}", False)
    save(fig, out, "fig_methods")


def fig_restore(bench: Path, out: Path) -> None:
    b = pd.read_csv(bench / "restore_bench.csv")
    fig, ax = plt.subplots(figsize=(3.35, 1.7))
    series = [("snapshot_restore_s", "Snapshot: restore", ORANGE), ("snapshot_s", "Snapshot: take before each run", BLUE),
              ("log_restore_s", "Write log: restore", AQUA)]
    for col, label, color in series:
        ax.plot(b["keys"], b[col] * 1e3, color=color, linewidth=1.4, marker="o", markersize=4.2,
                markeredgecolor="white", markeredgewidth=0.9, solid_capstyle="round", label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Keys already in the database")
    ax.set_ylabel("Time (ms)")
    ax.grid(color=GRID, linewidth=0.5, zorder=0)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", colors=MUTED)
    ax.minorticks_off()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    last = b.iloc[-1]
    ax.set_xlim(b["keys"].min() * 0.7, b["keys"].max() * 9)  # room on the right for the end values
    ax.set_xticks(list(b["keys"]))
    for col, label, _ in series:  # the end value of each line, in text ink
        v = last[col] * 1e3
        ax.annotate(f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms", (last["keys"], v), xytext=(6, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=7, color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=7, handlelength=1.6, borderaxespad=0.2, labelcolor=INK2)
    save(fig, out, "fig_restore")


def fig_resample(live: Path, deterministic: Path, out: Path) -> None:
    """Before and after per method: the same recoveries when a re-executed call repeats the
    recorded answer and when it is sampled again."""
    methods = ["message", "memo", "delta", "patch"]
    data = {}
    for label, path in (("repeats", deterministic), ("resampled", live)):
        df = pd.read_csv(path / "recovery.csv")
        df = df[df.method.isin(methods + ["none"])]  # matched among the methods drawn: the two runs have different sets
        df = matched(df)[0]
        df = df[df.propagated & (df.stage != "exec") & (df.method != "none")]
        data[label] = per_case(df, ["cost"]).set_index(CASE + ["method"]).cost.unstack("method")
    # Each method is compared on the cases it recovered under both conditions; where every method
    # has both, all of them use the same cases.
    have = [m for m in methods if all(m in d.columns and d[m].notna().any() for d in data.values())]
    shared = None
    for m in have:
        ok = data["repeats"][m].dropna().index.intersection(data["resampled"][m].dropna().index)
        shared = ok if shared is None else shared.intersection(ok)
    rows = {}
    for label, d in data.items():
        rows[label] = pd.Series({m: d[m].dropna().reindex(shared).dropna().mean() if m in have
                                 else (d[m].dropna().mean() if m in d.columns else float("nan")) for m in methods})
    table = pd.DataFrame(rows).reindex(methods).dropna(how="all")
    fig, ax = plt.subplots(figsize=(3.35, 0.5 + 0.32 * len(table)))
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.set_xlim(0, 1.0)
    for i, (m, r) in enumerate(table.iterrows()):
        if r.notna().all():
            ax.plot([r.repeats, r.resampled], [i, i], color=AXIS, linewidth=1.6, zorder=1, solid_capstyle="round")
        for key, color in (("repeats", LIGHT_BLUE), ("resampled", BLUE)):
            if pd.notna(r[key]):
                ax.plot(r[key], i, "o", color=color, markersize=6.5, markeredgecolor="white", markeredgewidth=1.0, zorder=3)
        hi = r.max()
        ax.text(hi + 0.03, i, "  to  ".join(f"{r[k]:.2f}" for k in ("repeats", "resampled") if pd.notna(r[k])),
                va="center", ha="left", fontsize=7, color=INK)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels([NAMES[m] for m in table.index])
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Re-executed tokens (share of a clean run)")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=6, markeredgecolor="white", label=t)
               for c, t in ((LIGHT_BLUE, "model repeats its answer"), (BLUE, "model is sampled again"))]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7,
              handletextpad=0.2, columnspacing=1.2, labelcolor=INK2)
    save(fig, out, "fig_resample")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recovery", default="")
    ap.add_argument("--bench", default="")
    ap.add_argument("--resample", default="", help="result directory with re-sampled recoveries")
    ap.add_argument("--deterministic", default="", help="result directory of the --deterministic replay")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if args.recovery:
        fig_methods(Path(args.recovery), out)
    if args.bench:
        fig_restore(Path(args.bench), out)
    if args.resample and args.deterministic:
        fig_resample(Path(args.resample), Path(args.deterministic), out)


if __name__ == "__main__":
    main()
