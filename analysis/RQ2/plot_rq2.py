#!/usr/bin/env python3
"""Plot the RQ2 figures from the runs listed in runs.json.

  indicators_relevance_fidelity.pdf
      (a) expert-rated construct relevance per context for DiscoAgent and the
      non-agentic LLM; (b) share of related indicators with evidence-fidelity
      issues, pooled across contexts, with 95% Wilson CIs.
  indicators_variability_predictiveness_by_env.pdf
      (a) share of computable and variable indicators per approach and context
      (Wilson 95% CI); (b) predictiveness (out-of-fold Spearman rho, ± std over
      five fold assignments) for contexts with learning outcomes.

Reads evaluation_summary.json (from evaluate_indicators.py) in each result
directory and the rating CSVs (from annotation_page.py).

Usage
-----
python analysis/RQ2/plot_rq2.py [--runs analysis/RQ2/runs.json] [--out-dir figures]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from runs import APPROACHES, DEFAULT_RUNS, REPO_ROOT, display_name, load_runs, resolve


PALETTE = [
    "#648FFF",
    "#FFB000",
    "#DC267F",
    "#5BD492",
    "#785EF0",
    "#FE6100",
    "#57D8FF",
]

CR_COLORS = ("#DD5555", "#DDAA55", "#55BB55")  # 0=unrelated, 1=associated, 2=primarily driven
CR_LABELS = ("Unrelated", "Associated", "Primarily driven")

RF_CONDITIONS = (("DiscoAgent", "discoagent"), ("Non-agentic LLM", "baseline_llm"))
RF_COLORS = (PALETTE[0], PALETTE[6])

# Evidence Fidelity CSV value -> display label.
EF_LABELS = {
    "evidence": "Main input",
    "transformation": "Transformation",
    "context": "Context",
    "other": "Other",
}

APPROACH_LABELS = {
    "discoagent": "DiscoAgent",
    "baseline_llm": "Non-agentic\nLLM",
    "baseline_automl": "AutoML",
    "baseline_expert": "Expert-\ncrafted",
}


@dataclass
class Condition:
    approach: str
    n_declared: int
    n_variable: int
    cv_spearman: float | None
    cv_spearman_std: float | None


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def load_condition(approach: str, run_dir: Path) -> Condition | None:
    summary_path = run_dir / "evaluation_summary.json"
    if not summary_path.exists():
        print(f"Skipping {run_dir}: no evaluation_summary.json (run evaluate_indicators.py)")
        return None
    summary = json.loads(summary_path.read_text())
    agg = summary.get("aggregate_model") or {}
    return Condition(
        approach=approach,
        n_declared=int(summary.get("indicators_declared", 0)),
        n_variable=int(summary.get("indicators_variable", 0)),
        cv_spearman=agg.get("cv_spearman"),
        cv_spearman_std=agg.get("cv_spearman_std"),
    )


def load_ratings(runs: dict[str, dict], context: str, approach: str) -> pd.DataFrame | None:
    path = resolve((runs[context].get(approach) or {}).get("ratings"))
    if path is None or not path.is_file():
        return None
    return pd.read_csv(path)


def _ef_labels(cell) -> set[str]:
    if not isinstance(cell, str):
        return set()
    return {x.strip() for x in cell.split(";") if x.strip()}


# ---------------------------------------------------------------------------
# Figure: construct relevance and evidence fidelity
# ---------------------------------------------------------------------------

def _cr_stacked_panel(ax, y, cr_triples: list[tuple[int, int, int]],
                      count_fontsize: float = 9, na_fontsize: float = 7,
                      count_color: str = "white") -> None:
    for yi, (n0, n1, n2) in zip(y, cr_triples):
        total = n0 + n1 + n2
        if total == 0:
            ax.text(0.02, yi, "n/a", va="center", ha="left", fontsize=na_fontsize, color="gray")
            continue
        left = 0.0
        for count, color in zip((n0, n1, n2), CR_COLORS):
            if count:
                w = count / total
                ax.barh([yi], [w], left=left, color=color, edgecolor="white")
                ax.text(left + w / 2, yi, f"{count}", va="center", ha="center",
                        fontsize=count_fontsize, color=count_color)
                left += w
    ax.set_xlim(0, 1.0)
    if len(y):
        ax.set_ylim(y[0] - 0.5, y[-1] + 0.5)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.grid(axis="x", linestyle=":", alpha=0.5)


def plot_relevance_fidelity(runs: dict[str, dict], out_path: Path) -> None:
    contexts = sorted(runs, key=display_name)
    # Per approach: CR triples per context (None when not rated) and pooled EF label sets.
    cr_by_cond: list[list[tuple[int, int, int] | None]] = []
    ef_by_cond: list[list[set[str]]] = []
    for _name, approach in RF_CONDITIONS:
        triples: list[tuple[int, int, int] | None] = []
        ef_rows: list[set[str]] = []
        for context in contexts:
            df = load_ratings(runs, context, approach)
            if df is None or "Construct Relevance" not in df.columns:
                triples.append(None)
                continue
            cr_all = pd.to_numeric(df["Construct Relevance"], errors="coerce")
            cr = cr_all.dropna()
            triples.append(tuple(int((cr == k).sum()) for k in range(3)))
            # EF only matters for indicators that would be used, i.e. related ones (CR >= 1).
            if "Evidence Fidelity" in df.columns:
                ef_rows += [_ef_labels(v) for v in df.loc[cr_all >= 1, "Evidence Fidelity"]]
        cr_by_cond.append(triples)
        ef_by_cond.append(ef_rows)

    with plt.rc_context({"font.size": 13}):
        _draw_relevance_fidelity(contexts, cr_by_cond, ef_by_cond, out_path)


def _draw_relevance_fidelity(
    contexts: list[str],
    cr_by_cond: list[list[tuple[int, int, int] | None]],
    ef_by_cond: list[list[set[str]]],
    out_path: Path,
) -> None:
    fig_h = 2.7
    fig = plt.figure(figsize=(14, fig_h))
    sub_a, sub_b = fig.subfigures(1, 2, width_ratios=[2.2, 1], wspace=0.02)
    # Fixed inch margins: titles and (b) legend on top; (a) legend / (b) ticks at bottom.
    top, bottom, title_y = 1 - 0.66 / fig_h, 0.42 / fig_h, 1 - 0.02 / fig_h

    # (a) Construct relevance: one stacked-bar panel per approach, contexts on the y-axis.
    axes_a = sub_a.subplots(1, len(RF_CONDITIONS), sharey=True)
    y = np.arange(len(contexts))[::-1]  # first context on top
    for ax, (name, _), triples in zip(axes_a, RF_CONDITIONS, cr_by_cond):
        _cr_stacked_panel(ax, list(y), [t or (0, 0, 0) for t in triples],
                          count_fontsize=13, na_fontsize=11, count_color="black")
        ax.set_ylim(-0.5, len(contexts) - 0.5)
        ax.set_title(name, fontsize=14, fontweight="bold", pad=4)
        ax.set_xticks([])
        ax.grid(False)
    axes_a[0].set_yticks(y)
    axes_a[0].set_yticklabels([display_name(c) for c in contexts])
    sub_a.suptitle("(a) Construct relevance", fontsize=16, fontweight="bold", y=title_y)
    sub_a.legend(
        [Patch(color=c) for c in CR_COLORS], CR_LABELS,
        loc="lower center", bbox_to_anchor=(0.5, -0.1 / fig_h), ncol=3, frameon=False, fontsize=13,
        handlelength=1.2, columnspacing=1.5,
    )
    sub_a.subplots_adjust(left=0.25, right=0.98, top=top, bottom=bottom, wspace=0.2)

    # (b) Evidence fidelity: share of related indicators with each issue type.
    ax_b = sub_b.subplots()
    categories = ["Any issue", *EF_LABELS.values()]
    n_conds = len(RF_CONDITIONS)
    bar_h = 0.8 / n_conds
    max_hi = 0.0
    for ci, ((name, _), ef_rows, color) in enumerate(zip(RF_CONDITIONS, ef_by_cond, RF_COLORS)):
        total = len(ef_rows)
        counts = [sum(bool(r) for r in ef_rows)]
        counts += [sum(key in r for r in ef_rows) for key in EF_LABELS]
        ys = np.arange(len(categories))[::-1] + 0.4 - (ci + 0.5) * bar_h
        props = [k / total if total else 0.0 for k in counts]
        ax_b.barh(ys, props, height=bar_h * 0.9, color=color, label=name)
        for yi, k, p in zip(ys, counts, props):
            if not total:
                continue
            lo, hi = wilson_ci(k, total)
            max_hi = max(max_hi, hi)
            ax_b.errorbar([p], [yi], xerr=[[p - lo], [hi - p]],
                          fmt="none", ecolor="black", capsize=2, elinewidth=0.8)
            ax_b.text(hi + 0.015, yi, f"{100 * p:.0f}%", va="center", ha="left", fontsize=10.5)
    ax_b.set_yticks(np.arange(len(categories))[::-1])
    ax_b.set_yticklabels(categories)
    ax_b.set_ylim(-0.5, len(categories) - 0.5)
    # Leave room for the percentage labels; snap to a 20% gridline.
    ax_b.set_xlim(0, min(1.0, np.ceil((max_hi + 0.08) / 0.2) * 0.2))
    ax_b.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax_b.spines[["top", "right"]].set_visible(False)
    sub_b.suptitle("(b) Evidence fidelity issues", fontsize=16, fontweight="bold", y=title_y)
    sub_b.legend(loc="upper center", bbox_to_anchor=(0.5, title_y - 0.24 / fig_h), ncol=n_conds,
                 frameon=False, fontsize=13, handlelength=1.2, columnspacing=1.5)
    sub_b.subplots_adjust(left=0.3, right=0.95, top=top, bottom=bottom)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: variability and predictiveness
# ---------------------------------------------------------------------------

def _panel_heading(ax, letter: str, title: str) -> None:
    ax.text(-0.075, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=16, fontweight="bold", ha="left", va="bottom")
    ax.text(0.0, 1.04, title, transform=ax.transAxes,
            fontsize=16, fontweight="bold", ha="left", va="bottom")


def plot_variability_predictiveness(runs: dict[str, dict], out_path: Path) -> None:
    by_cond: dict[str, dict[str, Condition]] = {}
    for context, cfg in runs.items():
        for approach in APPROACHES:
            run_dir = resolve((cfg.get(approach) or {}).get("dir"))
            if run_dir is None:
                continue
            c = load_condition(approach, run_dir)
            if c is not None:
                by_cond.setdefault(approach, {})[context] = c

    approaches = [a for a in APPROACHES if a in by_cond]
    if not approaches:
        return

    # (b) only shows contexts with a learning outcome; (a) additionally shows those without one.
    pred_contexts = sorted(
        [c for c in runs
         if any(by_cond[a].get(c) is not None and by_cond[a][c].cv_spearman is not None
                for a in approaches)],
        key=display_name,
    )
    var_contexts = sorted(
        [c for c in runs
         if any(by_cond[a].get(c) is not None and by_cond[a][c].n_declared > 0
                for a in approaches)],
        key=display_name,
    )
    color_order = pred_contexts + [c for c in var_contexts if c not in pred_contexts]
    colors = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(color_order)}

    group_width = 0.8

    def _x(gi: int, ei: int, n: int) -> float:
        bar_w = group_width / max(n, 1)
        return gi - group_width / 2 + (ei + 0.5) * bar_w

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 3.2))

    # (a) Variability: share of declared indicators that are computable and variable.
    bar_w = group_width / max(len(var_contexts), 1)
    for gi, approach in enumerate(approaches):
        for ei, context in enumerate(var_contexts):
            c = by_cond[approach].get(context)
            if c is None or c.n_declared <= 0:
                continue
            p = c.n_variable / c.n_declared
            lo, hi = wilson_ci(c.n_variable, c.n_declared)
            x = _x(gi, ei, len(var_contexts))
            ax_a.bar(x, 100 * p, width=bar_w * 0.9, color=colors[context],
                     edgecolor="white", label=display_name(context))
            ax_a.errorbar([x], [100 * p], yerr=[[100 * (p - lo)], [100 * (hi - p)]],
                          fmt="none", ecolor="black", capsize=2, elinewidth=0.7)
    ax_a.set_ylim(0, 105)
    ax_a.set_ylabel("Variable indicators (%)", fontsize=14)

    # (b) Predictiveness. A missing value means no indicator was computable, except for
    # expert-crafted indicators, which only exist for some contexts.
    na_positions: list[float] = []
    bar_w = group_width / max(len(pred_contexts), 1)
    for gi, approach in enumerate(approaches):
        for ei, context in enumerate(pred_contexts):
            x = _x(gi, ei, len(pred_contexts))
            c = by_cond[approach].get(context)
            if c is None or c.cv_spearman is None:
                if approach == "baseline_expert":
                    continue
                na_positions.append(x)
                continue
            ax_b.bar(x, c.cv_spearman, width=bar_w * 0.9, color=colors[context],
                     edgecolor="white")
            if c.cv_spearman_std is not None:
                ax_b.errorbar([x], [c.cv_spearman], yerr=[c.cv_spearman_std], fmt="none",
                              ecolor="black", capsize=2, elinewidth=0.7)
    if na_positions:
        y_lo, y_hi = ax_b.get_ylim()
        for i, x in enumerate(na_positions):
            ax_b.bar(
                x, y_hi - y_lo, width=bar_w * 0.9, bottom=y_lo,
                color="#DDDDDD", edgecolor="#888888",
                hatch="////", linewidth=0.5, zorder=1,
                label="Non-computable" if i == 0 else None,
            )
        ax_b.set_ylim(y_lo, y_hi)
        ax_b.legend(fontsize=12, loc="upper right", frameon=False)
    ax_b.axhline(0, color="black", linewidth=0.6)
    ax_b.set_ylabel(r"Predictiveness ($\rho$)", fontsize=14)

    for ax in (ax_a, ax_b):
        ax.set_xticks(range(len(approaches)))
        ax.set_xticklabels([APPROACH_LABELS[a] for a in approaches], ha="center", fontsize=14)
        ax.set_xlim(-0.5, len(approaches) - 0.5)
        ax.tick_params(axis="y", labelsize=13)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)

    _panel_heading(ax_a, "a", "Indicator variability")
    _panel_heading(ax_b, "b", "Predictiveness")

    handles, labels = ax_a.get_legend_handles_labels()
    seen: dict[str, object] = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), fontsize=13, loc="lower center",
               ncol=len(seen), frameon=False, columnspacing=0.8, handletextpad=0.4,
               handlelength=1.5)

    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=4.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help=f"default: {DEFAULT_RUNS}")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures", help="default: figures/")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    rf = args.out_dir / "indicators_relevance_fidelity.pdf"
    plot_relevance_fidelity(runs, rf)
    print(f"Saved {rf}")
    vp = args.out_dir / "indicators_variability_predictiveness_by_env.pdf"
    plot_variability_predictiveness(runs, vp)
    print(f"Saved {vp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
