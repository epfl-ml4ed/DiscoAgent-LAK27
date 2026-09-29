#!/usr/bin/env python3
"""Plot RQ1 context understanding: share of questions answered correctly.

Reads the judged answers.csv files listed in runs.json (see judge_answers.py),
pools the verdicts per setting over the development and the held-out
contexts, and draws a two-facet figure: one stacked bar per setting, split by
question category, with Wilson 95% CIs on the overall proportion. DiscoAgent
settings are shaded.

Verdicts come from the LLM judge column (correctness_gpt-5.4-mini by default).
A setting whose number of verdicts in a context is below the full question
count is left out for that context (partial run), except the human non-expert,
who answered only a subset of the questions.

Usage
-----
python analysis/RQ1/plot_correctness.py [--runs analysis/RQ1/runs.json] [--out figures/correctness_joint.pdf]
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = Path(__file__).resolve().parent / "runs.json"

PALETTE = [
    "#648FFF",
    "#FFB000",
    "#DC267F",
    "#5BD492",
    "#785EF0",
    "#FE6100",
    "#57D8FF",
]

# Setting key in runs.json -> label, in plotting order (top to bottom).
SETTING_LABELS = {
    "doc_only": "Doc only",
    "doc_followup": "Doc + Follow-up",
    "no_doc": "No doc",
    "no_logs": "No logs",
    "no_ui": "No UI",
    "static_llm": "Static LLM",
    "static_vlm": "Static VLM",
    "random": "Random",
    "human": "Human non-expert",
}
DISCOAGENT_KEYS = {"doc_only", "doc_followup", "no_doc", "no_logs", "no_ui"}
SUBSAMPLED_KEYS = {"human"}

CATEGORY_ORDER = ["task_requirements", "scaffolds", "constraints"]
CATEGORY_LABELS = {
    "task_requirements": "Task requirements",
    "scaffolds": "Scaffolds",
    "constraints": "Constraints",
}
CATEGORY_COLORS = {
    "task_requirements": PALETTE[0],
    "scaffolds": PALETTE[1],
    "constraints": PALETTE[3],
}


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return center - margin, center + margin


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_verdicts(csv_path: Path, column: str) -> dict[str, list[int]]:
    """Return rubric -> [0/1 verdicts] from one judged answers.csv."""
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            print(f"Skipping {csv_path}: no column {column!r} (run judge_answers.py)")
            return {}
        buckets: dict[str, list[int]] = defaultdict(list)
        for row in reader:
            verdict = (row.get(column) or "").strip()
            rubric = (row.get("rubric") or "").strip()
            if verdict in {"0", "1"} and rubric:
                buckets[rubric].append(int(verdict))
    return buckets


def collect_context(context: str, answers: dict[str, str], column: str):
    """Return [(key, label, per_category_verdicts)] for one context."""
    conditions = []
    for key in SETTING_LABELS:
        if not answers.get(key):
            continue
        csv_path = resolve(answers[key])
        if not csv_path.is_file():
            print(f"[{context}] Not a file: {csv_path}")
            continue
        buckets = load_verdicts(csv_path, column)
        if not buckets:
            continue
        per_cat = {cat: buckets.get(cat, []) for cat in CATEGORY_ORDER}
        conditions.append((key, SETTING_LABELS[key], per_cat))

    # Leave out partial runs: keep settings with the full question count.
    totals = [sum(len(v) for v in per_cat.values()) for _, _, per_cat in conditions]
    model_totals = [t for (key, _, _), t in zip(conditions, totals) if key not in SUBSAMPLED_KEYS]
    expected = max(model_totals) if model_totals else 0
    kept = []
    for (key, label, per_cat), total in zip(conditions, totals):
        if total == expected or key in SUBSAMPLED_KEYS:
            kept.append((key, label, per_cat))
        else:
            print(f"[{context}] Leaving out {key!r} (n={total}, expected {expected})")
    return kept


def pool_conditions(context_conditions: dict[str, list]):
    """Pool per-setting verdicts across contexts by concatenating lists."""
    by_key: dict[str, tuple[str, dict[str, list[int]]]] = {}
    order: list[str] = []
    for conds in context_conditions.values():
        for key, label, per_cat in conds:
            if key not in by_key:
                by_key[key] = (label, defaultdict(list))
                order.append(key)
            for cat, verdicts in per_cat.items():
                by_key[key][1][cat].extend(verdicts)
    return [(key, by_key[key][0], dict(by_key[key][1])) for key in order]


def _row_positions(conditions_rev, gap: float = 0.5) -> np.ndarray:
    """Y positions for rows, with an extra `gap` wherever rows switch between
    DiscoAgent settings and baselines."""
    y, pos, prev = [], 0.0, None
    for key, _, _ in conditions_rev:
        is_disco = key in DISCOAGENT_KEYS
        if prev is not None and is_disco != prev:
            pos += gap
        y.append(pos)
        pos += 1.0
        prev = is_disco
    return np.array(y)


def _add_discoagent_group(ax, conditions_rev, y, *, extend: str = "left") -> None:
    """Shade the plot background behind the DiscoAgent settings. `extend` is
    "left"/"right"/"none": extend the shade past the axes edge to cover y-tick
    labels sitting outside the plot area (or none)."""
    y_positions = [yi for yi, (key, _, _) in zip(y, conditions_rev) if key in DISCOAGENT_KEYS]
    if not y_positions:
        return
    y_top = max(y_positions) + 0.5
    y_bot = min(y_positions) - 0.5
    if extend == "left":
        x_start, x_end = -0.35, 1.0
    elif extend == "right":
        x_start, x_end = 0.0, 1.35
    else:
        x_start, x_end = 0.0, 1.0
    rect = Rectangle(
        (x_start, y_bot), x_end - x_start, y_top - y_bot,
        facecolor="0.90", edgecolor="none", zorder=0,
        transform=ax.get_yaxis_transform(), clip_on=False,
    )
    ax.add_patch(rect)


def _draw_axis(ax, conditions, y, categories) -> None:
    """Draw stacked bars + Wilson error bars for one facet onto `ax`.

    `conditions` is aligned with `y` (already reversed for top-to-bottom order).
    Entries with an empty per_cat render as zero-width bars, which lets two
    facets share y-axis positions even when one setting is absent."""
    for cat in categories:
        widths, lefts = [], []
        for _, _, per_cat in conditions:
            total = sum(len(per_cat.get(c, [])) for c in categories)
            widths.append(sum(per_cat.get(cat, [])) / total if total else 0.0)
            lefts.append(sum(sum(per_cat.get(c2, [])) / total if total else 0.0
                             for c2 in categories[:categories.index(cat)]))
        ax.barh(y, widths, left=lefts, color=CATEGORY_COLORS[cat],
                label=CATEGORY_LABELS[cat], edgecolor="white")

    err_xs, err_lo, err_hi, err_y = [], [], [], []
    for yi, (_, _, per_cat) in zip(y, conditions):
        total = sum(len(per_cat.get(c, [])) for c in categories)
        correct = sum(sum(per_cat.get(c, [])) for c in categories)
        if not total:
            continue
        p = correct / total
        lo, hi = wilson_ci(correct, total)
        err_xs.append(p); err_lo.append(p - lo); err_hi.append(hi - p); err_y.append(yi)
    if err_xs:
        ax.errorbar(err_xs, err_y, xerr=[err_lo, err_hi], fmt="none",
                    ecolor="black", capsize=3, elinewidth=1)

    ax.set_xlabel("Context Questions Answered Correctly")
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.grid(axis="x", linestyle=":", alpha=0.5)


def plot_two_facet(dev_conds, test_conds, dev_title: str, test_title: str, out_path: Path) -> None:
    if not dev_conds and not test_conds:
        print("No settings to plot.")
        return

    present = {cat for conds in (dev_conds, test_conds) for _, _, pc in conds for cat in pc}
    categories = [c for c in CATEGORY_ORDER if c in present]

    def _facet_n(conds) -> int:
        totals = [sum(len(per_cat.get(c, [])) for c in categories)
                  for key, _, per_cat in conds if key not in SUBSAMPLED_KEYS]
        return max(totals) if totals else 0

    if _facet_n(dev_conds):
        dev_title = f"{dev_title} (n={_facet_n(dev_conds)})"
    if _facet_n(test_conds):
        test_title = f"{test_title} (n={_facet_n(test_conds)})"

    present_keys = {key for conds in (dev_conds, test_conds) for key, _, _ in conds}
    keys = [k for k in SETTING_LABELS if k in present_keys]

    def _align(conds):
        by_key = {k: pc for k, _, pc in conds}
        return [(k, SETTING_LABELS[k], by_key.get(k, {})) for k in keys]

    dev_aligned = list(reversed(_align(dev_conds)))
    test_aligned = list(reversed(_align(test_conds)))
    display_rev = [label for _, label, _ in dev_aligned]
    y = _row_positions(dev_aligned)

    fig, axes = plt.subplots(
        1, 2, sharey=True,
        figsize=(12, 0.6 * max(3, 0.5 * len(keys) + 1.5)),
    )
    _draw_axis(axes[0], dev_aligned, y, categories)
    _draw_axis(axes[1], test_aligned, y, categories)
    axes[0].invert_xaxis()
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([""] * len(y))
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_title(dev_title, fontweight="bold")
    axes[1].set_title(test_title, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[1].legend(handles, labels, title="Category", loc="lower right",
                       bbox_to_anchor=(1.0, 1.0 / max(len(keys), 1)))
    _add_discoagent_group(axes[0], dev_aligned, y, extend="right")
    _add_discoagent_group(axes[1], test_aligned, y, extend="none")

    def _add_discoagent_label(ax, aligned, x_axes, rotation):
        ys = [yi for yi, (k, _, _) in zip(y, aligned) if k in DISCOAGENT_KEYS]
        if not ys:
            return
        ax.text(x_axes, (max(ys) + min(ys)) / 2, "DiscoAgent",
                transform=ax.get_yaxis_transform(),
                rotation=rotation, ha="center", va="center",
                color="0.3", fontweight="bold", fontsize=13, clip_on=False)

    _add_discoagent_label(axes[0], dev_aligned, x_axes=0.04, rotation=90)
    _add_discoagent_label(axes[1], test_aligned, x_axes=0.96, rotation=-90)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.35)

    fig.canvas.draw()
    pos0 = axes[0].get_position()
    pos1 = axes[1].get_position()
    mid_x = (pos0.x1 + pos1.x0) / 2
    inv = fig.transFigure.inverted()
    for yi, label in zip(y, display_rev):
        _, y_disp = axes[0].transData.transform((0, yi))
        _, y_fig = inv.transform((0, y_disp))
        fig.text(mid_x, y_fig, label, ha="center", va="center", fontsize=12)

    # Header for the middle label column, aligned with the facet titles.
    title = axes[0].title
    _, title_y = inv.transform(title.get_window_extent().get_points().mean(axis=0))
    fig.text(mid_x, title_y, "Configuration", ha="center", va="center",
             fontsize=title.get_fontsize(), fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def print_summary(name: str, conds) -> None:
    print(f"\n=== {name} ===")
    for key, label, per_cat in conds:
        correct = sum(sum(v) for v in per_cat.values())
        total = sum(len(v) for v in per_cat.values())
        print(f"  {label:18s} {correct:3d}/{total:3d} = {100 * correct / total:5.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help=f"default: {DEFAULT_RUNS}")
    ap.add_argument("--column", default="correctness_gpt-5.4-mini",
                    help="verdict column in answers.csv (default: correctness_gpt-5.4-mini)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "figures" / "correctness_joint.pdf",
                    help="default: figures/correctness_joint.pdf")
    args = ap.parse_args()

    runs = json.loads(args.runs.read_text())["contexts"]
    by_split: dict[str, dict[str, list]] = {"development": {}, "held-out": {}}
    for context, cfg in runs.items():
        conds = collect_context(context, cfg.get("answers", {}), args.column)
        if conds:
            by_split[cfg["split"]][context] = conds

    dev_pool = pool_conditions(by_split["development"])
    test_pool = pool_conditions(by_split["held-out"])
    print_summary("Development contexts", dev_pool)
    print_summary("Held-out contexts", test_pool)
    plot_two_facet(dev_pool, test_pool, "Development Contexts", "Held-out Contexts", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
