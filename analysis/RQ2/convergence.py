#!/usr/bin/env python3
"""Convergence of DiscoAgent's indicators with expert-crafted indicators (RQ2).

For each context with a `convergence` entry in runs.json, z-score every
indicator, average the z-scores per construct (separately for DiscoAgent and
the expert-crafted indicators), and correlate the per-learner construct means.
Framed cells pair the same construct (convergent validity); off-diagonal cells
pair different constructs (discriminant validity). Stars mark correlations
that survive Bonferroni correction over the cells of a panel (alpha = 0.05).

The sample is the learners with both DiscoAgent indicator values and a
learning outcome, as in the predictiveness analysis; missing values are
mean-imputed.

runs.json, per context:
  discoagent.dir         result directory with indicators.csv (Construct column)
                         and indicator_values.csv
  baseline_expert.dir    result directory from expert_indicators.py
  labels                 labels CSV (defines the sample)
  convergence.expert_features   {construct: [expert feature columns]}
  convergence.construct_groups  optional {construct: [DiscoAgent constructs]},
                                when the expert constructs group several of
                                DiscoAgent's constructs
  convergence.negate            optional list of indicators whose direction is
                                opposite to their construct (sign flipped)

Usage
-----
python analysis/RQ2/convergence.py [--runs analysis/RQ2/runs.json] [--out-dir figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats

from runs import DEFAULT_RUNS, REPO_ROOT, display_name, load_runs, resolve

DISCO_LABEL = "Indicators by DiscoAgent"
EXPERT_LABEL = "Expert-crafted indicators"


def zscore(s: pd.Series, negate: bool = False) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    std = s.std(ddof=0)
    if std == 0 or np.isnan(std):
        return s * 0
    z = (s - s.mean()) / std
    return -z if negate else z


def disco_construct_map(cfg: dict) -> dict[str, list[str]]:
    """{expert construct: [DiscoAgent indicators]} from DiscoAgent's indicators.csv."""
    ind = pd.read_csv(resolve(cfg["discoagent"]["dir"]) / "indicators.csv")
    groups = cfg["convergence"].get("construct_groups") or {}
    to_group = {member: group for group, members in groups.items() for member in members}
    out: dict[str, list[str]] = {}
    for _, row in ind.iterrows():
        construct = to_group.get(row["Construct"], row["Construct"])
        out.setdefault(construct, []).append(str(row["Indicator Name"]).strip())
    return out


def load_merged(cfg: dict) -> pd.DataFrame:
    """DiscoAgent + expert indicator values, restricted to learners with DiscoAgent
    values and a label; numeric columns are mean-imputed."""
    disco = pd.read_csv(resolve(cfg["discoagent"]["dir"]) / "indicator_values.csv")
    expert = pd.read_csv(resolve(cfg["baseline_expert"]["dir"]) / "indicator_values.csv")
    labels = pd.read_csv(resolve(cfg["labels"]))
    for df in (disco, expert, labels):
        df["student_id"] = df["student_id"].astype(str)
    keep = set(disco["student_id"]) & set(labels["student_id"])
    disco = disco[disco["student_id"].isin(keep)]
    merged = disco.merge(expert, on="student_id", how="left")
    for col in merged.columns:
        if col == "student_id":
            continue
        s = pd.to_numeric(merged[col], errors="coerce")
        if s.notna().any():
            merged[col] = s.fillna(s.mean())
    return merged


def construct_means(merged: pd.DataFrame, cols: list[str], negate: set[str]) -> pd.Series:
    zs = pd.concat([zscore(merged[c], c in negate) for c in cols if c in merged.columns], axis=1)
    return zs.mean(axis=1)


def construct_blocks(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-learner construct means: (DiscoAgent, expert), rows aligned."""
    conv = cfg["convergence"]
    expert_map: dict[str, list[str]] = conv["expert_features"]
    disco_map = disco_construct_map(cfg)
    negate = set(conv.get("negate") or [])
    merged = load_merged(cfg)
    disco = pd.DataFrame({c: construct_means(merged, disco_map[c], negate)
                          for c in expert_map if c in disco_map})
    expert = pd.DataFrame({c: construct_means(merged, cols, negate)
                           for c, cols in expert_map.items()})
    return disco, expert


def _short(label: str, width: int = 32) -> str:
    return label if len(label) <= width else label[: width - 1] + "…"


def plot_blocks(blocks: dict[str, tuple[pd.DataFrame, pd.DataFrame]], out_path: Path) -> None:
    """One panel per context: DiscoAgent constructs (rows) x expert constructs (cols)."""
    def wrap_last_space(s: str) -> str:
        idx = s.rfind(" ")
        return s if idx < 0 else s[:idx] + "\n" + s[idx + 1:]

    panels: list[tuple[str, list[str], list[str], np.ndarray, np.ndarray, int]] = []
    for context, (disco, expert) in blocks.items():
        row_constructs = list(disco.columns)
        col_constructs = list(expert.columns)
        if not row_constructs or not col_constructs:
            continue
        R = np.full((len(row_constructs), len(col_constructs)), np.nan)
        P = np.ones_like(R)
        for i, cr in enumerate(row_constructs):
            for j, cc in enumerate(col_constructs):
                x = pd.to_numeric(disco[cr], errors="coerce").to_numpy()
                y = pd.to_numeric(expert[cc], errors="coerce").to_numpy()
                mask = np.isfinite(x) & np.isfinite(y)
                if mask.sum() < 3 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
                    continue
                res = stats.pearsonr(x[mask], y[mask])
                R[i, j] = res.statistic
                P[i, j] = res.pvalue
        m = R.size
        P_adj = np.minimum(P * max(m, 1), 1.0)
        panels.append((context, row_constructs, col_constructs, R, P_adj, len(disco)))
    if not panels:
        return

    cell = 0.75  # inches per matrix cell
    # Per-panel slot scaling; 0.78 on the first slot shrinks its cells by ~17%
    # (panel spacing also scales with the slot widths, hence not 0.9).
    scales = [0.78] + [1.0] * (len(panels) - 1)
    widths = [cell * sc * len(cols) + 0.8
              for sc, (_, _, cols, _, _, _) in zip(scales, panels)]
    max_rows = max(len(rows) for _, rows, _, _, _, _ in panels)
    fig_h = cell * max_rows + 1.8
    fig, axes = plt.subplots(
        1, len(panels), figsize=(sum(widths) + 1.2, fig_h),
        gridspec_kw={"width_ratios": widths}, squeeze=False,
    )
    im = None
    for ax, (context, rows, cols, R, P_adj, n_students) in zip(axes[0], panels):
        im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
        ax.set_adjustable("box")
        ax.set_anchor("N")
        ax.set_xticks(np.arange(len(cols)))
        ax.set_yticks(np.arange(len(rows)))
        ax.set_xticklabels([wrap_last_space(_short(c, 22)) for c in cols],
                           rotation=0, ha="center", fontsize=7.5)
        ax.set_yticklabels([wrap_last_space(_short(c, 22)) for c in rows],
                           fontsize=7.5, rotation=90, va="center", ha="center")
        ax.tick_params(axis="both", length=0)
        ax.tick_params(axis="y", pad=10)
        for i in range(len(rows)):
            for j in range(len(cols)):
                v = R[i, j]
                if not np.isfinite(v):
                    continue
                star = "*" if P_adj[i, j] < 0.05 else ""
                ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center",
                        fontsize=8, color="white" if abs(v) > 0.55 else "black")
        # Frame the same-construct cells (convergent validity).
        for i, cr in enumerate(rows):
            if cr in cols:
                j = cols.index(cr)
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       fill=False, edgecolor="black", linewidth=1.8))
        ax.set_title(f"{display_name(context)} (n={n_students})", fontsize=10, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)

    left, right, bottom, top = 0.08, 0.88, 0.20, 0.92
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=0.15)

    # Equal-aspect panels shrink inside their slots, so place the x-axis span
    # and label relative to where the panels (incl. tick labels) actually end.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    panels_bottom = min(
        inv.transform((0, ax.get_tightbbox(renderer).y0))[1] for ax in axes[0]
    )
    span_y = panels_bottom - 0.02
    boxes = [ax.get_position() for ax in axes[0]]
    box_bottom, box_top = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
    fig.supxlabel(EXPERT_LABEL, fontsize=10, y=span_y - 0.015, va="top")
    fig.supylabel(DISCO_LABEL, fontsize=10, x=0.015, y=(box_bottom + box_top) / 2)

    # Span indicators: a thin bracket-like line above the supxlabel spanning the
    # panels, and a matching one to the right of the supylabel.
    bracket_kw = dict(transform=fig.transFigure, color="black", linewidth=0.7,
                      clip_on=False)
    fig.add_artist(Line2D([left, right], [span_y, span_y], **bracket_kw))
    tick_h = 0.01
    fig.add_artist(Line2D([left, left], [span_y, span_y + tick_h], **bracket_kw))
    fig.add_artist(Line2D([right, right], [span_y, span_y + tick_h], **bracket_kw))
    span_x = 0.045
    fig.add_artist(Line2D([span_x, span_x], [box_bottom, box_top], **bracket_kw))
    tick_w = 0.008
    fig.add_artist(Line2D([span_x, span_x + tick_w], [box_bottom, box_bottom], **bracket_kw))
    fig.add_artist(Line2D([span_x, span_x + tick_w], [box_top, box_top], **bracket_kw))

    if im is not None:
        # Colorbar spans the vertical extent of the last panel.
        last = boxes[-1]
        cbar_ax = fig.add_axes([0.9, last.y0, 0.014, last.height])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Pearson's r", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help=f"default: {DEFAULT_RUNS}")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures", help="default: figures/")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    blocks = {
        context: construct_blocks(runs[context])
        for context in sorted(runs, key=display_name)
        if runs[context].get("convergence")
    }
    if not blocks:
        print("No context has a `convergence` entry in runs.json")
        return 1
    out = args.out_dir / "construct_validity_human_Disco.pdf"
    plot_blocks(blocks, out)
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
