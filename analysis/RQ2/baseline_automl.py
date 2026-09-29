#!/usr/bin/env python3
"""AutoML reference approach for RQ2: generic, theory-agnostic features.

Loads the logs, selects the K most frequent event types, and writes the
features in the same layout as a Stage 2 run, so they are evaluated like any
other indicator set (each feature counts as one indicator):

  results/<context>/baseline_automl_<ts>/
    config.json
    indicators.csv      one row per feature, no construct claimed
    implementation.py   automl_features.py with CONTEXT and TOP_TYPES frozen

Usage
-----
python analysis/RQ2/baseline_automl.py --context PharmaSim --logs data/PharmaSim/full
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import automl_features


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"

NO_THEORY_REASONING = (
    "Generic AutoML feature (Bosch et al. 2021 style — data-driven, no theory). "
    "Included as a predictive-ceiling reference for RQ2; no theoretical framework "
    "is claimed and no construct is targeted."
)

GENERIC_DESCRIPTIONS: dict[str, str] = {
    "n_events": "Total number of logged events for the student.",
    "n_unique_event_types": "Number of distinct event types the student produced.",
    "session_duration_s": "Elapsed seconds between the student's first and last event.",
    "events_per_minute": "Event rate: total events divided by session duration (per minute).",
    "ie_mean_s": "Mean inter-event time in seconds.",
    "ie_std_s": "Standard deviation of inter-event times in seconds.",
    "ie_median_s": "Median inter-event time in seconds.",
    "ie_p90_s": "90th percentile of inter-event times in seconds.",
    "ie_p10_s": "10th percentile of inter-event times in seconds.",
    "ie_max_s": "Maximum inter-event time in seconds.",
    "long_gap_frac": "Fraction of inter-event gaps longer than 30 seconds.",
    "events_first_quintile": "Number of events falling in the first 20% of session time.",
    "events_last_quintile": "Number of events falling in the last 20% of session time.",
}


def describe(feature: str) -> str:
    if feature in GENERIC_DESCRIPTIONS:
        return GENERIC_DESCRIPTIONS[feature]
    if feature.startswith("count__"):
        return f"Count of `{feature[len('count__'):]}` events for the student."
    if feature.startswith("share__"):
        return f"Share of `{feature[len('share__'):]}` events among all events for the student."
    return f"Generic AutoML feature `{feature}`."


def build_indicators_csv(feature_cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Indicator Name": c,
                "Description": describe(c),
                "Reasoning": NO_THEORY_REASONING,
                "Implementation Lines": "extract_features()",
            }
            for c in feature_cols
        ],
        columns=["Indicator Name", "Description", "Reasoning", "Implementation Lines"],
    )


def build_implementation(context: str, top_types: list[str]) -> str:
    """Copy automl_features.py with CONTEXT and TOP_TYPES frozen."""
    src = Path(automl_features.__file__).read_text()
    src = re.sub(r"^CONTEXT = None\b.*$", f"CONTEXT = {context!r}", src, count=1, flags=re.M)
    src = re.sub(r"^TOP_TYPES = None\b.*$", f"TOP_TYPES = {top_types!r}", src, count=1, flags=re.M)
    return src


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--context", required=True, choices=sorted(automl_features.LOADERS),
                    help="context key (selects the log loader)")
    ap.add_argument("--logs", type=Path, required=True,
                    help="logs used to select the top event types (the paper used the full logs)")
    ap.add_argument("--top-k", type=int, default=30, help="number of most frequent event types to featurize")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_ROOT, help=f"default: {RESULTS_ROOT}")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not args.logs.exists():
        sys.exit(f"Error: logs not found at {args.logs}")

    events = automl_features.LOADERS[args.context](args.logs)
    print(f"[loaded]  {len(events):,} events across {events['student_id'].nunique()} students")

    top_types = automl_features.top_event_types(events, args.top_k)
    # The feature columns are the same for every student, so one student suffices.
    one_student = events[events["student_id"] == events["student_id"].iloc[0]]
    feature_cols = [c for c in automl_features.extract_features(one_student, top_types).columns
                    if c != "student_id"]

    timestamp = datetime.now().strftime("%d%m%y_%H%M")
    result_dir = args.results_dir / args.context / f"baseline_automl_{timestamp}"
    result_dir.mkdir(parents=True, exist_ok=True)

    build_indicators_csv(feature_cols).to_csv(result_dir / "indicators.csv", index=False)
    (result_dir / "implementation.py").write_text(build_implementation(args.context, top_types))
    config = {
        "context": args.context,
        "approach": "baseline_automl",
        "logs_path": str(args.logs),
        "top_k_event_types": args.top_k,
        "n_features": len(feature_cols),
    }
    (result_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    print(f"[features] {len(feature_cols)} features")
    print(f"[wrote]   {result_dir / 'indicators.csv'}")
    print(f"[wrote]   {result_dir / 'implementation.py'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
