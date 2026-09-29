#!/usr/bin/env python3
"""Wrap expert-crafted indicators in the layout of a Stage 2 run (RQ2).

Takes a features CSV (student id + one column per expert-crafted indicator,
already computed from the logs) and writes:

  results/<context>/baseline_expert_<ts>/
    config.json
    indicators.csv         one row per feature column
    indicator_values.csv   the features, with the id column named student_id

Evaluate the result like any other run, skipping implementation.py:

  python analysis/RQ2/evaluate_indicators.py results/<context>/baseline_expert_<ts> \\
      --values-csv results/<context>/baseline_expert_<ts>/indicator_values.csv --labels <labels.csv>

Usage
-----
python analysis/RQ2/expert_indicators.py --context Pensee --features-csv path/to/expert_features.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"

STUDENT_ID_ALIASES = ("student_id", "stcode", "id", "user_id", "user")


def _find_student_id_col(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.lower() in STUDENT_ID_ALIASES:
            return c
    sys.exit(f"Error: features CSV has no student id column; got {df.columns.tolist()}")


def build_indicators_csv(feature_names: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "Indicator Name": feature_names,
        "Description": ["Expert-crafted feature."] * len(feature_names),
        "Reasoning": ["Provided as an expert baseline."] * len(feature_names),
        "Implementation Lines": ["Precomputed; see source features CSV."] * len(feature_names),
    })


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--context", required=True, help="context key (e.g. Pensee)")
    ap.add_argument("--features-csv", required=True, type=Path,
                    help="student id + one column per expert-crafted indicator")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_ROOT, help=f"default: {RESULTS_ROOT}")
    args = ap.parse_args()

    src = args.features_csv.resolve()
    if not src.is_file():
        sys.exit(f"Error: features CSV not found at {src}")

    df = pd.read_csv(src)
    sid_col = _find_student_id_col(df)
    feature_names = [c for c in df.columns if c != sid_col]
    if not feature_names:
        sys.exit("Error: features CSV has no feature columns besides the student id")

    timestamp = datetime.now().strftime("%d%m%y_%H%M")
    result_dir = args.results_dir / args.context / f"baseline_expert_{timestamp}"
    result_dir.mkdir(parents=True, exist_ok=True)

    df.rename(columns={sid_col: "student_id"}).to_csv(result_dir / "indicator_values.csv", index=False)
    build_indicators_csv(feature_names).to_csv(result_dir / "indicators.csv", index=False)
    config = {
        "context": args.context,
        "approach": "baseline_expert",
        "features_csv_source": str(src),
        "n_features": len(feature_names),
    }
    (result_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    print(f"Result dir: {result_dir}")
    print(f"Features: {len(feature_names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
