#!/usr/bin/env python3
"""Evaluate indicators on computability, variability, and predictiveness (RQ2).

Inputs
------
A result directory containing:
  - indicators.csv      (column `Indicator Name`)
  - implementation.py   (CLI: `python implementation.py <logs_path>` -> indicator_values.csv)
    or, for precomputed indicators, indicator_values.csv (pass --values-csv)

Plus the full logs and, where learning outcomes are available, a labels CSV
(student id column + outcome column).

An indicator is *computable* if implementation.py finishes within 10 minutes
and outputs its column, and *variable* if it is computable, has at least two
distinct values, no single value covers more than 95% of learners, and less
than 50% of values are missing. *Predictiveness* is the out-of-fold Spearman
correlation of a standardized ridge regression on all variable numeric
indicators (5-fold CV, alpha chosen on the first fold assignment, repeated
over five fold assignments).

Outputs
-------
<run-dir>/indicator_values.csv     values produced by implementation.py
<run-dir>/evaluation.csv           per-indicator metrics
<run-dir>/evaluation_summary.json  aggregate metrics
<run-dir>/cv_predictions.csv       out-of-fold predictions (if labels given)

Usage
-----
python analysis/RQ2/evaluate_indicators.py results/PharmaSim/stage2_doc_browser_logs_<ts> \\
    --logs data/PharmaSim/full --labels data/PharmaSim/labels.csv
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


STUDENT_ID_ALIASES = ("student_id", "stcode", "id", "user_id")
LABEL_ALIASES = ("label", "y", "target", "score")

IMPLEMENTATION_TIMEOUT_S = 600


def _normalize_id_col(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        cl = c.lower()
        if cl in STUDENT_ID_ALIASES and c != "student_id":
            rename[c] = "student_id"
        elif cl in LABEL_ALIASES and c != "label":
            rename[c] = "label"
    return df.rename(columns=rename)


def load_labels(labels_path: Path, label_col: str | None) -> pd.Series:
    df = _normalize_id_col(pd.read_csv(labels_path))
    if "student_id" not in df.columns:
        sys.exit(f"Error: {labels_path} has no student id column; got {df.columns.tolist()}")
    if label_col is not None:
        if label_col not in df.columns:
            sys.exit(f"Error: --label-col {label_col!r} not in {labels_path}; got {df.columns.tolist()}")
        df = df.drop(columns=["label"], errors="ignore").rename(columns={label_col: "label"})
    if "label" not in df.columns:
        sys.exit(f"Error: {labels_path} has no label column (pass --label-col); got {df.columns.tolist()}")
    return pd.to_numeric(df.set_index("student_id")["label"], errors="coerce")


def run_implementation(impl_py: Path, logs_path: Path, workdir: Path) -> Path:
    """Run implementation.py in an isolated workdir, return path to indicator_values.csv.

    The implementation script writes to its CWD, so we copy it into workdir,
    run it from there, and return the produced CSV path.
    """
    impl_copy = workdir / "implementation.py"
    shutil.copy(impl_py, impl_copy)
    proc = subprocess.run(
        [sys.executable, str(impl_copy), str(logs_path.resolve())],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=IMPLEMENTATION_TIMEOUT_S,
    )
    out_csv = workdir / "indicator_values.csv"
    if proc.returncode != 0 or not out_csv.exists():
        raise RuntimeError(
            f"implementation.py failed (exit {proc.returncode}).\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return out_csv


def per_indicator_metrics(name: str, series: pd.Series, labels: pd.Series) -> dict:
    """Compute computability, variability, predictiveness metrics for one indicator.

    `series` is the indicator column indexed by student_id.
    `labels` is the label series indexed by student_id (subset that has labels).
    """
    out: dict = {"indicator": name}

    n = len(series)
    n_missing = int(series.isna().sum())
    out["n"] = n
    out["n_missing"] = n_missing
    out["missing_rate"] = n_missing / n if n else float("nan")

    numeric = pd.to_numeric(series, errors="coerce")
    is_numeric = numeric.notna().sum() >= max(1, int(0.5 * (n - n_missing)))
    out["is_numeric"] = bool(is_numeric)

    valid = numeric.dropna() if is_numeric else series.dropna()
    n_unique = int(valid.nunique())
    out["n_unique"] = n_unique
    out["unique_frac"] = n_unique / len(valid) if len(valid) else float("nan")

    if is_numeric and len(valid):
        out["mean"] = float(valid.mean())
        out["std"] = float(valid.std(ddof=0))
        q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
        out["iqr"] = float(q3 - q1)
        mode_count = valid.value_counts().iloc[0]
        out["mode_frac"] = float(mode_count / len(valid))
    else:
        out["mean"] = out["std"] = out["iqr"] = float("nan")
        if len(valid):
            mode_count = valid.value_counts().iloc[0]
            out["mode_frac"] = float(mode_count / len(valid))
        else:
            out["mode_frac"] = float("nan")

    # Degenerate if constant, >95% same value, or >50% missing
    out["degenerate"] = bool(
        n_unique <= 1
        or (not np.isnan(out["mode_frac"]) and out["mode_frac"] > 0.95)
        or out["missing_rate"] > 0.5
    )

    # Predictiveness: Spearman against labels on the overlap
    if is_numeric and len(valid):
        joined = pd.concat([numeric.rename("x"), labels.rename("y")], axis=1).dropna()
        if len(joined) >= 5 and joined["x"].nunique() > 1 and joined["y"].nunique() > 1:
            rho, p = stats.spearmanr(joined["x"], joined["y"])
            out["spearman_rho"] = float(rho)
            out["spearman_p"] = float(p)
            out["n_label_overlap"] = int(len(joined))
        else:
            out["spearman_rho"] = float("nan")
            out["spearman_p"] = float("nan")
            out["n_label_overlap"] = int(len(joined)) if len(joined) else 0
    else:
        out["spearman_rho"] = float("nan")
        out["spearman_p"] = float("nan")
        out["n_label_overlap"] = 0

    return out


def non_computable_row(name: str) -> dict:
    return {
        "indicator": name,
        "computable": False,
        "n": 0,
        "n_missing": 0,
        "missing_rate": float("nan"),
        "is_numeric": False,
        "n_unique": 0,
        "unique_frac": float("nan"),
        "mean": float("nan"),
        "std": float("nan"),
        "iqr": float("nan"),
        "mode_frac": float("nan"),
        "degenerate": True,
        "spearman_rho": float("nan"),
        "spearman_p": float("nan"),
        "n_label_overlap": 0,
    }


RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
CV_SEEDS = (0, 1, 2, 3, 4)


def _cv_ridge(X_arr: np.ndarray, y: np.ndarray, alpha: float, seed: int) -> tuple[np.ndarray, float, float]:
    """Run 5-fold CV Ridge for a given alpha/seed. Returns (oof, r2, spearman)."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.full_like(y, np.nan, dtype=float)
    for tr, te in kf.split(X_arr):
        pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha, random_state=seed))])
        pipe.fit(X_arr[tr], y[tr])
        oof[te] = pipe.predict(X_arr[te])
    ss_res = float(np.sum((y - oof) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rho, _ = stats.spearmanr(y, oof)
    return oof, float(r2), float(rho)


def aggregate_predictiveness(values: pd.DataFrame, labels: pd.Series, indicator_cols: list[str]) -> tuple[dict, pd.DataFrame | None]:
    """5-fold CV Ridge on all computable numeric indicators.

    Alpha is chosen once from RIDGE_ALPHAS by best CV R² on seed 0, then the CV
    is repeated with the remaining seeds in CV_SEEDS at the fixed alpha to
    estimate uncertainty (mean ± std of cv_r2 and cv_spearman across seeds).
    Returns (metrics, oof_df) where oof_df is the seed-0 OOF for the chosen alpha.
    """
    if not indicator_cols:
        return {"cv_n": 0, "cv_r2": None, "cv_spearman": None, "n_indicators_used": 0}, None

    X = values.set_index("student_id")[indicator_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)

    joined = X.join(labels.rename("__label__"), how="inner").dropna(subset=["__label__"])
    if len(joined) < 10:
        return {"cv_n": int(len(joined)), "cv_r2": None, "cv_spearman": None, "n_indicators_used": len(indicator_cols)}, None

    y = joined["__label__"].to_numpy(dtype=float)
    X_arr = joined[indicator_cols].to_numpy(dtype=float)

    # Alpha sweep on seed 0
    per_alpha: list[dict] = []
    best: dict | None = None
    best_oof: np.ndarray | None = None
    for alpha in RIDGE_ALPHAS:
        oof, r2, rho = _cv_ridge(X_arr, y, alpha, seed=0)
        row = {"alpha": alpha, "cv_r2": r2, "cv_spearman": rho}
        per_alpha.append(row)
        if best is None or (not np.isnan(r2) and r2 > best["cv_r2"]):
            best = row
            best_oof = oof

    # Repeat CV across seeds at the chosen alpha for uncertainty estimation
    per_seed: list[dict] = [{"seed": 0, "cv_r2": best["cv_r2"], "cv_spearman": best["cv_spearman"]}]
    for s in CV_SEEDS:
        if s == 0:
            continue
        _, r2, rho = _cv_ridge(X_arr, y, best["alpha"], seed=s)
        per_seed.append({"seed": s, "cv_r2": r2, "cv_spearman": rho})

    r2s = np.array([r["cv_r2"] for r in per_seed], dtype=float)
    rhos = np.array([r["cv_spearman"] for r in per_seed], dtype=float)

    metrics = {
        "cv_n": int(len(y)),
        "n_indicators_used": len(indicator_cols),
        "best_alpha": best["alpha"],
        "cv_r2": best["cv_r2"],
        "cv_spearman": best["cv_spearman"],
        "cv_r2_mean": float(np.nanmean(r2s)),
        "cv_r2_std": float(np.nanstd(r2s, ddof=1)) if len(r2s) > 1 else float("nan"),
        "cv_spearman_mean": float(np.nanmean(rhos)),
        "cv_spearman_std": float(np.nanstd(rhos, ddof=1)) if len(rhos) > 1 else float("nan"),
        "cv_seeds": list(CV_SEEDS),
        "per_seed": per_seed,
        "per_alpha": per_alpha,
    }
    oof_df = pd.DataFrame({"student_id": joined.index, "y_true": y, "y_pred": best_oof})
    return metrics, oof_df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="result directory with indicators.csv and implementation.py")
    ap.add_argument("--logs", type=Path, default=None, help="full logs passed to implementation.py")
    ap.add_argument("--labels", type=Path, default=None,
                    help="labels CSV (student id + outcome); omit to skip predictiveness")
    ap.add_argument("--label-col", default=None,
                    help="outcome column in the labels CSV (default: a column named label/y/target/score)")
    ap.add_argument("--values-csv", type=Path, default=None,
                    help="use an existing indicator_values.csv instead of running implementation.py")
    args = ap.parse_args()

    ind_dir = args.run_dir
    if not ind_dir.is_dir():
        sys.exit(f"Error: result directory not found at {ind_dir}")
    if args.values_csv is None and (args.logs is None or not args.logs.exists()):
        sys.exit("Error: pass --logs (existing path) or --values-csv")
    if args.labels is not None and not args.labels.exists():
        sys.exit(f"Error: labels not found at {args.labels}")

    print(f"[dir]     {ind_dir}")
    print(f"[logs]    {args.logs}")
    print(f"[labels]  {args.labels if args.labels is not None else '(none — predictiveness skipped)'}")

    indicators_csv = ind_dir / "indicators.csv"
    impl_py = ind_dir / "implementation.py"
    if not indicators_csv.exists():
        raise FileNotFoundError(indicators_csv)

    declared = pd.read_csv(indicators_csv)
    name_col = next(c for c in declared.columns if c.strip().lower() in ("indicator name", "indicator", "feature name", "name"))
    declared_names = declared[name_col].astype(str).str.strip().tolist()

    # Run implementation.py (or use a provided values CSV).
    impl_error: str | None = None
    values_path: Path | None = args.values_csv
    if values_path is None:
        if not impl_py.exists():
            raise FileNotFoundError(impl_py)
        with tempfile.TemporaryDirectory() as td:
            try:
                produced = run_implementation(impl_py, args.logs, Path(td))
                values_path = ind_dir / "indicator_values.csv"
                shutil.copy(produced, values_path)
            except Exception as e:  # noqa: BLE001 — record any runtime failure
                impl_error = str(e)

    rows: list[dict]
    if impl_error is not None or values_path is None or not values_path.exists():
        # Implementation broke — every declared indicator is non-computable.
        rows = [non_computable_row(n) for n in declared_names]
        agg = {"cv_n": 0, "cv_r2": None, "cv_spearman": None, "n_indicators_used": 0}
        oof_df = None
    else:
        values = _normalize_id_col(pd.read_csv(values_path))
        if "student_id" not in values.columns:
            raise ValueError(f"{values_path} has no student_id column; got {values.columns.tolist()}")
        values = values.set_index("student_id")

        if args.labels is not None:
            labels = load_labels(args.labels, args.label_col)
        else:
            labels = pd.Series(dtype=float, name="label")
            labels.index.name = "student_id"

        rows = []
        for name in declared_names:
            if name not in values.columns:
                rows.append(non_computable_row(name))
                continue
            m = per_indicator_metrics(name, values[name], labels)
            m["computable"] = True
            rows.append(m)

        computable_numeric = [
            r["indicator"] for r in rows
            if r["computable"] and r["is_numeric"] and not r["degenerate"]
        ]
        if args.labels is None or labels.empty:
            agg = {"cv_n": 0, "cv_r2": None, "cv_spearman": None, "n_indicators_used": len(computable_numeric)}
            oof_df = None
        else:
            agg, oof_df = aggregate_predictiveness(values.reset_index(), labels, computable_numeric)

    eval_df = pd.DataFrame(rows)
    eval_path = ind_dir / "evaluation.csv"
    eval_df.to_csv(eval_path, index=False)

    n_total = len(declared_names)
    n_computable = int(eval_df["computable"].sum())
    n_variable = int((eval_df["computable"] & ~eval_df["degenerate"]).sum())
    n_significant = int(
        eval_df["spearman_p"].lt(0.05).fillna(False).sum()
    )
    summary = {
        "indicators_declared": n_total,
        "indicators_computable": n_computable,
        "indicators_variable": n_variable,
        "indicators_label_significant_p05": n_significant,
        "computability_rate": n_computable / n_total if n_total else 0.0,
        "variability_rate": n_variable / n_total if n_total else 0.0,
        "implementation_error": impl_error,
        "aggregate_model": agg,
    }
    summary_path = ind_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    if oof_df is not None:
        oof_df.to_csv(ind_dir / "cv_predictions.csv", index=False)

    print(f"Wrote {eval_path}")
    print(f"Wrote {summary_path}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
