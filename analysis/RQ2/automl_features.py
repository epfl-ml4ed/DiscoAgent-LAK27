#!/usr/bin/env python3
"""Generic, theory-agnostic AutoML features (RQ2 reference approach).

Per student: total and distinct event counts, session duration and event rate,
inter-event time statistics (mean, std, median, 10th/90th percentile, max),
the share of gaps longer than 30 s, event counts in the first and last session
quintiles, and count and share of the K most common event types.

This module is used in two ways:
  - baseline_automl.py imports it to pick the top event types, and
  - its source is copied into each generated implementation.py, with CONTEXT
    and TOP_TYPES frozen, so the AutoML features are computed and evaluated
    like any other indicator set: `python implementation.py <logs_path>`
    writes indicator_values.csv.

Each learning context stores its logs differently, so each needs a small loader
that returns (student_id, event_type, timestamp in ms) rows. Add one to LOADERS
to support a new context.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CONTEXT = None     # frozen in generated implementation.py
TOP_TYPES = None   # frozen in generated implementation.py


# ---------------------------------------------------------------------------
# Log loading: one adapter per context
# ---------------------------------------------------------------------------

def load_events_glacier_journalism(logs_path):
    """Parquet with stCode, eventid, eventtime (ISO string)."""
    import polars as pl

    df = pl.read_parquet(logs_path, columns=["stCode", "eventid", "eventtime"]).to_pandas()
    df = df.rename(columns={"stCode": "student_id", "eventid": "event_type", "eventtime": "ts_raw"})
    df["timestamp"] = pd.to_datetime(df["ts_raw"], errors="coerce", utc=True).astype("int64") // 10**6
    return df[["student_id", "event_type", "timestamp"]].dropna(subset=["student_id", "timestamp"])


def load_events_spectrophotometry_lab(logs_path):
    """Either a directory of *.pkl files (dict with session_code + logs), a
    single .pkl file, or a JSON list of {student_code|st_Code, logs}."""
    logs_path = Path(logs_path)
    rows = []
    if logs_path.is_dir():
        for p in sorted(logs_path.glob("*.pkl")):
            with p.open("rb") as f:
                d = pickle.load(f)
            sid = d.get("session_code") or d.get("student_code") or d.get("st_Code") or p.stem
            for e in d.get("logs", []):
                rows.append({"student_id": sid, "event_type": e.get("action"), "timestamp": e.get("timestamp")})
    elif logs_path.suffix == ".json":
        with logs_path.open() as f:
            data = json.load(f)
        for d in data:
            sid = d.get("student_code") or d.get("st_Code") or d.get("session_code")
            for e in d.get("logs", []):
                rows.append({"student_id": sid, "event_type": e.get("action"), "timestamp": e.get("timestamp")})
    elif logs_path.suffix == ".pkl":
        with logs_path.open("rb") as f:
            d = pickle.load(f)
        sid = d.get("session_code") or d.get("student_code") or d.get("st_Code")
        for e in d.get("logs", []):
            rows.append({"student_id": sid, "event_type": e.get("action"), "timestamp": e.get("timestamp")})
    else:
        raise ValueError(f"Unsupported log path: {logs_path}")
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    return df.dropna(subset=["student_id", "timestamp"])


def load_events_linear_algebra(logs_path):
    """A directory with forum_event.parquet, problem_event.parquet, and
    video_event.parquet, sharing user_id, event_type, timestamp (unix seconds).
    Event names are prefixed with their source file so identical strings
    across files stay distinct."""
    import polars as pl

    logs_path = Path(logs_path)
    if not logs_path.is_dir():
        raise ValueError(f"Log path must be a directory: {logs_path}")

    frames = []
    for source in ("forum_event", "problem_event", "video_event"):
        p = logs_path / f"{source}.parquet"
        if not p.exists():
            continue
        df = pl.read_parquet(p, columns=["user_id", "event_type", "timestamp"]).to_pandas()
        if df.empty:
            continue
        df["event_type"] = f"{source}::" + df["event_type"].astype(str)
        frames.append(df)

    if not frames:
        raise ValueError(f"No event files found under {logs_path}")

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"user_id": "student_id"})
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce") * 1000  # seconds → ms
    return df[["student_id", "event_type", "timestamp"]].dropna(subset=["student_id", "timestamp"])


def load_events_pharmasim(logs_path):
    """A directory of per-session JSON files ({session_code, logs, ...}). Each
    log has `key` (event type) and `value`. Only some event keys carry an ISO
    timestamp in `value`; untimed events are interpolated linearly between
    neighbouring timed anchors by sequence position, and extrapolated at the
    boundaries with the median inter-anchor gap."""
    logs_path = Path(logs_path)
    if not logs_path.is_dir():
        raise ValueError(f"Log path must be a directory: {logs_path}")

    rows = []
    for p in sorted(logs_path.glob("*.json")):
        with p.open() as f:
            d = json.load(f)
        sid = d.get("session_code") or p.stem
        logs = d.get("logs", [])
        if not logs:
            continue

        anchors_idx = []
        anchors_ts = []
        for i, e in enumerate(logs):
            v = e.get("value", "")
            if isinstance(v, str) and len(v) >= 19 and v[:4].isdigit() and "T" in v[:11]:
                ts = pd.to_datetime(v, errors="coerce", utc=True)
                if pd.notna(ts):
                    anchors_idx.append(i)
                    anchors_ts.append(ts.value // 10**6)  # ns → ms

        n = len(logs)
        if len(anchors_idx) >= 2:
            times = np.interp(np.arange(n), anchors_idx, anchors_ts)
            gaps = np.diff(anchors_ts) / np.maximum(np.diff(anchors_idx), 1)
            step = float(np.median(gaps)) if gaps.size else 1000.0
            for i in range(anchors_idx[0]):
                times[i] = anchors_ts[0] - (anchors_idx[0] - i) * step
            for i in range(anchors_idx[-1] + 1, n):
                times[i] = anchors_ts[-1] + (i - anchors_idx[-1]) * step
        elif len(anchors_idx) == 1:
            base = anchors_ts[0] - anchors_idx[0] * 1000.0
            times = base + np.arange(n) * 1000.0
        else:
            times = np.arange(n, dtype=float) * 1000.0

        for i, e in enumerate(logs):
            rows.append({"student_id": sid, "event_type": e.get("key"), "timestamp": float(times[i])})

    df = pd.DataFrame(rows)
    return df.dropna(subset=["student_id", "event_type", "timestamp"])


def load_events_pensee(logs_path):
    """A directory of per-user JSON files, split by prefix:
    ``events-*.json`` (login-style events),
    ``chats-*.json`` (chatbot dialogue turns with `current_state_id`),
    ``chatbot_control_group-*.json`` (control-condition written answers),
    ``writing_feedback-*.json`` (feedback requests on the draft), and
    ``video_events-*.json`` (embedded video events).

    ``username`` is used as ``student_id`` where available; otherwise the code
    after the prefix in the filename (e.g. ``events-<code>.json``).
    """
    logs_path = Path(logs_path)
    if not logs_path.is_dir():
        raise ValueError(f"Log path must be a directory: {logs_path}")

    def _sec_to_ms(t):
        try:
            f = float(t)
        except (TypeError, ValueError):
            return None
        return f * 1000.0 if f < 1e12 else f  # already ms if > ~year-3000 as seconds

    rows = []
    for p in sorted(logs_path.glob("*.json")):
        stem = p.stem
        if "-" not in stem:
            continue
        prefix, _, code = stem.partition("-")
        try:
            with p.open() as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        if prefix == "events" and isinstance(data, list):
            for e in data:
                if not isinstance(e, dict):
                    continue
                sid = e.get("username") or code
                ts = _sec_to_ms(e.get("time"))
                if ts is None:
                    continue
                rows.append({"student_id": sid, "event_type": f"login::{e.get('type', 'login')}", "timestamp": ts})

        elif prefix == "chats" and isinstance(data, dict):
            for sid, msgs in data.items():
                if not isinstance(msgs, list):
                    continue
                for m in msgs:
                    ts = _sec_to_ms(m.get("time"))
                    if ts is None:
                        continue
                    stage = m.get("current_state_id", "?")
                    rows.append({"student_id": sid, "event_type": f"chat::stage_{stage}", "timestamp": ts})

        elif prefix == "chatbot_control_group" and isinstance(data, list):
            for e in data:
                if not isinstance(e, dict):
                    continue
                sid = e.get("username") or code
                base_ts = _sec_to_ms(e.get("time"))
                keylogs_lists = e.get("keylogsList") or []
                texts = e.get("texts") or []
                for i, _text in enumerate(texts):
                    ts = None
                    if i < len(keylogs_lists) and isinstance(keylogs_lists[i], list) and keylogs_lists[i]:
                        last = keylogs_lists[i][-1]
                        if isinstance(last, dict):
                            ts = _sec_to_ms(last.get("t"))
                    if ts is None:
                        ts = base_ts
                    if ts is None:
                        continue
                    rows.append({"student_id": sid, "event_type": f"control_answer::{i}", "timestamp": ts})

        elif prefix == "writing_feedback" and isinstance(data, list):
            for e in data:
                if not isinstance(e, dict):
                    continue
                sid = e.get("username") or code
                ts = _sec_to_ms(e.get("time"))
                if ts is None:
                    continue
                rows.append({"student_id": sid, "event_type": "writing_feedback", "timestamp": ts})

        elif prefix == "video_events" and isinstance(data, list):
            for e in data:
                if not isinstance(e, dict):
                    continue
                sid = e.get("username") or code
                for y in e.get("youtube_events") or []:
                    if not isinstance(y, dict):
                        continue
                    ts = _sec_to_ms(y.get("time"))
                    if ts is None:
                        continue
                    rows.append({"student_id": sid, "event_type": f"video::{y.get('event', 'unknown')}", "timestamp": ts})

    df = pd.DataFrame(rows)
    return df.dropna(subset=["student_id", "event_type", "timestamp"])


def load_events_intro_coding_lab(logs_path):
    """A directory of database table exports; ``raw_event_log.csv`` holds one
    row per platform event (task_opened, code_submitted, hint_requested, ...)
    with a quoted ISO ``client_timestamp``. ``participant_id`` is the student id."""
    f = Path(logs_path) / "raw_event_log.csv"
    if not f.exists():
        raise ValueError(f"Event log not found: {f}")
    df = pd.read_csv(f, usecols=["participant_id", "event_type", "client_timestamp"])
    df = df.rename(columns={"participant_id": "student_id"})
    ts = pd.to_datetime(df["client_timestamp"].astype(str).str.strip('"'), errors="coerce", utc=True)
    df["timestamp"] = (ts.astype("int64") // 10**6).where(ts.notna())
    return df[["student_id", "event_type", "timestamp"]].dropna(subset=["student_id", "event_type", "timestamp"])


LOADERS = {
    "GlacierJournalism": load_events_glacier_journalism,
    "SpectrophotometryLab": load_events_spectrophotometry_lab,
    "LinearAlgebra": load_events_linear_algebra,
    "PharmaSim": load_events_pharmasim,
    "Pensee": load_events_pensee,
    "IntroCodingLab": load_events_intro_coding_lab,
}


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def top_event_types(events, top_k):
    """The top_k most frequent event types across the whole population."""
    return events["event_type"].value_counts().head(top_k).index.tolist()


def extract_features(events, top_types):
    """Per-student generic features: totals, durations, inter-event stats, and
    counts + share for the given top event types."""
    if events.empty:
        raise ValueError("No events to extract features from.")

    events = events.sort_values(["student_id", "timestamp"]).copy()
    events["ie_dt"] = events.groupby("student_id")["timestamp"].diff()

    feats = {}
    for sid, sdf in events.groupby("student_id", sort=False):
        n = len(sdf)
        ts = sdf["timestamp"].to_numpy(dtype=float)
        duration_ms = float(ts.max() - ts.min()) if n >= 2 else 0.0
        ie = sdf["ie_dt"].dropna().to_numpy(dtype=float)

        row = {
            "n_events": n,
            "n_unique_event_types": int(sdf["event_type"].nunique()),
            "session_duration_s": duration_ms / 1000.0,
            "events_per_minute": n / (duration_ms / 60000.0) if duration_ms > 0 else 0.0,
            "ie_mean_s": float(np.mean(ie) / 1000.0) if ie.size else 0.0,
            "ie_std_s": float(np.std(ie) / 1000.0) if ie.size else 0.0,
            "ie_median_s": float(np.median(ie) / 1000.0) if ie.size else 0.0,
            "ie_p90_s": float(np.quantile(ie, 0.9) / 1000.0) if ie.size else 0.0,
            "ie_p10_s": float(np.quantile(ie, 0.1) / 1000.0) if ie.size else 0.0,
            "ie_max_s": float(np.max(ie) / 1000.0) if ie.size else 0.0,
            "long_gap_frac": float(np.mean(ie > 30_000)) if ie.size else 0.0,
        }
        counts = sdf["event_type"].value_counts()
        for t in top_types:
            c = int(counts.get(t, 0))
            row[f"count__{t}"] = c
            row[f"share__{t}"] = c / n if n else 0.0
        # First / last quintile counts: a simple temporal signal
        if n >= 5:
            q_edges = np.linspace(sdf["timestamp"].min(), sdf["timestamp"].max(), 6)
            row["events_first_quintile"] = int((sdf["timestamp"] <= q_edges[1]).sum())
            row["events_last_quintile"] = int((sdf["timestamp"] >= q_edges[-2]).sum())
        else:
            row["events_first_quintile"] = 0
            row["events_last_quintile"] = 0
        feats[sid] = row

    return pd.DataFrame.from_dict(feats, orient="index").rename_axis("student_id").reset_index()


def main():
    if CONTEXT is None or TOP_TYPES is None:
        sys.exit("Run baseline_automl.py to generate an implementation.py from this module.")
    if len(sys.argv) < 2:
        sys.exit("Usage: implementation.py <logs_path>")
    events = LOADERS[CONTEXT](sys.argv[1])
    features = extract_features(events, TOP_TYPES)
    features.to_csv("indicator_values.csv", index=False)
    print(f"Wrote indicator_values.csv: {features.shape[0]} students x {features.shape[1] - 1} features")


if __name__ == "__main__":
    main()
