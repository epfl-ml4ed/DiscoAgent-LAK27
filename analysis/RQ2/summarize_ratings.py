#!/usr/bin/env python3
"""Summarize expert ratings of indicators (RQ2 argument-based validity).

Reads the rating CSVs listed in runs.json (exported from annotation_page.py)
and reports, for the development, held-out, and all contexts, the rates
reported in the paper: the share of indicators rated related to their
construct (primarily driven or associated) and, among related indicators, the
share with evidence-fidelity concerns per issue type.

`Construct Relevance` is 0 (unrelated), 1 (associated) or 2 (primarily driven).
`Evidence Fidelity` is a semicolon-separated set of issue labels (empty = no
issue). Evidence fidelity only counts for related indicators, since unrelated
ones would be discarded.

Usage
-----
python analysis/RQ2/summarize_ratings.py [--runs analysis/RQ2/runs.json]
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from runs import DEFAULT_RUNS, contexts_in_split, load_runs, resolve

# CSV value -> label used in the paper.
EF_LABEL_MAP = {
    "evidence": "main input",
    "context": "context",
    "transformation": "transformation",
    "other": "other",
}

APPROACH_LABELS = {"discoagent": "DiscoAgent", "baseline_llm": "Non-agentic LLM"}


def parse_ef(cell: str) -> set[str]:
    return {EF_LABEL_MAP.get(x.strip(), x.strip()) for x in cell.split(";") if x.strip()}


def load_ratings(runs: dict[str, dict], context: str, approach: str) -> tuple[list[dict], Path | None]:
    path = resolve((runs[context].get(approach) or {}).get("ratings"))
    if path is None or not path.is_file():
        print(f"  [{context}] no ratings for {approach}")
        return [], None
    with path.open(newline="") as f:
        return list(csv.DictReader(f)), path


def summarize(runs: dict[str, dict], contexts: list[str], approach: str) -> dict:
    cr_counter: Counter[str] = Counter()
    ef_label_counter: Counter[str] = Counter()
    n = related = confounded = ef_flagged_among_related = 0
    per_context: dict[str, dict] = {}

    for context in contexts:
        rows, path = load_ratings(runs, context, approach)
        ctx_n = ctx_related = 0
        for r in rows:
            cr = r["Construct Relevance"].strip()
            ef = parse_ef(r["Evidence Fidelity"])
            cr_counter[cr] += 1
            n += 1
            ctx_n += 1
            if cr in ("1", "2"):
                related += 1
                ctx_related += 1
                for lab in ef:
                    ef_label_counter[lab] += 1
                if ef:
                    ef_flagged_among_related += 1
            if cr == "1":
                confounded += 1
        per_context[context] = dict(n=ctx_n, related=ctx_related, file=str(path) if path else None)

    return dict(
        n=n,
        cr=dict(cr_counter),
        ef_labels=dict(ef_label_counter),
        related=related,
        confounded=confounded,
        ef_flagged_among_related=ef_flagged_among_related,
        per_context=per_context,
    )


def pct(x: int, n: int) -> str:
    return f"{100 * x / n:.1f}%" if n else "n/a"


def report(name: str, s: dict) -> None:
    n = s["n"]
    cr = s["cr"]
    rel = s["related"]
    print(f"\n=== {name} (n={n}) ===")
    for context, info in s["per_context"].items():
        print(f"  {context}: {info['related']}/{info['n']} related  ({info['file']})")
    print(f"  related (CR>=1)        : {rel}/{n} = {pct(rel, n)}")
    print(f"  primarily driven (CR=2): {cr.get('2', 0)}/{n} = {pct(cr.get('2', 0), n)}")
    print(f"  associated (CR=1)      : {s['confounded']}/{n} = {pct(s['confounded'], n)}")
    print(f"  unrelated (CR=0)       : {cr.get('0', 0)}/{n} = {pct(cr.get('0', 0), n)}")
    print(f"  evidence-fidelity issue (among related): "
          f"{s['ef_flagged_among_related']}/{rel} = {pct(s['ef_flagged_among_related'], rel)}")
    for label, k in sorted(s["ef_labels"].items()):
        print(f"    {label:15s}: {k}/{rel} = {pct(k, rel)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help=f"default: {DEFAULT_RUNS}")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    splits = [
        ("Development contexts", contexts_in_split(runs, "development")),
        ("Held-out contexts", contexts_in_split(runs, "held-out")),
        ("All contexts", contexts_in_split(runs, None)),
    ]
    for approach, label in APPROACH_LABELS.items():
        print(f"\n##### {label} #####")
        for name, contexts in splits:
            report(f"{label}: {name}", summarize(runs, contexts, approach))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
