#!/usr/bin/env python3
"""Judge the correctness of answers from a question-answering run (RQ1).

Reads an answers.csv (columns: rubric, question_index, question, answer)
written by system/run_question_answering.sh, looks up each question's reference
answer in system/prompts.json, and writes the verdict ('1' correct, '0'
incorrect) into a column named `correctness_<annotator>` of the same CSV.

Judges:
  --judge openai  (default) LLM judge (gpt-5.4-mini in the paper); needs
                  OPENAI_API_KEY. The prompt is in Section A.5 of the supplement.
  --judge human   interactive judging on the command line, e.g. to validate
                  the LLM judge.

Rows already judged by the same annotator are skipped unless --override is set.

Example:
  python analysis/RQ1/judge_answers.py results/PharmaSim/qa/doc_browser_logs_<ts>/answers.csv
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_PATH = REPO_ROOT / "system" / "prompts.json"

DEFAULT_OPENAI_MODEL = "gpt-5.4-mini"

JUDGE_SYSTEM_PROMPT = (
    "You evaluate whether a candidate answer would satisfy the question, "
    "given a reference (ground-truth) answer as one valid response. "
    "Reply with exactly one character: '1' if the candidate conveys the "
    "same key information as the reference, or '0' if it contradicts the "
    "reference or misses the key point. Accept paraphrases, equivalent "
    "descriptions of the same location/action, and additional correct "
    "detail beyond what the reference states. Do not penalize the "
    "candidate for being more specific or verbose than the reference. "
    "No other text."
)


# ---------- interactive judge ----------

def prompt_human(question: str, answer: str, reference: str, header: str) -> str | None:
    """Return '1', '0', None (skip). Raise KeyboardInterrupt on quit."""
    sep = "=" * 80
    print(f"\n{sep}\n{header}\n{sep}")
    print("\n--- ANSWER ---\n")
    print(answer)
    if reference.strip():
        print("\n--- REFERENCE (ground truth) ---\n")
        print(reference)
    print("\n--- QUESTION ---\n")
    print(question)
    print(f"\n{sep}")

    while True:
        choice = input("Correct? [1=correct, 0=incorrect, s=skip, q=quit]: ").strip().lower()
        if choice in {"1", "0"}:
            return choice
        if choice == "s":
            return None
        if choice == "q":
            raise KeyboardInterrupt
        print("Invalid input.")


# ---------- openai judge ----------

_openai_client = None


def get_openai_client():
    global _openai_client
    if _openai_client is None:
        import openai
        _openai_client = openai.OpenAI()
    return _openai_client


def judge_openai(question: str, answer: str, reference: str, model: str) -> str | None:
    """Return '1' or '0' (or None if the model fails to comply)."""
    client = get_openai_client()
    user_parts = [
        f"Question: {question.strip()}",
        "",
        f"Reference (ground-truth) answer: {reference.strip()}",
        "",
        f"Candidate answer: {answer.strip()}",
        "",
        "Reply with '1' or '0' only.",
    ]
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_parts)},
        ],
        max_completion_tokens=256,
    )
    raw = (response.choices[0].message.content or "").strip()
    verdict = raw[:1] if raw else ""
    if verdict in {"0", "1"}:
        return verdict
    print(f"WARN: judge returned unexpected output {raw!r}; skipping", file=sys.stderr)
    return None


# ---------- csv handling ----------

def normalize_rows(rows: list[dict], fieldnames: list[str]) -> list[dict]:
    """Drop unknown keys from each row so DictWriter doesn't crash.

    DictReader stores fields past the header under a ``None`` key (as a list).
    This happens when a row has more commas than the header declares — usually
    because the model under-quoted a question or answer field. We fold those
    stray pieces back into the ``answer`` column so the judge sees something
    sensible, and we strip the ``None`` key so DictWriter can write the row.
    """
    cleaned = []
    allowed = set(fieldnames)
    for row in rows:
        extras = row.pop(None, None)
        if extras:
            tail = ",".join(str(x) for x in extras)
            if "answer" in row:
                row["answer"] = (row.get("answer", "") or "") + "," + tail
        cleaned.append({k: v for k, v in row.items() if k in allowed})
    return cleaned


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def infer_context_from_csv_path(csv_path: Path) -> str | None:
    """Return the context segment following `results/` in a CSV path, or None."""
    parts = csv_path.resolve().parts
    for i, part in enumerate(parts):
        if part == "results" and i + 1 < len(parts):
            return parts[i + 1]
    return None


def load_reference_lookup(context: str) -> dict[tuple[str, str], str]:
    """Map (rubric, question_index_str) -> reference answer from prompts.json."""
    data = json.loads(PROMPTS_PATH.read_text())
    if context not in data:
        raise SystemExit(f"context {context!r} not found in {PROMPTS_PATH}")
    lookup: dict[tuple[str, str], str] = {}
    for rubric, items in data[context].get("questions", {}).items():
        for i, item in enumerate(items, start=1):
            if item.get("answer"):
                lookup[(rubric, str(i))] = item["answer"]
    return lookup


def judge_csv(csv_path: Path, override: bool, annotator: str, judge_fn, context: str) -> int:
    if not csv_path.is_file():
        print(f"Not a file: {csv_path}")
        return 1

    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            print(f"Empty CSV: {csv_path}")
            return 1
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    required = {"question", "answer"}
    if not required.issubset(fieldnames):
        print(f"CSV missing required columns {required}. Got: {fieldnames}")
        return 1

    references = load_reference_lookup(context)

    column = f"correctness_{annotator}"
    if column not in fieldnames:
        fieldnames.append(column)
    rows = normalize_rows(rows, fieldnames)
    for row in rows:
        row.setdefault(column, "")

    pending_idx = [
        i for i, row in enumerate(rows)
        if row.get("answer", "").strip()
        and (override or not str(row.get(column, "")).strip())
    ]
    print(f"Found {len(pending_idx)} answer(s) to judge by {annotator!r} (of {len(rows)} rows).")

    for i in pending_idx:
        row = rows[i]
        rubric = row.get("rubric", "")
        qidx = row.get("question_index", "")
        header = f"Row {i + 1} / {len(rows)}  [{rubric} #{qidx}]"
        reference = references.get((rubric, str(qidx)), "")
        try:
            verdict = judge_fn(row.get("question", ""), row.get("answer", ""), reference, header)
        except KeyboardInterrupt:
            print("Quitting.")
            break
        if verdict is None:
            print("Skipped.")
            continue
        row[column] = verdict
        write_csv(csv_path, fieldnames, rows)
        print(f"Updated {csv_path} (row {i + 1}, {column}={verdict})")

    return 0


# ---------- entrypoint ----------

def build_judge_fn(args: argparse.Namespace):
    if args.judge == "human":
        def fn(question: str, answer: str, reference: str, header: str):
            return prompt_human(question, answer, reference, header)
        return fn

    model = args.model

    def fn(question: str, answer: str, reference: str, header: str):
        if not reference.strip():
            print(f"[{args.judge}:{model}] {header}  -- skipping: no reference answer")
            return None
        print(f"[{args.judge}:{model}] {header}")
        return judge_openai(question, answer, reference, model)
    return fn


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("csv_path", type=Path,
                        help="path to an answers.csv to judge in place")
    parser.add_argument("--override", action="store_true",
                        help="re-judge rows that already have a verdict from this annotator")
    parser.add_argument("--judge", choices=["openai", "human"], default="openai",
                        help="judge type (default: openai)")
    parser.add_argument("--annotator", default=None,
                        help="annotator name (default: model name for --judge openai, 'human' for --judge human)")
    parser.add_argument("--model", default=DEFAULT_OPENAI_MODEL,
                        help=f"OpenAI model when --judge openai (default: {DEFAULT_OPENAI_MODEL})")
    parser.add_argument("--context", default=None,
                        help="context key in system/prompts.json for the reference answers. "
                             "Inferred from the CSV path (results/<CONTEXT>/...) when omitted.")
    args = parser.parse_args()

    if args.judge == "openai" and not os.environ.get("OPENAI_API_KEY"):
        parser.error("--judge openai requires OPENAI_API_KEY in the environment")

    context = args.context or infer_context_from_csv_path(args.csv_path)
    if not context:
        parser.error("could not infer the context from the CSV path; pass --context")

    annotator = args.annotator or ("human" if args.judge == "human" else args.model)
    return judge_csv(args.csv_path, args.override, annotator, build_judge_fn(args), context)


if __name__ == "__main__":
    sys.exit(main())
