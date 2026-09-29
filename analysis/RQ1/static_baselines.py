#!/usr/bin/env python3
"""Static (non-agentic) baselines for RQ1 context understanding.

Modes:
  llm     — sends the one-paragraph environment `description` from
            system/prompts.json + all questions in a single text-only call.
            Tests whether a static LLM can infer the context from a brief
            description alone.
  vlm     — sends one screenshot (the single most informative view of the UI,
            chosen by the context expert) + all questions in a single
            multimodal call.
  random  — no model call; answers every question with a uniformly random
            "Yes" or "No". A chance-level lower bound.

The prompts are in Section A.4 of the supplement. Answers are written in the
same format as system/run_question_answering.sh, so they are judged
(judge_answers.py) and plotted (plot_correctness.py) the same way:

  results/<context>/qa/static_llm_<ts>/     (or static_vlm_<ts>, random_<ts>)
    config.json
    prompt.txt
    raw_response.txt
    usage.json
    answers.csv

Usage
-----
export ANTHROPIC_API_KEY=...
python analysis/RQ1/static_baselines.py --context PharmaSim --mode llm
python analysis/RQ1/static_baselines.py --context PharmaSim --mode vlm --screenshot data/PharmaSim/screenshot.png
python analysis/RQ1/static_baselines.py --context PharmaSim --mode random
"""

import argparse
import base64
import csv
import io
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_PATH = REPO_ROOT / "system" / "prompts.json"
DATA_ROOT = REPO_ROOT / "data"
RESULTS_ROOT = REPO_ROOT / "results"


def collect_questions(prompts: dict, context: str, rubric_filter: str | None):
    rubrics_node = prompts[context]["questions"]
    if rubric_filter:
        if rubric_filter not in rubrics_node:
            sys.exit(f"Error: rubric {rubric_filter!r} not found for context {context!r}")
        rubrics = [rubric_filter]
    else:
        rubrics = list(rubrics_node.keys())

    items = []
    for rubric in rubrics:
        for i, q in enumerate(rubrics_node[rubric], start=1):
            items.append((rubric, i, q["question"]))
    return rubrics, items


def build_user_text(items, description: str | None, has_image: bool) -> str:
    total = len(items)
    lines = [
        "You are an educational psychologist. Your task is to answer "
        f"{total} questions about a learning environment in one pass.",
        "",
    ]
    if description:
        lines += [
            "The only context you have about the learning environment is the "
            "following description:",
            "",
            description.strip(),
            "",
        ]
    if has_image:
        lines += [
            "The only context you have about the learning environment is the "
            "attached screenshot, selected as the single most informative view "
            "of the user interface. Reason from the visible UI elements, "
            "labels, and layout.",
            "",
        ]
    lines += [
        "The questions are:",
        "",
    ]
    for rubric, idx, text in items:
        lines.append(f"- [{rubric} #{idx}] {text}")
    lines += [
        "",
        f"Your deliverable is a single CSV with the columns: rubric,question_index,question,answer. "
        f"Include exactly one row per question listed above ({total} rows total). "
        "Quote fields containing commas or newlines using standard CSV quoting "
        "(double quotes, doubled inside fields). Each answer must be a clear, "
        "concrete response. If the given context does not contain enough "
        "information to answer, make your best-guess inference from what is "
        "plausible for a learning environment of this kind, and prefix the "
        "answer with \"[guess] \" so the guess is explicit.",
        "",
        "Return only the CSV inside a single fenced ```csv ... ``` block. "
        "Do not include any other text outside the fence.",
    ]
    return "\n".join(lines)


def encode_image(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower().lstrip(".")
    media_type = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "webp": "image/webp",
    }.get(suffix)
    if media_type is None:
        sys.exit(f"Error: unsupported screenshot extension {suffix!r}")
    data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
    return media_type, data


def call_anthropic(model: str, user_text: str, image: tuple[str, str] | None) -> tuple[str, dict]:
    import anthropic

    client = anthropic.Anthropic()
    content: list[dict] = []
    if image is not None:
        media_type, b64 = image
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": b64},
        })
    content.append({"type": "text", "text": user_text})

    response = client.messages.create(
        model=model,
        max_tokens=8192,
        messages=[{"role": "user", "content": content}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    usage = response.usage.model_dump() if hasattr(response.usage, "model_dump") else dict(response.usage)
    return text, usage


CSV_FENCE = re.compile(r"```(?:csv)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FIELDS = ["rubric", "question_index", "question", "answer"]


def extract_csv(text: str) -> str:
    match = CSV_FENCE.search(text)
    if match:
        return clean_csv(match.group(1).strip() + "\n")
    return clean_csv(text.strip() + "\n")


def clean_csv(csv_text: str) -> str:
    """Re-parse the model's CSV and re-emit it with proper quoting.

    The model often forgets to quote `question` fields that contain commas or
    double quotes, which makes csv.DictReader split a row into too many
    fields. The `answer` field is always the last field on the row and is
    reliably wrapped in double quotes, so we reconstruct by gluing the over-
    split pieces back into the question and keeping the final piece as the
    answer.
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames or not set(FIELDS).issubset(reader.fieldnames):
        return csv_text
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS, quoting=csv.QUOTE_MINIMAL)
    writer.writeheader()
    for row in reader:
        extras = row.get(None) or []
        if extras:
            answer = extras[-1]
            middle = extras[:-1]
            question = ",".join([row.get("question", ""), row.get("answer", ""), *middle])
        else:
            question = row.get("question", "")
            answer = row.get("answer", "")
        writer.writerow({
            "rubric": row.get("rubric", ""),
            "question_index": row.get("question_index", ""),
            "question": question,
            "answer": answer,
        })
    return out.getvalue()


def validate_csv(csv_text: str, expected_rows: int) -> int:
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames or not set(FIELDS).issubset(reader.fieldnames):
        print(f"WARN: answers.csv missing required columns. Got: {reader.fieldnames}", file=sys.stderr)
        return -1
    rows = list(reader)
    if len(rows) != expected_rows:
        print(f"WARN: expected {expected_rows} rows, got {len(rows)}", file=sys.stderr)
    return len(rows)


def merge_answers_csvs(paths: list[Path]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS, quoting=csv.QUOTE_MINIMAL)
    writer.writeheader()
    for path in paths:
        for row in csv.DictReader(io.StringIO(path.read_text())):
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    return out.getvalue()


def merge_usages(usages: list[dict]) -> dict:
    merged: dict = {}
    for u in usages:
        for k, v in u.items():
            if isinstance(v, (int, float)):
                merged[k] = merged.get(k, 0) + v
            elif k not in merged:
                merged[k] = v
    return merged


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--context", required=True, help="context key in system/prompts.json (e.g. PharmaSim)")
    p.add_argument("--mode", required=True, choices=["llm", "vlm", "random"])
    p.add_argument("--rubric", default=None, help="restrict to one question category (default: all)")
    p.add_argument("--model", default="claude-opus-4-8")
    p.add_argument("--screenshot", type=Path, default=None,
                   help="screenshot for --mode vlm (default: data/<context>/screenshot.png)")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for --mode random (default: 0)")
    p.add_argument("--split-by-rubric", action="store_true",
                   help="one model call per question category instead of one combined call (llm/vlm)")
    p.add_argument("--results-dir", type=Path, default=RESULTS_ROOT, help=f"default: {RESULTS_ROOT}")
    p.add_argument("--dry-run", action="store_true", help="build the prompt and exit without calling the model")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    prompts = json.loads(PROMPTS_PATH.read_text())
    if args.context not in prompts:
        sys.exit(f"Error: context {args.context!r} not found in {PROMPTS_PATH}")
    if args.split_by_rubric and args.mode == "random":
        sys.exit("Error: --split-by-rubric is not supported with --mode random")

    rubrics, items = collect_questions(prompts, args.context, args.rubric)
    total = len(items)

    description: str | None = None
    image: tuple[str, str] | None = None
    screenshot_path: Path | None = None
    if args.mode == "llm":
        description = prompts[args.context].get("description")
        if not description:
            sys.exit(f"Error: context {args.context!r} has no `description` in prompts.json")
    elif args.mode == "vlm":
        screenshot_path = args.screenshot or DATA_ROOT / args.context / "screenshot.png"
        if not screenshot_path.is_file():
            sys.exit(f"Error: screenshot not found at {screenshot_path}")
        image = encode_image(screenshot_path)

    timestamp = datetime.now().strftime("%d%m%y_%H%M")
    name = "random" if args.mode == "random" else f"static_{args.mode}"
    if args.rubric:
        name = f"{args.rubric}_{name}"
    result_dir = args.results_dir / args.context / "qa" / f"{name}_{timestamp}"
    result_dir.mkdir(parents=True, exist_ok=True)

    base_config = {"context": args.context, "approach": name, "model": args.model}
    if screenshot_path is not None:
        base_config["screenshot"] = str(screenshot_path)
    if args.mode == "random":
        base_config["seed"] = args.seed

    print(f"Result dir: {result_dir}")
    print(f"Context: {args.context}  Mode: {args.mode}  Rubrics: {rubrics}  Questions: {total}")

    if args.split_by_rubric:
        answers_paths: list[Path] = []
        usages: list[dict] = []
        for rubric in rubrics:
            sub_items = [it for it in items if it[0] == rubric]
            sub_text = build_user_text(sub_items, description=description, has_image=image is not None)
            (result_dir / f"prompt_{rubric}.txt").write_text(sub_text)
            sub_config = dict(base_config, prompt=sub_text, rubrics=[rubric], num_questions=len(sub_items))
            (result_dir / f"config_{rubric}.json").write_text(json.dumps(sub_config, indent=2) + "\n")
            print(f"[{rubric}] Questions: {len(sub_items)}")
            if args.dry_run:
                continue

            raw, usage = call_anthropic(args.model, sub_text, image)
            (result_dir / f"raw_response_{rubric}.txt").write_text(raw)
            (result_dir / f"usage_{rubric}.json").write_text(json.dumps(usage, indent=2) + "\n")
            csv_text = extract_csv(raw)
            answers_path = result_dir / f"answers_{rubric}.csv"
            answers_path.write_text(csv_text)
            validate_csv(csv_text, expected_rows=len(sub_items))
            answers_paths.append(answers_path)
            usages.append(usage)

        if args.dry_run:
            print("--dry-run set; skipping the model calls.")
            return 0

        merged_csv = merge_answers_csvs(answers_paths)
        (result_dir / "answers.csv").write_text(merged_csv)
        validate_csv(merged_csv, expected_rows=total)
        (result_dir / "usage.json").write_text(json.dumps(merge_usages(usages), indent=2) + "\n")
        print(f"Wrote {result_dir / 'answers.csv'}")
        return 0

    if args.mode == "random":
        user_text = f"[random baseline: {total} questions answered with uniform Yes/No; no model called]"
    else:
        user_text = build_user_text(items, description=description, has_image=image is not None)
    (result_dir / "prompt.txt").write_text(user_text)
    config = dict(base_config, prompt=user_text, rubrics=rubrics, num_questions=total)
    (result_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    if args.dry_run:
        print("--dry-run set; skipping the model call.")
        return 0

    if args.mode == "random":
        rng = random.Random(args.seed)
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=FIELDS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for rubric, idx, text in items:
            writer.writerow({"rubric": rubric, "question_index": idx, "question": text,
                             "answer": rng.choice(["Yes", "No"])})
        csv_text = out.getvalue()
        (result_dir / "raw_response.txt").write_text(csv_text)
    else:
        raw, usage = call_anthropic(args.model, user_text, image)
        (result_dir / "raw_response.txt").write_text(raw)
        (result_dir / "usage.json").write_text(json.dumps(usage, indent=2) + "\n")
        csv_text = extract_csv(raw)

    (result_dir / "answers.csv").write_text(csv_text)
    validate_csv(csv_text, expected_rows=total)
    print(f"Wrote {result_dir / 'answers.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
