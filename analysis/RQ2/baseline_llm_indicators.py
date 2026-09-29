#!/usr/bin/env python3
"""Non-agentic LLM baseline for RQ2 indicator generation.

Sends the indicator task, the theoretical constructs, the learner task, the
one-paragraph environment description, and the first ~100,000 tokens of the
sampled logs in a single text-only call (exact prompt in Section A.6 of the
supplement). The model returns indicators.csv and implementation.py as two
fenced blocks, which are written in the same layout as a Stage 2 run so they
can be evaluated and rated the same way:

  results/<context>/baseline_llm_<ts>/
    config.json
    prompt.txt
    raw_response.txt
    usage.json
    indicators.csv
    implementation.py

Usage
-----
export ANTHROPIC_API_KEY=...
python analysis/RQ2/baseline_llm_indicators.py --context PharmaSim
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import anthropic
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_PATH = REPO_ROOT / "system" / "prompts.json"
DATA_ROOT = REPO_ROOT / "data"
RESULTS_ROOT = REPO_ROOT / "results"

LOG_TOKEN_BUDGET = 100000
CHARS_PER_TOKEN = 4  # rough heuristic used only to seed the truncation search


def _render_file(path: Path) -> str:
    """Render one file as text using a decoder chosen by suffix.

    Tabular formats (parquet, xlsx, csv/tsv pickles) are dumped as CSV so the
    LLM sees the column schema. Everything else is read as UTF-8 text.
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            return pd.read_parquet(path).to_csv(index=False)
        if suffix == ".xlsx":
            return pd.read_excel(path).to_csv(index=False)
        if suffix in {".pkl", ".pickle"}:
            obj = pd.read_pickle(path)
            if isinstance(obj, pd.DataFrame):
                return obj.to_csv(index=False)
            return repr(obj)
        if suffix in {".csv", ".tsv", ".txt", ".json", ".jsonl", ".md", ""}:
            return path.read_text(errors="replace")
        return path.read_bytes().decode("utf-8", errors="replace")
    except Exception as exc:
        return f"<unreadable {path.name}: {exc}>"


def render_logs_as_text(log_path: Path) -> str:
    """Return a text rendering of the logs suitable for pasting into a prompt.

    Directories are walked in sorted order, each file rendered by ``_render_file``
    and joined with a ``# file: <name>`` header. The caller truncates the result
    to the token budget.
    """
    if log_path.is_dir():
        chunks: list[str] = []
        for child in sorted(log_path.iterdir()):
            if not child.is_file():
                continue
            chunks.append(f"# file: {child.name}")
            chunks.append(_render_file(child))
        return "\n".join(chunks)
    return _render_file(log_path)


def truncate_to_tokens(client: anthropic.Anthropic, model: str, text: str, budget: int) -> str:
    """Truncate ``text`` so its Anthropic token count is at most ``budget``.

    Uses ``client.messages.count_tokens`` and a small bisection over character
    slices.
    """
    if not text:
        return text

    def count(slice_text: str) -> int:
        resp = client.messages.count_tokens(
            model=model,
            messages=[{"role": "user", "content": slice_text}],
        )
        return resp.input_tokens

    # Pre-truncate on characters so we never send megabytes to count_tokens.
    coarse_hi = min(len(text), budget * CHARS_PER_TOKEN * 4)
    if coarse_hi == len(text):
        if count(text) <= budget:
            return text

    lo = 0
    hi = coarse_hi
    best = ""
    for _ in range(10):
        if lo >= hi:
            break
        mid = (lo + hi) // 2
        candidate = text[:mid]
        if count(candidate) <= budget:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def build_user_text(
    indicator_task: str,
    theoretical_constructs: str,
    task: str,
    description: str,
    logs_excerpt: str,
    logs_source_name: str,
    log_token_budget: int,
) -> str:
    lines = [
        indicator_task.strip(),
        "",
        theoretical_constructs.strip(),
        "",
        task.strip(),
        "",
        "A one-paragraph description of the learning environment is "
        "provided below. Use it as background context (it is the same "
        "paragraph the RQ1 LLM baseline receives).",
        "",
        description.strip(),
        "",
        f"You do not have interactive access to the environment, and you can "
        f"only see the following excerpt of the raw historical logs "
        f"(the first ~{log_token_budget} tokens of `{logs_source_name}`). "
        f"Use it to infer the log schema (columns/keys, event types, payload "
        f"shape) that your `implementation.py` will need to parse:",
        "",
        "```",
        logs_excerpt.rstrip(),
        "```",
        "",
        "You cannot run any code and cannot see any further logs. Make "
        "reasonable, defensive assumptions about the schema beyond the "
        "excerpt and document them in the indicator's Reasoning field.",
        "",
        "Because you have no filesystem access, return the two files inline "
        "as exactly two fenced blocks, in this order, and nothing else:",
        "",
        "1. ```csv ... ``` — the full contents of indicators.csv exactly as "
        "specified above (RFC 4180, columns Construct, Indicator Name, "
        "Description, Reasoning, Implementation Function).",
        "",
        "2. ```python ... ``` — the full contents of implementation.py "
        "exactly as specified above. Use only pandas, numpy, json, re, "
        "datetime, pathlib.",
    ]
    return "\n".join(lines)


def call_anthropic(client: anthropic.Anthropic, model: str, user_text: str) -> tuple[str, dict]:
    response = client.messages.create(
        model=model,
        max_tokens=16384,
        messages=[{"role": "user", "content": user_text}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    usage = response.usage.model_dump() if hasattr(response.usage, "model_dump") else dict(response.usage)
    return text, usage


CSV_FENCE = re.compile(r"```csv\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
PY_FENCE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_blocks(text: str) -> tuple[str | None, str | None]:
    csv_match = CSV_FENCE.search(text)
    py_match = PY_FENCE.search(text)
    csv_text = csv_match.group(1).rstrip() + "\n" if csv_match else None
    py_text = py_match.group(1).rstrip() + "\n" if py_match else None
    return csv_text, py_text


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--context", required=True, help="context key in system/prompts.json (e.g. PharmaSim)")
    p.add_argument("--model", default="claude-opus-4-8")
    p.add_argument("--logs", type=Path, default=None,
                   help="sampled logs (default: <data-dir>/<log_file> from prompts.json)")
    p.add_argument("--data-dir", type=Path, default=DATA_ROOT, help=f"default: {DATA_ROOT}")
    p.add_argument("--results-dir", type=Path, default=RESULTS_ROOT, help=f"default: {RESULTS_ROOT}")
    p.add_argument("--log-token-budget", type=int, default=LOG_TOKEN_BUDGET,
                   help=f"max tokens of raw logs to include in the prompt (default {LOG_TOKEN_BUDGET})")
    p.add_argument("--dry-run", action="store_true", help="build the prompt and exit without calling the model")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    prompts = json.loads(PROMPTS_PATH.read_text())
    if args.context not in prompts:
        sys.exit(f"Error: context {args.context!r} not found in {PROMPTS_PATH}")
    ctx = prompts[args.context]

    log_path = args.logs or args.data_dir / ctx["log_file"]
    if not log_path.exists():
        sys.exit(f"Error: logs not found at {log_path}")

    client = anthropic.Anthropic()
    logs_text = render_logs_as_text(log_path)
    logs_excerpt = truncate_to_tokens(client, args.model, logs_text, args.log_token_budget)

    user_text = build_user_text(
        indicator_task=prompts["indicator_task"],
        theoretical_constructs=ctx["theoretical_constructs"],
        task=ctx.get("task", ""),
        description=ctx["description"],
        logs_excerpt=logs_excerpt,
        logs_source_name=log_path.name,
        log_token_budget=args.log_token_budget,
    )

    timestamp = datetime.now().strftime("%d%m%y_%H%M")
    result_dir = args.results_dir / args.context / f"baseline_llm_{timestamp}"
    result_dir.mkdir(parents=True, exist_ok=True)

    (result_dir / "prompt.txt").write_text(user_text)
    config = {
        "context": args.context,
        "approach": "baseline_llm",
        "log_file": str(log_path),
        "log_token_budget": args.log_token_budget,
        "prompt": user_text,
        "model": args.model,
    }
    (result_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    print(f"Result dir: {result_dir}")
    print(f"Logs: {log_path} (truncated to ~{args.log_token_budget} tokens)")
    if args.dry_run:
        print("--dry-run set; skipping the model call.")
        return 0

    raw, usage = call_anthropic(client, args.model, user_text)
    (result_dir / "raw_response.txt").write_text(raw)
    (result_dir / "usage.json").write_text(json.dumps(usage, indent=2) + "\n")

    csv_text, py_text = extract_blocks(raw)
    if csv_text is None:
        print("WARN: no ```csv block found in response", file=sys.stderr)
    else:
        (result_dir / "indicators.csv").write_text(csv_text)
        print(f"Wrote {result_dir / 'indicators.csv'}")
    if py_text is None:
        print("WARN: no ```python block found in response", file=sys.stderr)
    else:
        (result_dir / "implementation.py").write_text(py_text)
        print(f"Wrote {result_dir / 'implementation.py'}")

    print(f"Usage: {usage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
