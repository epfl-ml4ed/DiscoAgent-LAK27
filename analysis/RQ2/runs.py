"""Load runs.json: which result directory and rating file belong to which
context and approach. Shared by the RQ2 aggregation and plotting scripts.

Relative paths in runs.json are resolved against the repository root.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = Path(__file__).resolve().parent / "runs.json"

APPROACHES = ("discoagent", "baseline_llm", "baseline_automl", "baseline_expert")

DISPLAY_NAMES = {
    "GlacierJournalism": "Glacier\nJournalism\nProject",
    "SpectrophotometryLab": "Spectrophotometry\nLab",
    "LinearAlgebra": "Linear Algebra\nCourse",
    "PharmaSim": "PharmaSim",
    "Pensee": "Pensée",
    "IntroCodingLab": "Intro to\nCoding Lab",
}


def display_name(context: str, one_line: bool = True) -> str:
    name = DISPLAY_NAMES.get(context, context)
    return name.replace("\n", " ") if one_line else name


def resolve(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_runs(path: Path = DEFAULT_RUNS) -> dict[str, dict]:
    """Return {context: config} from runs.json, dropping keys starting with '_'."""
    data = json.loads(Path(path).read_text())
    return {k: v for k, v in data["contexts"].items() if not k.startswith("_")}


def contexts_in_split(runs: dict[str, dict], split: str | None) -> list[str]:
    return [c for c, cfg in runs.items() if split is None or cfg.get("split") == split]
