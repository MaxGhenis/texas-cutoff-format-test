"""The registered design: which contexts run, on which models, and how precise the answer should be.

A context is one prompt sent once to one model. Each of the 16 evidence files goes to four models twice
in each arm: 2 grid contexts, each answering all six shares, and 2 alone contexts for each share. That
makes 14 contexts a file and model, 224 a model and 896 in all.

The first batch holds every context of one file, drawn by the seed: 14 a model. It shows what an answer
costs and whether answers parse before a model's other 210 go out. Its answers count like any others.
"""

from __future__ import annotations

import math

import numpy as np

from . import sources
from .jump import CELLS, WEIGHTS
from .prompts import cell_key, prompt_id, variants

SEED = 20270101
REPLICATES = 2
MAX_FAILED = 3  # a context stops after this many failed answers
# The research runs' two models, and each one's successor on 2027-01-01, at the API efforts closest to what the
# research runs used: Claude Code's default for Opus 5.5 is `medium`, and Codex's "ultra", which adds sub-agents,
# has no counterpart in the API, whose highest level is `max`. `family` matches the evidence files' labels.
# Prices are dollars per million tokens through the batch APIs, half the standard price, read on 2027-01-01:
# https://platform.claude.com/docs/en/about-claude/pricing and https://developers.openai.com/api/docs/pricing
# OpenAI caches prompts unasked: tokens read from a cache cost `cached`, and tokens written to one `written`. We
# ask Anthropic for no caching.
SOL = {"input": 1.0, "cached": 0.05, "written": 1.25, "output": 5.0}
OPUS = {"input": 2.0, "cached": 2.0, "written": 2.0, "output": 10.0}
MODELS = {
    "opus55": {"family": "opus", "provider": "anthropic", "id": "claude-opus-5-5", "effort": "medium", **OPUS},
    "sol61": {"family": "sol", "provider": "openai", "id": "gpt-6.1-sol", "effort": "max", **SOL},
    "opus56": {"family": "opus", "provider": "anthropic", "id": "claude-opus-5-6", "effort": "medium", **OPUS},
    "sol62": {"family": "sol", "provider": "openai", "id": "gpt-6.2-sol", "effort": "max", **SOL},
}
PAIRS = {"research": ("opus55", "sol61"), "current": ("opus56", "sol62")}
MAX_OUTPUT_TOKENS = 64_000
PRIMARY = ("ercot_pause_lifted", "special_session_data_centers")
MARGIN = 5.0  # points, on each primary question
MIN_FILES = 12  # a comparison on fewer files gets no verdict but "unresolved"
N_FILES = len(sources.LABELS)
SUM_W2 = float(np.sum(WEIGHTS**2))  # a jump's variance when its six answers each have variance 1


def first_file(seed: int = SEED) -> str:
    return str(np.random.default_rng(seed).choice(list(sources.LABELS)))


def context_id(file: str, model: str, arm: str, cell: float | None, k: int) -> str:
    """Letters, digits, hyphens and underscores only: both batch APIs take it as the request's id."""
    where = "grid" if arm == "grid" else f"alone_{round(cell * 10)}"
    return f"{file}_{model}_{where}_r{k}"


def context_rows() -> list[dict]:
    first = first_file()
    rows = [
        {
            "context": context_id(f, model, arm, cell, k),
            "file": f,
            "model": model,
            "arm": arm,
            "cell": "all" if cell is None else cell_key(cell),
            "replicate": k,
            "prompt": prompt_id(f, arm, cell),
            "batch": "first" if f == first else "rest",
        }
        for f in sources.LABELS
        for model in MODELS
        for arm, cell in variants()
        for k in range(1, REPLICATES + 1)
    ]
    return sorted(rows, key=lambda r: r["batch"] != "first")


def planned_se(spread: float, between: float = 0.0) -> float:
    """The standard error of a pair's mean gap when answers vary by `spread` points within a share, a grid
    context's six answers vary independently, and the true gap varies by `between` points from file to file."""
    per_model = 2 * SUM_W2 * spread**2 / REPLICATES  # alone plus grid
    return math.sqrt((per_model / 2 + between**2) / N_FILES)  # two models
