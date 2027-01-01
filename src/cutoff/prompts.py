"""Render a prompt: one of the two registered briefs, its scenario, and an evidence file.

The 16 evidence files and 7 brief variants (the grid, and one for each share) make 112 distinct
prompts. Both models and both replicates read the same bytes.
"""

from __future__ import annotations

from . import paths
from .jump import CELLS

ARMS = ("grid", "alone")
EVIDENCE_OPEN = "=== Evidence file begins ==="
EVIDENCE_CLOSE = "=== Evidence file ends ==="
PLACEHOLDERS = ("<<KEY>>", "<<SHARE>>", "<<WINNER>>", "<<EVIDENCE>>")


def cell_key(cell: float) -> str:
    return f"dem_{cell:.1f}"


def winner(cell: float) -> str:
    if cell == 50.0:
        raise ValueError("no cell sits at the threshold")
    return "Hinojosa" if cell > 50.0 else "Abbott"


def brief(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(arm)
    return (paths.BRIEFS / f"{arm}.md").read_text()


def render(arm: str, cell: float | None, evidence: str) -> str:
    text = brief(arm)
    if arm == "grid":
        if cell is not None:
            raise ValueError("the grid takes no cell")
    else:
        if cell not in CELLS:
            raise ValueError(f"{cell} is not a registered cell")
        text = text.replace("<<KEY>>", cell_key(cell)).replace("<<SHARE>>", f"{cell:g}")
        text = text.replace("<<WINNER>>", winner(cell))
    if any(p in text for p in PLACEHOLDERS[:3]):
        raise ValueError(f"{arm}: a scenario placeholder survived")
    if text.count("<<EVIDENCE>>") != 1:
        raise ValueError(f"{arm}: the brief must hold one evidence placeholder")
    if EVIDENCE_OPEN in evidence or EVIDENCE_CLOSE in evidence:
        raise ValueError("the evidence holds a line that marks where the evidence begins or ends")
    return text.replace("<<EVIDENCE>>", f"{EVIDENCE_OPEN}\n{evidence.rstrip()}\n{EVIDENCE_CLOSE}")


def prompt_id(file: str, arm: str, cell: float | None) -> str:
    return f"{file}__grid" if arm == "grid" else f"{file}__alone__{cell_key(cell)}"


def variants() -> list[tuple[str, float | None]]:
    """The 7 (arm, cell) variants, in registered order."""
    return [("grid", None)] + [("alone", c) for c in CELLS]
