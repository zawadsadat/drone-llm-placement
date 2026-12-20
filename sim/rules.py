"""Operator messages as structured effects.

A rule is ``{text, t_arrive, effect}``. ``text`` is what the operator writes; ``effect`` is the
same instruction as priority-weight changes, which is what a planner applies. ``t_arrive`` is a
fraction of the expected flight time; the environment puts the rule into the Observation at the
decision point at which it is delivered.

Effect keys (any combination; all are multiplicative factors on a cell's priority):
  region_scale: {<zone>: 3.0, <zone>: 0.0}                   every cell of a zone
  cell_scale:   {cell: [r, c], factor: 5.0, urgent: true}     one cell; ``urgent`` asks the planner
                to go there next instead of deferring it
  cells_scale:  [{cell: [r, c], factor: 5.0, urgent: true}, ...]   several cells
Grid convention: row 0 is the south edge (the base is at the south-west corner), so "north"
means high row indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Rule:
    text: str
    t_arrive: float
    effect: dict[str, Any]
    meta: dict[str, Any] | None = None       # bookkeeping of the environment (never shown to controllers)

    def as_obs(self) -> dict[str, Any]:
        return {"text": self.text, "t_arrive": self.t_arrive, "effect": self.effect}


def scale_at(effect: dict[str, Any], cell: tuple[int, int], region: str) -> float:
    """Multiplicative priority factor this effect applies to one cell."""
    f = 1.0
    rs = effect.get("region_scale") or {}
    if region in rs:
        f *= float(rs[region])
    c = effect.get("cell_scale")
    if c and tuple(int(x) for x in c["cell"]) == tuple(cell):
        f *= float(c["factor"])
    for c in effect.get("cells_scale") or []:
        if tuple(int(x) for x in c["cell"]) == tuple(cell):
            f *= float(c["factor"])
    return f


def scale_map(effects: list[dict[str, Any]], region_map) -> np.ndarray:
    """N x N matrix of combined multipliers for a list of effects."""
    n = len(region_map)
    out = np.ones((n, n), dtype=float)
    for r in range(n):
        for c in range(n):
            for e in effects:
                out[r, c] *= scale_at(e, (r, c), str(region_map[r][c]))
    return out


def urgent_cells(effects: list[dict[str, Any]]) -> set[tuple[int, int]]:
    """Cells any effect marks as urgent."""
    out: set[tuple[int, int]] = set()
    for e in effects:
        c = e.get("cell_scale")
        if c and c.get("urgent"):
            out.add(tuple(int(x) for x in c["cell"]))
        for c in e.get("cells_scale") or []:
            if c.get("urgent"):
                out.add(tuple(int(x) for x in c["cell"]))
    return out
