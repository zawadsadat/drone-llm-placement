"""OracleSkipController: a tighter upper bound than OracleController (oracle_visit).

It knows the true label of every cell (ground-truth accessor) and visits only defect cells:
the candidate set is the nearest ``n_candidates`` uncaptured *defect* cells and it never
captures at a clean cell, so it pays nothing for clean cells. Handling uses the true label
as p. Operator messages are applied through their structured effect when they arrive, so it
also skips cells a message excludes. The return rule is unchanged; if no defect cell is reachable within the return
constraint it returns to base."""

from __future__ import annotations

from typing import Any

from controllers.receding_horizon_rules import RecedingHorizonRulesController
from sim.env import Observation
from sim.resources import manhattan


class OracleSkipController(RecedingHorizonRulesController):
    def __init__(self, seed: int, config: dict[str, Any], env: Any = None, **kw: Any) -> None:
        if env is None:
            raise ValueError("OracleSkipController needs the environment to read ground truth")
        gt = env.ground_truth()
        self.defect_map = gt["defect_map"]
        self.base_priority = env._base_priority.copy()        # true region priority of every cell
        super().__init__(seed, config, env, **kw)

    def reset(self) -> None:
        super().reset()
        # Clean cells are treated as already handled: the base loop never captures at a cell
        # in `captured`, and candidates() only offers defect cells.
        n = self.n
        self.captured = {(r, c) for r in range(n) for c in range(n) if not self.defect_map[r, c]}

    def p_cell(self, cell: tuple[int, int]) -> float:
        return float(self.defect_map[cell])

    def p_current(self, obs: Observation) -> float:
        return float(self.defect_map[obs.position])

    def cell_weight(self, obs: Observation, cell: tuple[int, int]) -> float:
        return float(self.base_priority[cell]) * float(self.scale[cell])

    def candidates(self, pos: tuple[int, int], obs: Observation | None = None) -> list[tuple[int, int]]:
        free = [(r, c) for r in range(self.n) for c in range(self.n)
                if self.defect_map[r, c] and (r, c) not in self.captured]
        free.sort(key=lambda c: (manhattan(pos, c), c))
        return free[: self.n_cand]
