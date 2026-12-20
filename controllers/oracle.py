"""OracleController ("oracle_visit"): RecedingHorizon with P(defect) replaced by the true
label. It still flies to and captures at the cells its planner picks (clean ones included)
before discarding them. Only the oracle controllers may call the environment's
ground-truth accessor; they are upper bounds, not deployable policies. See
controllers/oracle_skip.py for the tighter bound that skips clean cells."""

from __future__ import annotations

from typing import Any

from controllers.receding_horizon import RecedingHorizonController
from sim.env import Observation


class OracleController(RecedingHorizonController):
    def __init__(self, seed: int, config: dict[str, Any], env: Any = None, **kw: Any) -> None:
        if env is None:
            raise ValueError("OracleController needs the environment to read ground truth")
        self.defect_map = env.ground_truth()["defect_map"]
        super().__init__(seed, config, env, **kw)

    def p_cell(self, cell: tuple[int, int]) -> float:
        return float(self.defect_map[cell])

    def p_current(self, obs: Observation) -> float:
        return float(self.defect_map[obs.position])
