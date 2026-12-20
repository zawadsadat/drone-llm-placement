"""GreedyController: same sweep as Relay; after CAPTURE runs ANALYZE_ONBOARD, maps the score
to P(defect) with the calibration fitted on validation, and picks (level, transmit|store|discard)
by priority x p x recall(level) - storage/transmit costs."""

from __future__ import annotations

from typing import Any

from controllers.common import SweepController, boustrophedon
from sim.env import Observation
from sim.resources import Action, DroneState


class GreedyController(SweepController):
    analyze = True
    MACRO_STEPS = 5

    def reset(self) -> None:
        super().reset()
        self.order = boustrophedon(self.n, self.fm.base)

    def handle(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]]:
        p = self.tables.p_defect(obs.onboard_score) if obs.onboard_score is not None else 0.0
        return self.handle_with_policy(obs, state, p)

    def next_cell(self, obs: Observation, state: DroneState) -> tuple[int, int] | None:
        for cell in self.order:
            if cell not in self.captured:
                return cell
        return None
