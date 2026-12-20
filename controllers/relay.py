"""RelayController: boustrophedon sweep; capture, compress to near_lossless, transmit if
there is bandwidth else store; no onboard analysis; return to base on the battery rule."""

from __future__ import annotations

from typing import Any

from controllers.common import SweepController, boustrophedon
from sim.env import Observation
from sim.resources import Action, DroneState


class RelayController(SweepController):
    analyze = False
    MACRO_STEPS = 4           # move + capture + compress + handle
    LEVEL = "near_lossless"

    def reset(self) -> None:
        super().reset()
        self.order = boustrophedon(self.n, self.fm.base)

    def handle(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]]:
        if state.current_image.level is None:
            ok, st = self.fm.step(state, Action.COMPRESS, k=self.LEVEL)
            if ok and self.fm.return_ok(st):
                return Action.COMPRESS, {"k": self.LEVEL}
            return Action.DISCARD, {}
        if state.bandwidth_mbps > 0:
            ok, st = self.fm.step(state, Action.TRANSMIT)
            if ok and self.fm.return_ok(st):
                return Action.TRANSMIT, {}
        ok, st = self.fm.step(state, Action.STORE)
        if ok and self.fm.return_ok(st):
            return Action.STORE, {}
        return Action.DISCARD, {}

    def next_cell(self, obs: Observation, state: DroneState) -> tuple[int, int] | None:
        for cell in self.order:
            if cell not in self.captured:
                return cell
        return None
