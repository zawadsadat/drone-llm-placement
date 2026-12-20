"""MessageController: the Planner with an operator message whose effect comes from a reading plan.

Routing and image handling are the planner's in every system; only the effect applied for the message differs.
The plan of one flight is made before the flight (scripts/messages_flights.plan_for):

  initial     the reading applied when the message is delivered (a list of effects, controllers.message_reading)
  charge_s    seconds a model on the drone takes to read it: charged at (llm.power_w + hover power), clock advances
  final       a second reading that replaces the first when it arrives (a ground model's answer, or the operator's
              answer to a request for confirmation), or None
  legs        how the final reading travels: a list of [kind, wait_s] with kind "link" (2 KB over the link at the
              measured rate, sent at the first decision point with a rate above zero) or "local" (at once),
              each followed by a wait (model latency or the operator's reply delay)
"""

from __future__ import annotations

from typing import Any

from controllers.message_reading import effect_of
from controllers.receding_horizon_rules import RecedingHorizonRulesController
from sim.messages import TEXT_MBIT
from sim.rules import scale_map, urgent_cells


class MessageController(RecedingHorizonRulesController):
    def __init__(self, seed: int, config: dict[str, Any], env: Any = None, plan: dict[str, Any] | None = None, **kw: Any) -> None:
        if plan is None:
            raise ValueError("MessageController needs a reading plan")
        self.reading_plan = plan
        l = config.get("llm") or {}
        self._llm_w = float(l.get("power_w", 15.0)) + float(config["energy"]["hover_power_w"])
        self._compute_s = 0.0
        super().__init__(seed, config, env, **kw)

    def reset(self) -> None:
        super().reset()
        self._resolution: dict[str, Any] | None = None
        self.resolution_log: dict[str, Any] = {}

    def translate(self, rule: dict[str, Any], obs) -> dict[str, Any]:
        p = self.reading_plan
        if p.get("charge_s"):
            self._compute_s += float(p["charge_s"])
        self.resolution_log = {"read_at_s": float(obs.time_s), "read_at_step": int(obs.step), "initial": list(p["initial"]), "final": p.get("final"),
                               "charged_s": float(p.get("charge_s") or 0.0), "legs": [], "applied_final_at_s": None}
        if p.get("legs"):
            self._resolution = {"leg": 0, "ready": float(obs.time_s), "index": len(self.effects), "done": False}
        return effect_of(p["initial"])

    def _sync_rules(self, obs) -> None:
        super()._sync_rules(obs)
        st = self._resolution
        if st is None or st["done"]:
            return
        legs = self.reading_plan["legs"]
        t, bw = float(obs.time_s), float(obs.bandwidth_mbps)
        while st["leg"] < len(legs):
            kind, after = legs[st["leg"]]
            if t + 1e-9 < st["ready"] or (kind == "link" and bw <= 0):
                return
            tr = TEXT_MBIT / bw if kind == "link" else 0.0
            self.resolution_log["legs"].append({"kind": kind, "sent_at_s": t, "transfer_s": tr, "then_wait_s": float(after)})
            st["ready"] = t + tr + float(after)
            st["leg"] += 1
        if t + 1e-9 >= st["ready"]:
            self._replace(st["index"], self.reading_plan["final"], obs)
            self.resolution_log["applied_final_at_s"] = t
            st["done"] = True

    def _replace(self, i: int, reading: list[str], obs) -> None:
        """Put the final reading in place of the initial one and re-derive the weights."""
        self.effects[i] = effect_of(reading)
        self.captured -= self.skipped                                   # cells excluded only by the initial reading
        self.scale = scale_map(self.effects, obs.region_map)
        if self.urgent_dispatch:
            self.urgent_all = urgent_cells(self.effects)
            self.urgent = self.urgent_all - self.captured
        zero = {(r, c) for r in range(self.n) for c in range(self.n) if self.scale[r, c] <= 0}
        self.skipped = zero - self.captured
        self.captured |= zero
        self.plan, self.path = [], []

    def pop_compute(self) -> tuple[float, float] | None:
        if self._compute_s <= 0:
            return None
        s, self._compute_s = self._compute_s, 0.0
        return s, self._llm_w
