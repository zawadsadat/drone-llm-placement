"""RecedingHorizonRulesController: the Planner with operator messages.

Identical to RecedingHorizonController, except that when an operator message arrives in the
Observation it applies a structured effect (priority-weight changes) for it:
  - the priority of the image in hand and the look-ahead weight of every uncaptured cell
    are multiplied by the combined factor s(c) for that cell;
  - cells with s(c) = 0 are never flown to or captured;
  - cells with s(c) > 1 are protected by a battery reserve: the planner keeps sweeping as
    usual, but before each move it checks that, after that move, the battery would still
    cover a tour of all remaining boosted cells and the flight home. When it would not,
    it goes to the nearest boosted cell instead. Boosted cells are therefore captured in
    preference to ordinary ones when the battery cannot cover both, without early detours;
  - cells an effect marks ``urgent`` (planner.urgent_dispatch) are flown to next, as soon
    as the message is delivered, if the return rule allows it;
  - once an urgent cell is captured its image is delivered by the fastest feasible route that
    passes the return rule: transmitted here at the best-recall level that arrives within the
    deadline; otherwise stored, flown to the nearest cell whose link prior allows an in-deadline
    upload, and transmitted there.
With no message it behaves exactly like RecedingHorizonController."""

from __future__ import annotations

from typing import Any

import numpy as np

from controllers.receding_horizon import RecedingHorizonController
from sim.env import Observation
from dataclasses import replace as _replace

from sim.resources import Action, DroneState, manhattan
from sim.rules import scale_map, urgent_cells


class RecedingHorizonRulesController(RecedingHorizonController):
    def __init__(self, seed: int, config: dict[str, Any], env: Any = None, **kw: Any) -> None:
        pl = config.get("planner", {})
        self.urgent_dispatch = str(pl.get("urgent_dispatch", False)).lower() in ("1", "true", "yes")
        super().__init__(seed, config, env, **kw)

    def reset(self) -> None:
        super().reset()
        self._n_rules = 0
        self.effects: list[dict[str, Any]] = []               # one structured effect per delivered rule
        self.urgent: set[tuple[int, int]] = set()
        self.urgent_all: set[tuple[int, int]] = set()         # every cell an urgent rule has named
        self._urgent_plan: tuple[str | None, str, tuple[int, int] | None] | None = None   # (level, mode, target)
        self.delivery_target: tuple[int, int] | None = None   # where a stored urgent image is to be uploaded
        self.scale = np.ones((self.n, self.n), dtype=float)
        self.skipped: set[tuple[int, int]] = set()

    def translate(self, rule: dict[str, Any], obs: Observation) -> dict[str, Any]:
        """Structured effect to apply for a newly delivered message. Here: the effect shipped with
        it. Subclasses derive it from a reading of the text instead."""
        return rule["effect"]

    def region_weights(self, obs: Observation) -> dict[str, float]:
        """Current priority weight of each region: base priority x the region-level factors
        of the rules applied so far."""
        w = {r: float(v) for r, v in obs.region_priorities.items()}
        for e in self.effects:
            for r, f in (e.get("region_scale") or {}).items():
                if r in w:
                    w[r] *= float(f)
        return w

    def _sync_rules(self, obs: Observation) -> None:
        super()._sync(obs)
        if len(obs.active_rules) != self._n_rules:            # a rule just arrived: re-derive weights
            for rule in obs.active_rules[self._n_rules:]:
                self.effects.append(self.translate(rule, obs))
            self._n_rules = len(obs.active_rules)
            self.scale = scale_map(self.effects, obs.region_map)
            if self.urgent_dispatch:
                self.urgent_all = urgent_cells(self.effects)
                self.urgent = self.urgent_all - self.captured
            zero = {(r, c) for r in range(self.n) for c in range(self.n) if self.scale[r, c] <= 0}
            self.skipped = zero - self.captured
            self.captured |= zero                              # never fly to or capture excluded cells
            self.plan, self.path = [], []                      # force a replan with these weights

    def priority(self, obs: Observation) -> float:
        return super().priority(obs) * float(self.scale[obs.position])

    # -- fastest delivery of an urgent image ---------------------------------------------------
    def _sync(self, obs: Observation) -> None:        # noqa: F811 - extends the rule bookkeeping above
        self._sync_rules(obs)
        if not obs.has_current_image:
            self._urgent_plan = None
        if not any(m.get("urgent") for m in self.stored_meta):
            self.delivery_target = None

    def _levels_by_recall(self, cur: str | None) -> list[str | None]:
        if cur is not None:
            return [cur]
        return sorted(self.policy.level_names, key=lambda L: (-self.tables.recall(L, self.current_bin), self.tables.size_ratio(L)))

    def _plan_urgent(self, state: DroneState, obs: Observation) -> tuple[str | None, str, tuple[int, int] | None] | None:
        age, cur = self.image_age(), state.current_image.level
        limit = self.tl.deadline_s * (1.0 - self.tl.slack_frac)
        # (a) transmit here at the best-recall level that arrives within the deadline
        for L in self._levels_by_recall(cur):
            st, dt_c = state, 0.0
            if L != cur:
                ok, st = self.fm.step(st, Action.COMPRESS, k=L)
                if not ok:
                    continue
                dt_c = self.policy.compress_s
            if st.bandwidth_mbps <= 0:
                break
            if age + dt_c + self.fm.transmit_time_s(st.current_image.size_mb, st.bandwidth_mbps) > self.tl.deadline_s:
                continue
            ok, st2 = self.fm.step(st, Action.TRANSMIT)
            if ok and self.fm.return_ok(st2):
                return L, "transmit", None
        # (b) store it and carry it to the nearest cell whose link prior allows that
        cells = sorted(((r, c) for r in range(self.n) for c in range(self.n)
                        if (r, c) != state.position and self.prior_bw(obs, (r, c)) > 0),
                       key=lambda c: (manhattan(state.position, c), c))
        for cell in cells:
            d, bw = manhattan(state.position, cell), self.prior_bw(obs, cell)
            if age + d * self.move_s > limit:
                break                                             # farther cells are later still
            for L in self._levels_by_recall(cur):
                st, dt_c = state, 0.0
                if L != cur:
                    ok, st = self.fm.step(st, Action.COMPRESS, k=L)
                    if not ok:
                        continue
                    dt_c = self.policy.compress_s
                size = st.current_image.size_mb
                if age + dt_c + d * self.move_s + self.fm.transmit_time_s(size, bw) > limit:
                    continue
                ok, st = self.fm.step(st, Action.STORE)
                ok2, st = self.fm.step(st, Action.MOVE, to=cell) if ok else (False, st)
                if not (ok and ok2):
                    continue
                st = _replace(st, bandwidth_mbps=bw)
                ok3, st = self.fm.step(st, Action.TRANSMIT, stored_index=len(st.stored_images) - 1)
                if ok3 and self.fm.return_ok(st):
                    return L, "store", cell
        return None

    def handle(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]]:
        urgent_here = (self.urgent_dispatch and self.tl.fresh_matters and obs.position in self.urgent_all)
        if urgent_here:
            self.current_urgent = True
        if not urgent_here or obs.onboard_score is None:
            return super().handle(obs, state)
        self.current_p = self.p_current(obs)
        self.current_bin = self.tables.score_bin(self.tables.p_defect(obs.onboard_score))
        if self._urgent_plan is None:
            self._urgent_plan = self._plan_urgent(state, obs)
        plan = self._urgent_plan
        if plan is None:
            return super().handle(obs, state)                    # no in-deadline route: usual objective
        level, mode, target = plan
        if level != state.current_image.level:
            if state.current_image.level is None:
                return Action.COMPRESS, {"k": level}
            return super().handle(obs, state)
        if mode == "transmit":
            ok, st = self.fm.step(state, Action.TRANSMIT)
            if ok and self.fm.return_ok(st):
                return Action.TRANSMIT, {}
            return super().handle(obs, state)
        ok, st = self.fm.step(state, Action.STORE)
        if ok and self.fm.return_ok(st):
            self.delivery_target = target
            return Action.STORE, {}
        return super().handle(obs, state)

    def pre_capture(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]] | None:
        """Upload a stored urgent image as soon as it can still arrive within its deadline."""
        if not (self.tl.fresh_matters and state.bandwidth_mbps > 0):
            return None
        for i, meta in enumerate(self.stored_meta):
            if not meta.get("urgent") or i >= len(state.stored_images):
                continue
            img = state.stored_images[i]
            age = max(0.0, self.now - meta["capture_t"])
            if age + self.fm.transmit_time_s(img.size_mb, state.bandwidth_mbps) > self.tl.deadline_s:
                continue
            ok, st = self.fm.step(state, Action.TRANSMIT, stored_index=i)
            if ok and self.fm.return_ok(st):
                return Action.TRANSMIT, {"stored_index": i}
        return None

    def cell_weight(self, obs: Observation, cell: tuple[int, int]) -> float:
        return self.expected_priority * float(self.scale[cell])

    # -- battery reserve for boosted cells -----------------------------------------------------
    def boosted_cells(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.n) for c in range(self.n)
                if (r, c) not in self.captured and self.scale[r, c] > 1.0]

    def per_cell_wh(self) -> float:
        """Energy to service one cell once there: capture, analysis, compression, and a
        typical transmit (knee level at 1 Mbps) as an allowance for handling."""
        knee = self.fm.full_mb * self.tables.size_ratio("knee") if "knee" in self.tables.levels else self.fm.full_mb
        return self.c_capture + self.c_infer + self.c_compress + self.fm.hover_wh(self.fm.transmit_time_s(knee, 1.0))

    def reserve_wh(self, start: tuple[int, int], cells: list[tuple[int, int]]) -> float:
        """Battery needed from `start` to visit every cell in `cells` (nearest-neighbour
        tour), service each, fly home and keep the margin."""
        cur, moves, left = start, 0, list(cells)
        while left:
            nxt = min(left, key=lambda c: (manhattan(cur, c), c))
            moves += manhattan(cur, nxt)
            cur = nxt
            left.remove(nxt)
        return moves * self.fm.move_wh + len(cells) * self.per_cell_wh() + self.fm.return_cost_wh(cur) + self.fm.margin_wh

    def next_cell(self, obs: Observation, state) -> tuple[int, int] | None:
        if self.delivery_target is not None:                  # carrying an urgent image to coverage
            target = self.delivery_target
            if target == state.position:
                self.delivery_target = None                   # arrived; the upload hook has had its chance
            else:
                ok, after = self.fm.step(state, Action.MOVE, to=target)
                if ok and self.fm.return_ok(after):
                    self.plan, self.path = [], []
                    return target
                self.delivery_target = None
        self.urgent -= self.captured
        if self.urgent:                                       # urgent cells first, if we can still get home
            target = min(self.urgent, key=lambda c: (manhattan(state.position, c), c))
            ok, after = self.fm.step(state, Action.MOVE, to=target)
            ok2, after2 = self.fm.step(after, Action.CAPTURE) if ok else (False, after)
            if ok and ok2 and self.fm.return_ok(after2):
                self.plan, self.path = [], []
                return target
        normal = super().next_cell(obs, state)
        boosted = self.boosted_cells()
        if not boosted:
            return normal
        nearest = min(boosted, key=lambda c: (manhattan(state.position, c), c))
        if normal is None or normal in boosted:
            return normal if normal is not None else nearest
        after = state.battery_wh - manhattan(state.position, normal) * self.fm.move_wh - self.per_cell_wh()
        if after < self.reserve_wh(normal, boosted):
            self.plan, self.path = [], []                    # the reserve binds: serve boosted cells now
            return nearest
        return normal
