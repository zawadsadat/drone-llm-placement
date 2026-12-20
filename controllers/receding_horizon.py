"""RecedingHorizonController (the Planner): replans the next K cell visits over the nearest
uncaptured cells using the shared tables and the resource model as a forward model; handles each
image with the same objective as Greedy; returns on the battery/step rule.

When freshness or loss risk matters (controllers.common.Timeliness), the value of storing an
image uses the delivery time predicted from the plan (the first cell on the planned path whose
link prior lets it upload before its deadline, else landing), and a stored image is uploaded in
flight when that is worth more than waiting."""

from __future__ import annotations

from itertools import permutations
from typing import Any

from controllers.common import SweepController, expected_priority
from sim.env import Observation
from sim.resources import Action, DroneState, manhattan


class RecedingHorizonController(SweepController):
    analyze = True
    MACRO_STEPS = 5

    def __init__(self, seed: int, config: dict[str, Any], env: Any = None, **kw: Any) -> None:
        pl = config.get("planner", {})
        self.K = int(pl.get("horizon_cells", 3))
        self.n_cand = int(pl.get("n_candidates", 4))
        self.bw_frac = float(pl.get("bandwidth_replan_frac", 0.5))
        self.storage_frac = float(pl.get("storage_replan_frac", 0.9))
        self.tie = float(pl.get("move_tie_break", 1e-4))
        ecfg = config.get("env", {})
        self.prior = float(pl.get("prior_defect") or ecfg.get("defect_rate", 0.15))
        self.expected_priority = float(pl.get("expected_priority") or expected_priority(config))
        self.storage_capacity = float(config["storage"]["capacity_mb"])
        super().__init__(seed, config, env, **kw)
        self.c_capture = float(config["energy"]["capture_wh"])
        self.c_infer = float(config["energy"]["inference_wh"]) + self.fm.hover_wh(float(config["time"]["inference_s"]))
        self.c_compress = float(config["energy"]["compress_wh"])

    inference_s = 0.0          # set per instance below; class default keeps subclasses safe

    def reset(self) -> None:
        self.inference_s = float(self.cfg["time"]["inference_s"])
        super().reset()
        self.plan: list[tuple[int, int]] = []
        self.path: list[tuple[int, int]] = []        # last full planned sequence (for flushing)
        self.planned_bw: float | None = None
        self._outlook_cache: tuple[int, list[tuple[int, int]]] | None = None

    # -- information available for a cell ---------------------------------------------------
    def p_cell(self, cell: tuple[int, int]) -> float:
        """P(defect) of an uncaptured cell: the prior (no observation of it yet)."""
        return self.prior

    def p_current(self, obs: Observation) -> float:
        return self.tables.p_defect(obs.onboard_score) if obs.onboard_score is not None else self.prior

    def cell_weight(self, obs: Observation, cell: tuple[int, int]) -> float:
        """Priority weight the look-ahead assigns to an uncaptured cell (expected priority)."""
        return self.expected_priority

    # -- handling ---------------------------------------------------------------------------
    def handle(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]]:
        return self.handle_with_policy(obs, state, self.p_current(obs))

    # -- predicted delivery of a stored image ------------------------------------------------
    def lookahead_path(self, obs: Observation, state: DroneState) -> list[tuple[int, int]]:
        """The cells the planner expects to visit next from here (recomputed once per step)."""
        if self._outlook_cache is None or self._outlook_cache[0] != obs.step:
            self._outlook_cache = (obs.step, self.replan(obs, state))
        return self._outlook_cache[1]

    def predicted_upload(self, obs: Observation, state: DroneState, path: list[tuple[int, int]],
                         size_mb: float, age_s: float) -> tuple[float, float] | None:
        """(seconds from now until the upload completes, transmit seconds) at the first cell on
        `path` whose link prior lets an image of `size_mb` arrive before its deadline."""
        t, pos = 0.0, state.position
        for cell in path:
            t += manhattan(pos, cell) * self.move_s + self.cell_overhead_s
            pos = cell
            bw = self.prior_bw(obs, cell)
            if bw > 0:
                t_tx = self.fm.transmit_time_s(size_mb, bw)
                if age_s + t + t_tx <= self.tl.deadline_s:
                    return t + t_tx, t_tx
        return None

    def store_outlook(self, obs: Observation, state: DroneState) -> Any:
        if not self.tl.active:
            return None
        path = self.lookahead_path(obs, state)
        t_land = self.time_to_landing(state)

        def factor(level: str | None, size_mb: float, age_s: float) -> float:
            up = self.predicted_upload(obs, state, path, size_mb, age_s)
            if up is not None:
                return self.tl.survival(up[0])                    # arrives fresh: f = 1
            return self.tl.f(age_s + t_land) * self.tl.survival(t_land)
        return factor

    def flush_timely(self, obs: Observation, state: DroneState, nearly_full: bool) -> tuple[Action, dict[str, Any]] | None:
        """Upload a stored image now when that is worth more than waiting.

        value_now  = worth * f(age + t_tx_now) - c_t * t_tx_now
        value_wait = worth * S(dt) - c_t * t_tx_later        if a later cell on the path gets it there in time
                   = worth * f(age + t_land) * S(t_land) - c_s * size      otherwise (delivered at landing)
        """
        path = self.lookahead_path(obs, state)
        t_land = self.time_to_landing(state)
        order = sorted(range(len(state.stored_images)), key=lambda i: -self.stored_meta[i]["worth"])
        for i in order:
            img, meta = state.stored_images[i], self.stored_meta[i]
            c_store, c_tx = self.policy.costs(img.size_mb, state.bandwidth_mbps)
            if c_tx is None:
                continue
            age = max(0.0, self.now - meta["capture_t"])
            t_tx = self.fm.transmit_time_s(img.size_mb, state.bandwidth_mbps)
            value_now = meta["worth"] * self.tl.f(age + t_tx) - c_tx
            up = self.predicted_upload(obs, state, path, img.size_mb, age)
            if up is not None:
                value_wait = meta["worth"] * self.tl.survival(up[0]) - self.policy.c_tx_now() * up[1]
            else:
                value_wait = meta["worth"] * self.tl.f(age + t_land) * self.tl.survival(t_land) - c_store
            if not (value_now > value_wait or nearly_full):
                continue
            ok, st = self.fm.step(state, Action.TRANSMIT, stored_index=i)
            if ok and self.fm.return_ok(st) and self.fm.steps_left(obs) >= 2:
                return Action.TRANSMIT, {"stored_index": i}
        return None

    # -- stored-image flushing --------------------------------------------------------------
    def prior_bw(self, obs: Observation, cell: tuple[int, int]) -> float:
        return float(obs.bandwidth_prior_map[cell[0]][cell[1]])

    def before_move(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]] | None:
        if not state.stored_images or state.bandwidth_mbps <= 0:
            return None
        used = 1.0 - state.storage_free_mb / self.storage_capacity
        nearly_full = used >= self.storage_frac
        if self.tl.active:
            return self.flush_timely(obs, state, nearly_full)
        if not self.path:
            self.path = self.replan(obs, state)
        # prefer flushing at the best-coverage cell on the planned path: wait if a better
        # cell is coming up (unless storage is nearly full)
        best_ahead = max((self.prior_bw(obs, c) for c in self.path), default=0.0)
        here = self.prior_bw(obs, obs.position)
        if here < best_ahead and not nearly_full:
            return None
        order = sorted(range(len(state.stored_images)), key=lambda i: -self.stored_values[i])
        for i in order:
            img = state.stored_images[i]
            c_store, c_tx = self.policy.costs(img.size_mb, state.bandwidth_mbps)
            if c_tx is None or (c_tx >= c_store and not nearly_full):
                continue
            ok, st = self.fm.step(state, Action.TRANSMIT, stored_index=i)
            if ok and self.fm.return_ok(st) and self.fm.steps_left(obs) >= 2:
                return Action.TRANSMIT, {"stored_index": i}
        return None

    # -- receding-horizon cell choice -------------------------------------------------------
    def next_cell(self, obs: Observation, state: DroneState) -> tuple[int, int] | None:
        used = 1.0 - state.storage_free_mb / self.storage_capacity
        bw_changed = (self.planned_bw is not None and
                      abs(state.bandwidth_mbps - self.planned_bw) > self.bw_frac * max(self.planned_bw, 1e-9))
        if not self.plan or bw_changed or used > self.storage_frac:
            self.plan = self.replan(obs, state)
            self.planned_bw = state.bandwidth_mbps
        if not self.plan:
            return None
        self.path = list(self.plan)
        nxt = self.plan.pop(0)
        self.plan = []                       # execute one macro-action, then replan
        return nxt

    def candidates(self, pos: tuple[int, int], obs: Observation | None = None) -> list[tuple[int, int]]:
        free = [(r, c) for r in range(self.n) for c in range(self.n) if (r, c) not in self.captured]
        free.sort(key=lambda c: (manhattan(pos, c), c))
        return free[: self.n_cand]

    def replan(self, obs: Observation, state: DroneState) -> list[tuple[int, int]]:
        cands = self.candidates(state.position, obs)
        best_val, best_seq = None, []
        for k in range(1, min(self.K, len(cands)) + 1):
            for seq in permutations(cands, k):
                val = self.simulate(list(seq), state, obs)
                if val is not None and (best_val is None or val > best_val):
                    best_val, best_seq = val, list(seq)
        return best_seq

    def simulate(self, seq: list[tuple[int, int]], state: DroneState, obs: Observation) -> float | None:
        """Expected objective of visiting `seq` under the forward model; None if infeasible.
        The rate at each future cell is the cell's mean rate (the link prior)."""
        battery, storage, pos = state.battery_wh, state.storage_free_mb, state.position
        total, moved = 0.0, 0
        for i, cell in enumerate(seq):
            d = manhattan(pos, cell)
            moved += d
            battery -= d * self.fm.move_wh + self.c_capture + self.c_infer
            pos = cell
            bw = self.prior_bw(obs, cell)
            v, level, mode, size = self.policy.best_expected(self.cell_weight(obs, cell), self.p_cell(cell), bw, storage,
                                                             age_s=self.inference_s, store_factor=1.0)
            if mode != "discard" and level is not None:
                battery -= self.c_compress
            if mode == "transmit":
                battery -= self.fm.hover_wh(self.fm.transmit_time_s(size, bw))
            elif mode == "store":
                storage -= size
            if battery < 0 or storage < 0:
                return None
            total += v
        if battery - self.fm.return_cost_wh(pos) < self.fm.margin_wh:
            return None
        return total - self.tie * moved
