"""Shared machinery for the classical controllers.

Controllers see only the Observation, the config constants, and the three fitted tables in
configs/tables/: onboard_calibration.yaml, compression_curve.yaml and recall_table.yaml (all
fitted on the validation split, except the per-level test curve). The resource model
(sim.resources.apply) is used as an exact forward model for feasibility checks; it never
reveals anything about the map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from controllers.base import Controller
from sim.calibration import OnboardCalibration
from sim.env import Observation
from sim.resources import Action, DroneState, Image, apply, base_position, hover_energy_wh, manhattan

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Shared tables
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LevelInfo:
    name: str | None           # None = untouched original
    long_side: int
    quality: int
    recall: float              # backend image-level recall the planner assumes at this level (recall_table.yaml)
    size_ratio: float          # mean size relative to the original (configs/default.yaml)


class SharedTables:
    def __init__(self, cfg: dict[str, Any], calibration_path: str | Path | None = None,
                 curve_path: str | Path | None = None) -> None:
        tbase = REPO_ROOT / "configs" / "tables"
        self.recall_table_path = tbase / "recall_table.yaml"
        self.calibration = OnboardCalibration.load(calibration_path or tbase / "onboard_calibration.yaml")
        with open(curve_path or tbase / "compression_curve.yaml") as f:
            curve = yaml.safe_load(f)["levels"]
        comp = cfg["compression"]
        o = comp["original"]
        self.levels: dict[str | None, LevelInfo] = {
            None: LevelInfo(None, o["long_side"], o["quality"], curve[f"L{o['long_side']}_q{o['quality']}"]["recall"], 1.0)}
        for name in comp["levels"]:
            spec = comp["specs"][name]
            key = f"L{spec['long_side']}_q{spec['quality']}"
            if key not in curve:
                raise KeyError(f"compression level {name!r} = {key} is not in compression_curve.yaml")
            self.levels[name] = LevelInfo(name, spec["long_side"], spec["quality"], curve[key]["recall"],
                                          comp["size_ratio"][name])
        # The recall the planner assumes comes from the validation positives: per level (marginal)
        # and per level given the bin of the calibrated onboard probability (conditional).
        with open(self.recall_table_path) as f:
            table = yaml.safe_load(f)
        for name in list(self.levels):
            row = table["levels"]["original" if name is None else name]
            self.levels[name] = replace(self.levels[name], recall=float(row["marginal"]))
        self.bin_edges: tuple[float, ...] = tuple(float(x) for x in table["bins"]["edges"])
        self.conditional: dict[str | None, list[float]] = {
            name: [float(x) for x in table["levels"]["original" if name is None else name]["conditional"]] for name in self.levels}
        # L* of the opportunity costs and of the scarcity factor: the smallest level whose
        # validation recall is within one positive image of the best level's (hits >= best hits - 1).
        hits = {name: int(table["levels"]["original" if name is None else name]["hits"]) for name in self.levels}
        ok = [name for name in self.levels if hits[name] >= max(hits.values()) - 1]
        self._reference: list[str | None] = [min(ok, key=lambda k: self.levels[k].size_ratio)]

    def reference_level(self) -> str | None:
        """L* of the cost formulas; None is the untouched original."""
        return self._reference[0]

    def recall(self, level: str | None, score_bin: int | None = None) -> float:
        """Backend recall the planner assumes at `level`; with a score bin, recall(level | bin).
        Without a bin (a cell not analysed yet): the marginal."""
        if score_bin is None:
            return self.levels[level].recall
        return self.conditional[level][score_bin]

    def score_bin(self, p: float | None) -> int | None:
        """Bin of a calibrated onboard probability (None for a cell not analysed yet)."""
        if p is None:
            return None
        lo, hi = self.bin_edges
        return 0 if p < lo else (1 if p <= hi else 2)

    def size_ratio(self, level: str | None) -> float:
        return self.levels[level].size_ratio

    def p_defect(self, score: float) -> float:
        return self.calibration.p_defect(score)


# ---------------------------------------------------------------------------
# Forward model built on sim.resources
# ---------------------------------------------------------------------------

class ForwardModel:
    """Rebuilds a DroneState from an Observation (plus what the controller itself did)
    and answers feasibility questions with the real resource model."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.base = base_position(cfg)
        self.initial_wh = float(cfg["battery"]["initial_wh"])
        self.full_mb = float(cfg["image"]["full_mb"])
        self.move_wh = float(cfg["energy"]["move_wh_per_cell"])
        self.max_steps = int(cfg.get("env", {}).get("max_steps", 10**9))
        pl = cfg.get("planner", {})
        self.margin_wh = float(pl.get("return_margin_frac", 0.05)) * self.initial_wh

    def state(self, obs: Observation, current_level: str | None, stored_levels: list[str | None]) -> DroneState:
        cur = Image(size_mb=obs.current_image_size_mb, level=current_level) if obs.has_current_image else None
        stored = tuple(Image(size_mb=s["size_mb"], level=lvl) for s, lvl in zip(obs.stored_image_summaries, stored_levels))
        return DroneState(position=obs.position, battery_wh=obs.battery_wh, storage_free_mb=obs.storage_free_mb,
                          bandwidth_mbps=obs.bandwidth_mbps, time_s=float(getattr(obs, "time_s", 0.0)),
                          current_image=cur, stored_images=stored)

    def step(self, state: DroneState, action: Action, **kw: Any) -> tuple[bool, DroneState]:
        new, info = apply(state, action, self.cfg, **kw)
        return bool(info["ok"]), new

    def return_ok(self, state: DroneState) -> bool:
        """Can the drone still fly to base from `state` and land with the safety margin?"""
        new, info = apply(state, Action.RETURN_TO_CHARGE, self.cfg)
        return bool(info["ok"]) and new.battery_wh >= self.margin_wh - 1e-12

    def return_cost_wh(self, pos: tuple[int, int]) -> float:
        return manhattan(pos, self.base) * self.move_wh

    def transmit_time_s(self, size_mb: float, bandwidth_mbps: float) -> float:
        return size_mb * 8.0 / bandwidth_mbps

    def hover_wh(self, seconds: float) -> float:
        return hover_energy_wh(self.cfg, seconds)

    def steps_left(self, obs: Observation) -> int:
        return self.max_steps - obs.step


def boustrophedon(n: int, start: tuple[int, int]) -> list[tuple[int, int]]:
    """Row-by-row sweep alternating direction, starting at the start cell's row."""
    r0, c0 = start
    order: list[tuple[int, int]] = []
    rows = list(range(r0, n)) + list(range(r0 - 1, -1, -1))
    left_to_right = c0 == 0 or c0 < n / 2
    for r in rows:
        cols = range(n) if left_to_right else range(n - 1, -1, -1)
        order.extend((r, c) for c in cols)
        left_to_right = not left_to_right
    return order


# ---------------------------------------------------------------------------
# Handling objective (Greedy / RecedingHorizon / Oracle)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Handling:
    value: float
    level: str | None
    mode: str                  # "transmit" | "store" | "discard"


class Timeliness:
    """Freshness and survival as the planners see them (public config, same for every controller).

    f(delay) = 1 if delay <= deadline_s else late_value        (scoring.timeliness)
    S(dt)    = exp(-hazard * dt), hazard = -ln(1 - p) / T_exp  (risk.loss_prob_per_mission = p)

    ``active`` is False exactly when f == 1 and S == 1 (late_value 1 and no loss risk); the
    controllers then ignore delivery times.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        tl = (cfg.get("scoring") or {}).get("timeliness") or {}
        pl = cfg.get("planner") or {}
        self.deadline_s = float(tl.get("deadline_s", 120.0))
        self.scored_late_value = float(tl.get("late_value", 0.5))
        self.late_value = self.scored_late_value
        self.slack_frac = float(pl.get("deadline_slack_frac", 0.1))
        p = float((cfg.get("risk") or {}).get("loss_prob_per_mission", 0.0))
        t_exp = (float(cfg["battery"]["initial_wh"]) / float(cfg["energy"]["move_wh_per_cell"])
                 * float(cfg["time"]["move_s_per_cell"]))
        self.hazard = -math.log(1.0 - p) / t_exp if 0.0 < p < 1.0 else 0.0
        self.fresh_matters = self.late_value < 1.0
        self.active = self.fresh_matters or self.hazard > 0.0

    def f(self, delay_s: float) -> float:
        return 1.0 if delay_s <= self.deadline_s else self.late_value

    def survival(self, dt_s: float) -> float:
        return math.exp(-self.hazard * max(0.0, dt_s)) if self.hazard > 0.0 else 1.0


def expected_priority(cfg: dict[str, Any]) -> float:
    rc = cfg.get("env", {}).get("regions", {})
    fr, pr = rc.get("fractions", {}), rc.get("priorities", {})
    tot = sum(float(v) for v in fr.values()) or 1.0
    return float(sum(float(fr.get(r, 0.0)) / tot * float(pr.get(r, 1.0)) for r in fr)) or 1.0


class OpportunityCosts:
    """Storage and transmit costs derived from the config and the fitted tables.

    value_per_cell  = pi_bar * p0 * recall(L*)      expected delivered value of one more cell,
                      L* = the smallest level within one validation positive of the best level
    cell_energy_wh  = move + capture + inference (+hover) + compress energy for one cell
    c_t [per s]     = value_per_cell * (hover_power_w / 3600) / cell_energy_wh
                      (a transmit-second burns hover energy that would have flown this many cells)
    c_s [per MB]    = value_per_cell / size(L*) * min(1, expected_demand_mb / capacity_mb)
                      expected_demand_mb = reachable_cells * size(L*), reachable_cells = battery / cell_energy
                      (a stored MB displaces a best-level image once storage would bind)
    """

    def __init__(self, cfg: dict[str, Any], tables: SharedTables) -> None:
        e, t = cfg["energy"], cfg["time"]
        self.pi_bar = expected_priority(cfg)
        self.p0 = float(cfg.get("env", {}).get("defect_rate", 0.15))
        self.best_level = tables.reference_level()
        self.best_recall = tables.recall(self.best_level)
        self.best_size_mb = float(cfg["image"]["full_mb"]) * tables.size_ratio(self.best_level)
        self.value_per_cell = self.pi_bar * self.p0 * self.best_recall
        hover_wh_per_s = float(e["hover_power_w"]) / 3600.0
        self.cell_energy_wh = (float(e["move_wh_per_cell"]) + float(e["capture_wh"]) + float(e["inference_wh"])
                               + hover_wh_per_s * float(t["inference_s"]) + float(e["compress_wh"]))
        self.reachable_cells = float(cfg["battery"]["initial_wh"]) / self.cell_energy_wh
        self.expected_demand_mb = self.reachable_cells * self.best_size_mb
        self.capacity_mb = float(cfg["storage"]["capacity_mb"])
        self.storage_binding = min(1.0, self.expected_demand_mb / self.capacity_mb)
        self.c_tx = self.value_per_cell * hover_wh_per_s / self.cell_energy_wh
        self.c_store = self.value_per_cell / self.best_size_mb * self.storage_binding

    def summary(self) -> dict[str, float]:
        return {"value_per_cell": self.value_per_cell, "cell_energy_wh": self.cell_energy_wh,
                "reachable_cells": self.reachable_cells, "storage_binding": self.storage_binding,
                "transmit_cost_per_s": self.c_tx, "storage_cost_per_mb": self.c_store}


class HandlingPolicy:
    """max over (level L, mode) of priority x p x recall(L) - storage/transmit opportunity
    costs, subject to feasibility under the forward model and the return rule."""

    def __init__(self, cfg: dict[str, Any], tables: SharedTables, fm: ForwardModel) -> None:
        self.opp = OpportunityCosts(cfg, tables)
        # planner.cost_k_t, planner.cost_k_s: multipliers on the two opportunity costs, tuned once on
        # the development seeds with validation images; (1, 1) are the untuned weights.
        pl = cfg.get("planner") or {}
        self.k_t, self.k_s = float(pl.get("cost_k_t", 1.0)), float(pl.get("cost_k_s", 1.0))
        if self.k_t < 0 or self.k_s < 0:
            raise ValueError("planner.cost_k_t and planner.cost_k_s must be non-negative")
        self.c_store, self.c_tx = self.opp.c_store * self.k_s, self.opp.c_tx * self.k_t
        self.tables, self.fm, self.cfg = tables, fm, cfg
        self.level_names = [None] + list(cfg["compression"]["levels"])
        self.tl = Timeliness(cfg)
        self.compress_s = float(cfg["time"]["compress_s"])
        # the controller installs a function that returns the current energy-scarcity factor phi
        # in [0, 1]; None means phi == 1
        self.scarcity_fn: Any = None

    def value(self, priority: float, p: float, level: str | None, score_bin: int | None = None) -> float:
        return priority * p * self.tables.recall(level, score_bin)

    def c_tx_now(self) -> float:
        """Transmit cost per second at this decision point: c_t * phi."""
        return self.c_tx if self.scarcity_fn is None else self.c_tx * float(self.scarcity_fn())

    def costs(self, size_mb: float, bandwidth_mbps: float) -> tuple[float, float | None]:
        """(storage cost, transmit cost or None if bandwidth is zero)."""
        tx = None if bandwidth_mbps <= 0 else self.c_tx_now() * self.fm.transmit_time_s(size_mb, bandwidth_mbps)
        return self.c_store * size_mb, tx

    def best(self, state: DroneState, priority: float, p: float, age_s: float = 0.0,
             store_factor: Any = None, score_bin: int | None = None) -> Handling:
        """Best feasible handling of the *current* image in `state` (exact forward checks).

        V(L, transmit) = priority * p * recall(L) * f(age + compress + t_tx(L)) - c_t * t_tx(L)
        V(L, store)    = priority * p * recall(L) * store_factor(L, size, age + compress) - c_s * size(L)
        ``store_factor`` returns f_hat_store * survival for a stored image (the caller predicts
        when it would be delivered); None means 1.
        """
        assert state.current_image is not None
        cur = state.current_image.level
        candidates = [cur] if cur is not None else self.level_names
        best = Handling(0.0, cur, "discard")
        for L in candidates:
            st = state
            dt_c = 0.0
            if L != cur:
                ok, st = self.fm.step(st, Action.COMPRESS, k=L)
                if not ok or not self.fm.return_ok(st):
                    continue
                dt_c = self.compress_s
            size = st.current_image.size_mb
            v = self.value(priority, p, L, score_bin)
            c_store, c_tx = self.costs(size, st.bandwidth_mbps)
            if c_tx is not None:
                f_tx = self.tl.f(age_s + dt_c + self.fm.transmit_time_s(size, st.bandwidth_mbps))
                ok, st2 = self.fm.step(st, Action.TRANSMIT)
                if ok and self.fm.return_ok(st2) and v * f_tx - c_tx > best.value:
                    best = Handling(v * f_tx - c_tx, L, "transmit")
            f_st = 1.0 if store_factor is None else float(store_factor(L, size, age_s + dt_c))
            ok, st2 = self.fm.step(st, Action.STORE)
            if ok and self.fm.return_ok(st2) and v * f_st - c_store > best.value:
                best = Handling(v * f_st - c_store, L, "store")
        return best

    def options(self, state: DroneState) -> list[dict[str, Any]]:
        """Every feasible way to handle the current image, checked with the forward model and
        the return rule: {level, mode, size_mb, seconds}. "discard" is always last."""
        assert state.current_image is not None
        cur = state.current_image.level
        out: list[dict[str, Any]] = []
        for L in ([cur] if cur is not None else self.level_names):
            st = state
            if L != cur:
                ok, st = self.fm.step(st, Action.COMPRESS, k=L)
                if not ok or not self.fm.return_ok(st):
                    continue
            size = st.current_image.size_mb
            if st.bandwidth_mbps > 0:
                ok, st2 = self.fm.step(st, Action.TRANSMIT)
                if ok and self.fm.return_ok(st2):
                    out.append({"level": L, "mode": "transmit", "size_mb": size,
                                "seconds": self.fm.transmit_time_s(size, st.bandwidth_mbps)})
            ok, st2 = self.fm.step(st, Action.STORE)
            if ok and self.fm.return_ok(st2):
                out.append({"level": L, "mode": "store", "size_mb": size, "seconds": None})
        out.append({"level": cur, "mode": "discard", "size_mb": 0.0, "seconds": None})
        return out

    def best_expected(self, priority: float, p: float, bandwidth_mbps: float, storage_free_mb: float,
                      age_s: float = 0.0, store_factor: float = 1.0) -> tuple[float, str | None, str, float]:
        """Analytic version for look-ahead: (value, level, mode, size_mb); no energy check.
        ``age_s`` is the image's age when the decision is taken; ``store_factor`` the assumed
        f_hat_store * survival for an image stored at that cell."""
        best = (0.0, None, "discard", 0.0)
        for L in self.level_names:
            size = self.fm.full_mb * self.tables.size_ratio(L)
            v = self.value(priority, p, L)
            c_store, c_tx = self.costs(size, bandwidth_mbps)
            if c_tx is not None:
                f_tx = self.tl.f(age_s + (self.compress_s if L is not None else 0.0)
                                 + self.fm.transmit_time_s(size, bandwidth_mbps))
                if v * f_tx - c_tx > best[0]:
                    best = (v * f_tx - c_tx, L, "transmit", size)
            if size <= storage_free_mb and v * store_factor - c_store > best[0]:
                best = (v * store_factor - c_store, L, "store", size)
        return best


# ---------------------------------------------------------------------------
# Base class: sweep + capture + handle + return rule
# ---------------------------------------------------------------------------

class SweepController(Controller):
    """Reactive skeleton: handle the current image if any, else capture here, else move on.

    Subclasses define ``handle(obs, state)`` and ``next_cell(obs, state)``; everything
    passes through the return rule (battery after the action must still cover the
    flight home plus the margin) and the step budget.
    """

    analyze = False            # whether the controller runs ANALYZE_ONBOARD after CAPTURE
    MACRO_STEPS = 5            # move + capture + analyze + compress + handle

    def __init__(self, seed: int, config: dict[str, Any], env: Any = None,
                 tables: SharedTables | None = None, **_: Any) -> None:
        self.seed = int(seed)
        self.cfg = config
        self.fm = ForwardModel(config)
        self.tables = tables or SharedTables(config)
        self.policy = HandlingPolicy(config, self.tables, self.fm)
        self.tl = self.policy.tl
        self.n = int(config.get("env", {}).get("grid_n", 10))
        t = config["time"]
        self.move_s = float(t["move_s_per_cell"])
        # time one more cell takes: fly there, capture, analyse, compress (transmit time not included)
        self.cell_overhead_s = float(t["capture_s"]) + float(t["inference_s"]) + float(t["compress_s"])
        self.cell_time_s = self.move_s + self.cell_overhead_s
        self.use_scarcity = True
        self._scarcity_ctx: tuple[Observation, DroneState] | None = None
        self._scarcity_cache: tuple[int, float] | None = None
        self.scarcity_log: list[float] = []
        if self.use_scarcity:
            self.policy.scarcity_fn = self.scarcity_now
        self.reset()

    def reset(self) -> None:
        self.captured: set[tuple[int, int]] = set()
        self.current_level: str | None = None
        self.stored_levels: list[str | None] = []
        self.stored_values: list[float] = []
        self.current_p: float | None = None
        self.current_bin: int | None = None           # score bin of the image in hand (recall model)
        self.returning = False
        # bookkeeping for timeliness: the mission clock, the capture time of the image in hand,
        # and per stored image its capture time, worth (priority * p * recall) and urgency
        self.now = 0.0
        self.current_capture_t: float | None = None
        self.current_priority: float | None = None
        self.current_urgent = False
        self.stored_meta: list[dict[str, Any]] = []

    # -- bookkeeping of what we did (the observation does not carry levels) ---------------
    def _sync(self, obs: Observation) -> None:
        self.now = float(getattr(obs, "time_s", 0.0))
        if not obs.has_current_image:
            self.current_level = None
            self.current_p = None
            self.current_bin = None
            self.current_capture_t = None
            self.current_priority = None
            self.current_urgent = False
        elif self.current_capture_t is None:
            self.current_capture_t = self.now          # first observation after CAPTURE
        m = len(obs.stored_image_summaries)
        if m < len(self.stored_meta):
            self.stored_meta = self.stored_meta[:m]
        while len(self.stored_meta) < m:
            self.stored_meta.append({"capture_t": self.now, "worth": 0.0, "urgent": False})
        n = len(obs.stored_image_summaries)
        if n != len(self.stored_levels):           # transmit/store happened as planned
            self.stored_levels = self.stored_levels[:n] if n < len(self.stored_levels) else self.stored_levels + [None] * (n - len(self.stored_levels))
            self.stored_values = self.stored_values[:n] if n < len(self.stored_values) else self.stored_values + [0.0] * (n - len(self.stored_values))

    def state(self, obs: Observation) -> DroneState:
        return self.fm.state(obs, self.current_level, self.stored_levels)

    def priority(self, obs: Observation) -> float:
        return float(obs.region_priorities[obs.region_of_current_cell])

    # -- hooks ----------------------------------------------------------------------------
    def handle(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]]:
        raise NotImplementedError

    def next_cell(self, obs: Observation, state: DroneState) -> tuple[int, int] | None:
        raise NotImplementedError

    def before_move(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]] | None:
        return None

    def pre_capture(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]] | None:
        """Hook that runs with an empty buffer before anything else at a cell (default: nothing)."""
        return None

    # -- timeliness helpers -----------------------------------------------------------------
    def image_age(self) -> float:
        """Age of the image in hand in seconds."""
        return 0.0 if self.current_capture_t is None else max(0.0, self.now - self.current_capture_t)

    def time_to_landing(self, state: DroneState) -> float:
        """Estimate of the time until landing: the cells the spare battery still covers (at most
        the uncaptured ones) at one cell_time_s each, plus the flight home."""
        spare = state.battery_wh - self.fm.return_cost_wh(state.position) - self.fm.margin_wh
        n_afford = max(0, int(spare / self.policy.opp.cell_energy_wh))
        n_left = max(0, self.n * self.n - len(self.captured))
        return min(n_afford, n_left) * self.cell_time_s + manhattan(state.position, self.fm.base) * self.move_s

    # -- energy scarcity ------------------------------------------------------------------------
    def remaining_cells(self) -> list[tuple[int, int]]:
        """Cells this controller still intends to capture. ``captured`` already contains the
        cells a rule excludes and, for the skip-aware oracle, every clean cell."""
        return [(r, c) for r in range(self.n) for c in range(self.n) if (r, c) not in self.captured]

    def energy_scarcity(self, obs: Observation, state: DroneState) -> float:
        """phi in [0, 1]: the share of hover energy that would have to come out of flying.

            usable = battery - margin
            E_need = energy to capture every remaining cell with no transmission and fly home
                     (nearest-neighbour tour from here: moves * move_wh + cells * per-cell overhead
                      + flight home from the last cell)
            H      = hover energy to send every remaining image at the best level L*
                     (remaining cells + the image in hand + stored images, each at the mean
                      prior rate of the live cells)
            phi    = clip((E_need + H - usable) / H, 0, 1)

        phi = 1 when the battery cannot even cover the remaining cells (every hover second costs
        a cell); phi = 0 when it covers the cells and the dearest transmission
        of every image (hovering displaces nothing). In between it is the fraction of that hover
        demand the battery does not cover. Everything comes from the Observation and the config;
        there is no fitted constant.
        """
        cells = self.remaining_cells()
        pos, moves = state.position, 0
        if cells:
            import numpy as np
            arr = np.asarray(cells, dtype=int)
            alive = np.ones(len(arr), dtype=bool)
            cur = np.asarray(pos, dtype=int)
            for _ in range(len(arr)):
                d = np.abs(arr - cur).sum(axis=1)
                d[~alive] = 10 ** 9
                j = int(np.argmin(d))                    # nearest; ties go to the lowest (row, col)
                moves += int(d[j])
                cur = arr[j]
                alive[j] = False
            pos = (int(cur[0]), int(cur[1]))
        opp = self.policy.opp
        e_need = (moves * self.fm.move_wh + len(cells) * (opp.cell_energy_wh - self.fm.move_wh)
                  + self.fm.return_cost_wh(pos))
        usable = state.battery_wh - self.fm.margin_wh
        n_img = len(cells) + (1 if state.current_image is not None else 0) + len(state.stored_images)
        live = [float(b) for row in obs.bandwidth_prior_map for b in row if b > 0]
        if n_img == 0 or not live:
            return 1.0 if usable < e_need else 0.0
        h = n_img * self.fm.hover_wh(self.fm.transmit_time_s(opp.best_size_mb, sum(live) / len(live)))
        return min(1.0, max(0.0, (e_need + h - usable) / h))

    def scarcity_now(self) -> float:
        """phi for the current decision point, computed once per step and logged."""
        obs, state = self._scarcity_ctx
        if self._scarcity_cache is None or self._scarcity_cache[0] != obs.step:
            self._scarcity_cache = (obs.step, self.energy_scarcity(obs, state))
            self.scarcity_log.append(self._scarcity_cache[1])
        return self._scarcity_cache[1]

    def stats(self) -> dict[str, Any]:
        if not self.use_scarcity or not self.scarcity_log:
            return {}
        return {"scarcity_mean": sum(self.scarcity_log) / len(self.scarcity_log),
                "scarcity_first": self.scarcity_log[0], "scarcity_last": self.scarcity_log[-1],
                "scarcity_share_zero": sum(1 for x in self.scarcity_log if x <= 0.0) / len(self.scarcity_log),
                "scarcity_share_one": sum(1 for x in self.scarcity_log if x >= 1.0) / len(self.scarcity_log)}

    def store_outlook(self, obs: Observation, state: DroneState) -> Any:
        """f_hat_store * survival for an image stored now, as a function (level, size_mb, age_s).
        Myopic default (Greedy): a stored image is delivered at landing. None: no discount."""
        if not self.tl.active:
            return None
        t_land = self.time_to_landing(state)
        return lambda level, size_mb, age_s: self.tl.f(age_s + t_land) * self.tl.survival(t_land)

    # -- the loop -------------------------------------------------------------------------
    def act(self, obs: Observation) -> tuple[Action, dict[str, Any]]:
        self._sync(obs)
        state = self.state(obs)
        self._scarcity_ctx = (obs, state)
        if obs.has_current_image:
            if self.current_priority is None:
                self.current_priority = self.priority(obs)
            return self._record(self.handle(obs, state))
        if self.returning:
            return Action.RETURN_TO_CHARGE, {}

        first = self.pre_capture(obs, state)
        if first is not None:
            return self._record(first)

        pos = obs.position
        if pos not in self.captured:
            # capture here if the whole macro (capture[+analyze+compress+handle]) and the
            # flight home still fit the battery and the step budget
            ok, st = self.fm.step(state, Action.CAPTURE)
            if ok and self.analyze:
                ok, st = self.fm.step(st, Action.ANALYZE_ONBOARD)
            need = self.MACRO_STEPS - 1 + 1
            if ok and self.fm.return_ok(st) and self.fm.steps_left(obs) >= need:
                self.captured.add(pos)
                return Action.CAPTURE, {}
            return self._return()

        pending = self.before_move(obs, state)
        if pending is not None:
            return self._record(pending)

        target = self.next_cell(obs, state)
        if target is None:
            return self._return()
        ok, st = self.fm.step(state, Action.MOVE, to=target)
        ok2, st2 = self.fm.step(st, Action.CAPTURE) if ok else (False, st)
        if ok2 and self.analyze:
            ok2, st2 = self.fm.step(st2, Action.ANALYZE_ONBOARD)
        if ok and ok2 and self.fm.return_ok(st2) and self.fm.steps_left(obs) >= self.MACRO_STEPS + 1:
            return Action.MOVE, {"to": target}
        return self._return()

    def _return(self) -> tuple[Action, dict[str, Any]]:
        self.returning = True
        return Action.RETURN_TO_CHARGE, {}

    def _record(self, act_kw: tuple[Action, dict[str, Any]]) -> tuple[Action, dict[str, Any]]:
        action, kw = act_kw
        if action is Action.COMPRESS:
            self.current_level = kw["k"]
        elif action is Action.STORE:
            self.stored_levels.append(self.current_level)
            self.stored_values.append(self.current_p or 0.0)
            worth = (self.current_priority or 0.0) * (self.current_p or 0.0) * self.tables.recall(self.current_level, self.current_bin)
            self.stored_meta.append({"capture_t": self.current_capture_t if self.current_capture_t is not None else self.now,
                                     "worth": worth, "urgent": bool(self.current_urgent)})
        elif action is Action.TRANSMIT and "stored_index" in kw:
            i = int(kw["stored_index"])
            del self.stored_levels[i]
            del self.stored_values[i]
            if i < len(self.stored_meta):
                del self.stored_meta[i]
        return action, kw

    # -- shared handling for analysing controllers ----------------------------------------
    def handle_with_policy(self, obs: Observation, state: DroneState, p: float) -> tuple[Action, dict[str, Any]]:
        if obs.onboard_score is None and self.analyze:
            ok, st = self.fm.step(state, Action.ANALYZE_ONBOARD)
            if ok and self.fm.return_ok(st):
                return Action.ANALYZE_ONBOARD, {}
            return Action.DISCARD, {}
        self.current_p = p
        # the recall model conditions on what the onboard detector saw, not on p itself
        # (an oracle's p is the true label; its score bin still comes from the onboard score)
        self.current_bin = self.tables.score_bin(self.tables.p_defect(obs.onboard_score) if obs.onboard_score is not None else None)
        h = self.policy.best(state, self.priority(obs), p, age_s=self.image_age(),
                             store_factor=self.store_outlook(obs, state), score_bin=self.current_bin)
        if h.mode == "discard":
            return Action.DISCARD, {}
        if h.level != state.current_image.level:
            return Action.COMPRESS, {"k": h.level}
        return (Action.TRANSMIT, {}) if h.mode == "transmit" else (Action.STORE, {})
