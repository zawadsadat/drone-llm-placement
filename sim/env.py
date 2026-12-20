"""Grid inspection environment built on ``sim.resources``.

The seed fully determines the map: region labels, defect cells, the per-cell link rate and the
per-step rate noise. Every cell is backed by one real BFD-UAV2K image of the chosen pool (test,
or validation for tuning) taken from the per-image score file: defect cells draw from the
positive images without replacement, clean cells from the clean images with replacement, and a
repeated clean image gets its own id per cell. No pixel data is loaded here; only the stored
scores are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

import math

from sim.detector import DetectorTable, load_detector_table
from sim.link import path_loss_rate_map
from sim.resources import Action, DroneState, Image, apply, base_position, initial_state
from sim.rules import Rule, scale_map

REGIONS = ("roof", "facade", "hvac")


@dataclass(frozen=True)
class Observation:
    """Everything a controller is allowed to see. No ground truth."""

    position: tuple[int, int]
    battery_wh: float
    storage_free_mb: float
    bandwidth_mbps: float
    has_current_image: bool
    current_image_size_mb: float | None
    onboard_score: float | None
    stored_image_summaries: tuple[dict[str, Any], ...]   # {"size_mb", "level"} only
    region_of_current_cell: str
    region_priorities: dict[str, float]
    visited_mask: tuple[tuple[bool, ...], ...]
    step: int
    action_history: tuple[dict[str, Any], ...]
    bandwidth_prior_map: tuple[tuple[float, ...], ...]   # mean rate of every cell in Mbps, without the per-step noise
    region_map: tuple[tuple[str, ...], ...]              # building layout: region label of every cell
    active_rules: tuple[dict[str, Any], ...]             # operator messages delivered so far: {text, t_arrive, effect}
    time_s: float = 0.0                                  # mission clock (seconds since take-off)


OBSERVATION_FIELDS = (
    "position", "battery_wh", "storage_free_mb", "bandwidth_mbps", "has_current_image",
    "current_image_size_mb", "onboard_score", "stored_image_summaries",
    "region_of_current_cell", "region_priorities", "visited_mask", "step", "action_history",
    "bandwidth_prior_map", "region_map", "active_rules", "time_s",
)


@dataclass(frozen=True)
class EpisodeResult:
    """What scoring needs after an episode; produced by ``InspectionEnv.result()``."""

    final_state: DroneState
    initial_battery_wh: float
    transmitted: tuple[Image, ...]
    captured_cells: frozenset[tuple[int, int]]
    steps: int
    termination: str
    action_history: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    # one record per captured image, in capture order:
    # {uid, cell, image_id, capture_time_s, capture_step, stored_at_s, route, delivery_time_s,
    #  delivery_step, level, size_mb}; route is tx_at_capture | stored_uploaded | landed |
    #  discarded | lost | undelivered
    image_log: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    end_time_s: float = 0.0
    peak_storage_mb: float = 0.0
    steps_storage_above_90: int = 0
    transmit_time_s: float = 0.0          # total hover time spent transmitting
    storage_capacity_mb: float = 0.0
    lost_at_s: float | None = None


def _json_safe(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in kwargs.items()}


class InspectionEnv:
    def __init__(self, seed: int, config: dict[str, Any]) -> None:
        self.seed = int(seed)
        self.config = config
        ecfg = config.get("env", {})
        self.n = int(ecfg.get("grid_n", 10))
        self.max_steps = int(ecfg.get("max_steps", 200))
        self.defect_rate = float(ecfg.get("defect_rate", 0.15))
        rcfg = ecfg.get("regions", {})
        self.region_fractions = {r: float(rcfg.get("fractions", {}).get(r, 1.0)) for r in REGIONS}
        self.region_priorities = {r: float(rcfg.get("priorities", {}).get(r, 1.0)) for r in REGIONS}
        bcfg = ecfg.get("bandwidth", {})
        self.noise_sigma = float(bcfg.get("noise_sigma", 0.2))
        self.path_loss_cfg = bcfg.get("path_loss") or {}
        self.cell_size_m = float(ecfg.get("cell_size_m", 10.0))      # assumption: 10 m cells (used by the link model)
        self.snr_map: np.ndarray | None = None
        self.base = base_position(config)
        self.storage_capacity_mb = float(config["storage"]["capacity_mb"])

        # dataset.pool: "test" fills the building with test images; "val" with validation images, so
        # that the planner weights and the prompts are tuned without any test image.
        # dataset.exclude_buildings leaves whole buildings out of the pool.
        dcfg = config.get("detector") or {}
        dset = config.get("dataset") or {}
        self.pool = str(dset.get("pool", "test"))
        if self.pool not in ("test", "val"):
            raise ValueError(f"dataset.pool must be test or val, got {self.pool!r}")
        self.table: DetectorTable = load_detector_table(dcfg.get("scores_path"), split=self.pool,
                                                        exclude_buildings=tuple(dset.get("exclude_buildings") or ()))

        self._build_map()

        # Operator messages (sim/rules.py). Their structured effects define the mission's true
        # priorities; delivery only controls when the drone is told (scoring uses the final map).
        # The plain environment has none; sim.messages.MessageEnv adds one.
        self._static_rules: list[Rule] = []
        self._base_priority = np.array([[self.region_priorities[str(self.region_map[r, c])] for c in range(self.n)]
                                        for r in range(self.n)], dtype=float)
        self.rules: list[Rule] = list(self._static_rules)
        self._refresh_priorities()
        self._region_tuple = tuple(tuple(str(x) for x in row) for row in self.region_map)
        # "expected flight time": how long the battery lasts in forward flight
        self.expected_flight_time_s = (float(config["battery"]["initial_wh"])
                                       / float(config["energy"]["move_wh_per_cell"])
                                       * float(config["time"]["move_s_per_cell"]))
        # Loss risk (config block "risk"): constant hazard over the expected flight time. The
        # loss time is drawn once per seed from its own stream with the same uniform draw for
        # every loss probability, so all controllers (and all probabilities) are paired.
        self.loss_prob = float((config.get("risk") or {}).get("loss_prob_per_mission", 0.0))
        u = float(np.random.default_rng([self.seed, 5]).random())
        if 0.0 < self.loss_prob < 1.0:
            self.loss_hazard = -math.log(1.0 - self.loss_prob) / self.expected_flight_time_s
            self._t_loss = -math.log(1.0 - u) / self.loss_hazard
        elif self.loss_prob >= 1.0:
            self.loss_hazard, self._t_loss = float("inf"), 0.0
        else:
            self.loss_hazard, self._t_loss = 0.0, float("inf")
        self._state: DroneState | None = None
        self.reset()

    # -- map generation (ground truth) -----------------------------------------

    def _build_map(self) -> None:
        rng = np.random.default_rng([self.seed, 0])
        n = self.n
        weights = np.array([self.region_fractions[r] for r in REGIONS], dtype=float)
        weights /= weights.sum()
        region_idx = rng.choice(len(REGIONS), size=(n, n), p=weights)
        self.region_map = np.array(REGIONS, dtype=object)[region_idx]
        self.defect_map = rng.random((n, n)) < self.defect_rate
        rng.random((n, n))                    # two reserved blocks of this stream; the image
        rng.random((n, n))                    # assignment below continues after them
        bw, self.snr_map = path_loss_rate_map(n, self.cell_size_m, self.path_loss_cfg, self.seed)
        self.bandwidth_map = bw
        self._bandwidth_prior = tuple(tuple(float(x) for x in row) for row in bw)   # exposed to controllers

        # One real image per cell: positives for defect cells (without replacement), clean images
        # for clean cells (with replacement: the pool holds fewer distinct clean images than a
        # building has clean cells). A repeated clean image gets its own id per cell
        # (<image>#2, ...), so image -> cell is a bijection.
        defect_cells = [(r, c) for r in range(n) for c in range(n) if self.defect_map[r, c]]
        clean_cells = [(r, c) for r in range(n) for c in range(n) if not self.defect_map[r, c]]
        if len(defect_cells) > len(self.table.positives) or (clean_cells and not self.table.negatives):
            raise ValueError(f"grid needs {len(defect_cells)} positive images but the pool has "
                             f"{len(self.table.positives)} positive / {len(self.table.negatives)} clean")
        pos = rng.choice(np.array(self.table.positives, dtype=object), size=len(defect_cells), replace=False)
        neg = rng.choice(np.array(self.table.negatives, dtype=object), size=len(clean_cells), replace=True)
        seen: dict[str, int] = {}
        neg_ids = []
        for x in (str(v) for v in neg):
            seen[x] = seen.get(x, 0) + 1
            neg_ids.append(x if seen[x] == 1 else f"{x}#{seen[x]}")
        self.image_ids = {**dict(zip(defect_cells, (str(x) for x in pos))), **dict(zip(clean_cells, neg_ids))}
        self.cell_of_image = {v: k for k, v in self.image_ids.items()}
        assert len(self.cell_of_image) == n * n

    def ground_truth(self) -> dict[str, Any]:
        """For scoring and tests only. Never exposed through Observation."""
        return {
            "region_map": self.region_map.copy(),
            "defect_map": self.defect_map.copy(),
            "bandwidth_map": self.bandwidth_map.copy(),
            "image_ids": dict(self.image_ids),
            "priority_map": self.priority_map.copy(),     # true priorities with every operator message applied
            "rules": [{**r.as_obs(), "meta": r.meta} for r in self.rules],
        }

    # -- episode -----------------------------------------------------------------

    def reset(self) -> Observation:
        self._noise_rng = np.random.default_rng([self.seed, 1])
        state = initial_state(self.config, position=self.base)
        self._initial_battery = state.battery_wh
        self._state = replace(state, bandwidth_mbps=self._measure_bandwidth(state.position))
        self._step = 0
        self._onboard_score: float | None = None
        self._visited = np.zeros((self.n, self.n), dtype=bool)
        self._visited[self.base] = True
        self._history: list[dict[str, Any]] = []
        self._transmitted: list[Image] = []
        self._captured: set[tuple[int, int]] = set()
        self._done = False
        self._termination: str | None = None
        self._compute_wh = 0.0
        self._compute_s = 0.0
        self._image_log: list[dict[str, Any]] = []
        self._peak_storage_mb = 0.0
        self._steps_storage_above_90 = 0
        self._transmit_time_s = 0.0
        self._lost_at_s: float | None = None
        self.rules = list(self._static_rules)
        self._refresh_priorities()
        self._deliver_messages()
        return self.observe()

    def _refresh_priorities(self) -> None:
        self.priority_map = self._base_priority * scale_map([r.effect for r in self.rules], self.region_map)

    def _deliver_messages(self, final: bool = False) -> None:
        """Hook called at the start of an episode, at the end of every step and once more when the
        episode has ended (``final``). The plain environment has no operator message;
        sim.messages.MessageEnv delivers its message here."""

    def charge_compute(self, seconds: float, power_w: float, advance_clock: bool = True) -> float:
        """Charge onboard computation (e.g. an LLM call) to the battery and the clock.
        Returns the energy charged in Wh; the battery never goes below zero.
        ``advance_clock=False`` (a non-waiting adviser): the energy is charged but the mission
        clock does not move, because the drone keeps flying while the model answers."""
        if self._done or seconds <= 0:
            return 0.0
        s = self._state
        wh = min(float(power_w) * float(seconds) / 3600.0, s.battery_wh)
        self._state = replace(s, battery_wh=s.battery_wh - wh, time_s=s.time_s + (float(seconds) if advance_clock else 0.0))
        self._compute_wh += wh
        self._compute_s += float(seconds)
        return wh

    def cell_priority(self, cell: tuple[int, int]) -> float:
        return float(self.priority_map[cell])

    def _active_rules(self) -> tuple[dict[str, Any], ...]:
        t = self._state.time_s
        return tuple(r.as_obs() for r in self.rules
                     if r.t_arrive * self.expected_flight_time_s <= t + 1e-9
                     and not (r.meta and r.meta.get("arrived_at_s", 0) is None))

    def _measure_bandwidth(self, pos: tuple[int, int]) -> float:
        base = float(self.bandwidth_map[pos])
        if base <= 0.0:
            return 0.0
        return base * float(np.exp(self._noise_rng.normal(0.0, self.noise_sigma)))

    def _in_bounds(self, pos: tuple[int, int]) -> bool:
        return 0 <= pos[0] < self.n and 0 <= pos[1] < self.n

    def step(self, action: Action, **kwargs: Any) -> tuple[Observation, dict[str, Any], bool]:
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        state = self._state
        assert state is not None

        if action is Action.MOVE and "to" in kwargs and not self._in_bounds(tuple(kwargs["to"])):
            new_state, info = state, {"ok": False, "reason": f"target {kwargs['to']} is off the grid",
                                      "energy_wh": 0.0, "time_s": 0.0}
        else:
            call_kwargs = dict(kwargs)
            if action is Action.CAPTURE:
                call_kwargs["image_id"] = self.image_ids[state.position]
                call_kwargs["uid"] = len(self._image_log)
            new_state, info = apply(state, action, self.config, **call_kwargs)

        # Loss: the drone is gone at t_loss. An action that would finish after t_loss does not
        # take effect (an unfinished transmit is not delivered, an unfinished return does not land).
        if self._t_loss <= state.time_s or (info["ok"] and new_state.time_s > self._t_loss):
            self._lost_at_s = max(self._t_loss, 0.0)
            self._state = replace(state, time_s=max(state.time_s, self._lost_at_s), done=True)
            self._step += 1
            self._history.append({"step": self._step, "action": action.name, "kwargs": _json_safe(kwargs),
                                  "ok": False, "reason": "drone lost"})
            self._done, self._termination = True, "lost"
            info = {"ok": False, "reason": "drone lost", "lost": True, "energy_wh": 0.0, "time_s": 0.0,
                    "step": self._step, "termination": "lost"}
            return self.observe(), info, True

        if info["ok"]:
            step_no = self._step + 1
            if action is Action.CAPTURE:
                img = new_state.current_image
                self._image_log.append({"uid": img.uid, "cell": [int(state.position[0]), int(state.position[1])],
                                        "image_id": img.image_id, "capture_time_s": img.capture_time_s,
                                        "capture_step": step_no, "stored_at_s": None, "route": None,
                                        "delivery_time_s": None, "delivery_step": None, "level": None,
                                        "size_mb": img.size_mb})
            elif action in (Action.COMPRESS, Action.DISCARD) and "source" in info:
                # sim.stored_ops: the action applies to a stored image (info["source"] = "stored[i]")
                img_ = state.stored_images[int(kwargs["stored_index"])]
                if action is Action.DISCARD and img_.uid is not None:
                    self._image_log[img_.uid]["route"] = "discarded"
            elif action is Action.STORE and state.current_image.uid is not None:
                self._image_log[state.current_image.uid]["stored_at_s"] = new_state.time_s
            elif action is Action.DISCARD and state.current_image.uid is not None:
                self._image_log[state.current_image.uid]["route"] = "discarded"
            elif action is Action.TRANSMIT:
                self._transmit_time_s += float(info.get("time_s", 0.0))
                idx_ = kwargs.get("stored_index")
                sent = state.current_image if idx_ is None else state.stored_images[int(idx_)]
                if sent.uid is not None:
                    self._image_log[sent.uid].update({
                        "route": "tx_at_capture" if idx_ is None else "stored_uploaded",
                        "delivery_time_s": new_state.time_s, "delivery_step": step_no,
                        "level": sent.level, "size_mb": sent.size_mb})

        if info["ok"]:
            if action is Action.ANALYZE_ONBOARD:
                self._onboard_score = self.table.onboard_score(new_state.current_image.image_id)
            elif action is Action.CAPTURE:
                self._captured.add(state.position)
                self._onboard_score = None
            elif action in (Action.STORE, Action.DISCARD) and "source" not in info:
                self._onboard_score = None
            elif action is Action.TRANSMIT:
                idx = kwargs.get("stored_index")
                if idx is None:
                    self._transmitted.append(state.current_image)
                    self._onboard_score = None
                else:
                    self._transmitted.append(state.stored_images[int(idx)])

        self._step += 1
        self._visited[new_state.position] = True
        new_state = replace(new_state, bandwidth_mbps=self._measure_bandwidth(new_state.position))
        self._state = new_state
        used_mb = self.storage_capacity_mb - new_state.storage_free_mb
        self._peak_storage_mb = max(self._peak_storage_mb, used_mb)
        if used_mb > 0.9 * self.storage_capacity_mb:
            self._steps_storage_above_90 += 1
        self._history.append({"step": self._step, "action": action.name, "kwargs": _json_safe(kwargs),
                              "ok": info["ok"], "reason": info["reason"]})
        self._deliver_messages()

        if new_state.landed:
            self._done, self._termination = True, "landed"
        elif new_state.battery_wh <= 1e-9:
            self._done, self._termination = True, "battery_depleted"
        elif self._step >= self.max_steps:
            self._done, self._termination = True, "max_steps"

        info = {**info, "step": self._step, "termination": self._termination}
        return self.observe(), info, self._done

    def observe(self) -> Observation:
        s = self._state
        assert s is not None
        img = s.current_image
        return Observation(
            position=s.position,
            battery_wh=s.battery_wh,
            storage_free_mb=s.storage_free_mb,
            bandwidth_mbps=s.bandwidth_mbps,
            has_current_image=img is not None,
            current_image_size_mb=None if img is None else img.size_mb,
            onboard_score=self._onboard_score,
            stored_image_summaries=tuple({"size_mb": i.size_mb, "level": i.level} for i in s.stored_images),
            region_of_current_cell=str(self.region_map[s.position]),
            region_priorities=dict(self.region_priorities),
            visited_mask=tuple(tuple(bool(x) for x in row) for row in self._visited),
            step=self._step,
            action_history=tuple(dict(h) for h in self._history),
            bandwidth_prior_map=self._bandwidth_prior,
            region_map=self._region_tuple,
            active_rules=self._active_rules(),
            time_s=float(s.time_s),
        )

    @property
    def done(self) -> bool:
        return self._done

    def result(self) -> EpisodeResult:
        if not self._done:
            raise RuntimeError("episode not finished")
        self._deliver_messages(final=True)     # a message that never arrived still defines the value
        final = self._state
        log = [dict(e) for e in self._image_log]
        for img in final.stored_images:        # still on board at the end
            if img.uid is None:
                continue
            e = log[img.uid]
            e["level"], e["size_mb"] = img.level, img.size_mb
            if final.landed:
                e["route"], e["delivery_time_s"], e["delivery_step"] = "landed", final.time_s, self._step
            else:
                e["route"] = "lost"
        if final.current_image is not None and final.current_image.uid is not None:
            log[final.current_image.uid]["route"] = "undelivered"
        for e in log:
            if e["route"] is None:
                e["route"] = "undelivered"
        return EpisodeResult(
            final_state=self._state,
            initial_battery_wh=self._initial_battery,
            transmitted=tuple(self._transmitted),
            captured_cells=frozenset(self._captured),
            steps=self._step,
            termination=self._termination or "unknown",
            action_history=tuple(self._history),
            image_log=tuple(log),
            end_time_s=float(final.time_s),
            peak_storage_mb=float(self._peak_storage_mb),
            steps_storage_above_90=int(self._steps_storage_above_90),
            transmit_time_s=float(self._transmit_time_s),
            storage_capacity_mb=float(self.storage_capacity_mb),
            lost_at_s=self._lost_at_s,
        )
