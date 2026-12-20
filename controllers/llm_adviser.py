"""Per-image adviser: a decider picks how each image is handled; the planner does everything else.

HandlingRoleController ("adviser")
    The receding-horizon planner routes the drone and uploads stored images. After each capture and
    onboard analysis a *decider* picks one feasible way to handle the image (level, transmit or
    store, or discard). config adviser:

      decider  llm        an LLM picks from the feasible options (prompt: docs/prompts.md)
               planner    the planner's own choice (the controls and the decision-delay sweep)
               knee_rule  a fixed rule in place of the model: "store:knee" when that option is
                          feasible, else the planner's choice; no call, no latency
      mode     blocking      the drone hovers while the decider answers (the waiting adviser); hover
                             and inference energy are charged and the mission clock advances by the
                             latency
               non_blocking  the raw image is stored at full size and the drone flies on (the
                             non-waiting adviser); inference energy only; the choice is executed at
                             the first decision point after the answer is ready, at the bandwidth of
                             the cell the drone is in then; feasibility and the return rule are
                             checked again there and the planner's choice is used (and counted) if
                             the choice is no longer feasible
               energy_only   the planner decides at once; inference energy is charged, nothing else
      gate_p     the decider is asked only when P(defect) >= gate_p; the planner handles the rest at
                 no charge
      latency_s  decider planner: artificial decision latency per image, in seconds

The latency charged per LLM call is llm.fixed_latency_s["adviser"] with llm.charged_latency = fixed,
else the measured one (controllers/llm_client.py).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from controllers.llm_client import fixed_latency
from controllers.receding_horizon import RecedingHorizonController
from sim.env import Observation
from sim.resources import Action, DroneState, Image, manhattan

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_PATH = REPO_ROOT / "configs" / "adviser_examples.json"
BIN_NAMES = ("low (p_defect below 0.1)", "medium (0.1 to 0.5)", "high (above 0.5)")

# --------------------------------------------------------------------------------------------
# Adviser prompt (docs/prompts.md): the state, one line per feasible option (size, recall for the
# image's score bin, time and energy of a transmission, on-time prediction) and worked examples
# taken from the planner's own choices; the answer is a reason, then the choice.
# --------------------------------------------------------------------------------------------
HANDLE_SYSTEM = """You decide what an inspection drone does with one image it has just captured and analysed.
What an image is worth: priority x p_defect x recall of the level it is delivered at. It counts in full only if it reaches the backend within the deadline after capture. A late image counts for the late value.
Options:
- transmit:<level> sends the image now. It costs hover time and battery. Battery spent hovering cannot be used to fly to more cells.
- store:<level> keeps the image on board. The drone uploads stored images later in flight where the link is good; whatever is left is delivered at landing. Storage is limited.
- discard drops the image.
Every option lists its size, the backend recall for this image (it depends on the level and on how confident the onboard detector was), and for a transmission the time and battery it takes. It also says whether the image would arrive on time.
How to choose:
- A smaller level is cheaper but the backend misses more defects.
- Spend little on an image that is almost certainly clean.
- Prefer an option that arrives on time, unless it costs much more battery than the image is worth.
- When energy is scarce, hover time is expensive. When energy is not scarce, hover time costs nothing.
Choose exactly one of the listed options."""

ANSWER_LINE = 'Answer with one JSON object: {"reason": "<one short sentence>", "choice": "<option>"}'


def option_name(level: str | None, mode: str) -> str:
    return "discard" if mode == "discard" else f"{mode}:{level or 'original'}"


def parse_name(name: str) -> tuple[str | None, str]:
    if name == "discard":
        return None, "discard"
    mode, lvl = name.split(":")
    return (None if lvl == "original" else lvl), mode


def render_case(case: dict[str, Any]) -> str:
    """The text block for one decision: state lines, then one line per option. `case` is the
    plain-data description built by HandlingRoleController.describe (the worked examples have the same form)."""
    s = case["state"]
    where = "bandwidth here now" if not s.get("deferred") else "bandwidth expected where this will be carried out"
    scarce = "not scarce" if s["phi"] <= 0.0 else ("scarce" if s["phi"] >= 1.0 else f"partly scarce ({s['phi']:.2f})")
    lines = [f"p_defect {s['p']:.2f}; onboard confidence {BIN_NAMES[s['bin']]}; priority {s['priority']:g}",
             f"battery {s['battery_wh']:.1f} Wh; spare after the flight home {s['spare_wh']:.1f} Wh (about {s['spare_cells']} more cells); energy is {scarce}",
             f"storage free {s['storage_free_mb']:.1f} of {s['storage_capacity_mb']:g} MB; images stored {s['n_stored']}",
             f"{where} {s['bandwidth_mbps']:.2f} Mbps",
             f"deadline {s['deadline_s']:g} s after capture; late value {s['late_value']:g}; image age {s['age_s']:.0f} s",
             "options:"]
    for o in case["options"]:
        if o["mode"] == "discard":
            lines.append("- discard")
            continue
        base = f"- {o['name']}: {o['size_mb']:.2f} MB, recall {o['recall']:.2f}"
        if o["mode"] == "transmit":
            base += f", {o['seconds']:.1f} s, {o['wh']:.2f} Wh ({o['cells']:.1f} cells), {'arrives on time' if o['on_time'] else 'arrives late'}"
        else:
            base += ", " + ("upload predicted on time" if o["on_time"] else "delivered late")
        lines.append(base)
    return "\n".join(lines)


def example_reason(case: dict[str, Any], choice: str) -> str:
    """One-sentence reason for a planner choice, written from the planner's own terms."""
    conf = ("Almost certainly clean", "Uncertain image", "Likely defect")[case["state"]["bin"]]
    if choice == "discard":
        return f"{conf}: nothing here is worth its cost."
    o = next(x for x in case["options"] if x["name"] == choice)
    level = choice.split(":")[1]
    if o["mode"] == "transmit":
        return f"{conf}: {level} keeps recall {o['recall']:.2f} and arrives on time for {o['wh']:.2f} Wh."
    when = "the upload is predicted on time" if o["on_time"] else "it will be late either way"
    return f"{conf}: {level} keeps recall {o['recall']:.2f}, storing costs no hover and {when}."


def load_examples(path: Path = EXAMPLES_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text())["examples"] if path.is_file() else []


def handling_messages(case: dict[str, Any], examples: list[dict[str, Any]]) -> list[dict[str, str]]:
    parts = []
    for i, ex in enumerate(examples, 1):
        ans = {"reason": example_reason(ex, ex["choice"]), "choice": ex["choice"]}
        parts.append(f"Example {i}.\n{render_case(ex)}\n{json.dumps(ans)}")
    user = ("Worked examples (choices of the reference planner):\n" + "\n\n".join(parts) + "\n\n" if parts else "") \
        + "Now decide this one.\n" + render_case(case)
    return [{"role": "system", "content": HANDLE_SYSTEM + "\n" + ANSWER_LINE}, {"role": "user", "content": user}]


def handling_schema(names: list[str]) -> dict[str, Any]:
    props: dict[str, Any] = {"reason": {"type": "string", "maxLength": 160}, "choice": {"type": "string", "enum": names}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


class HandlingRoleController(RecedingHorizonController):
    def __init__(self, seed: int, config: dict[str, Any], env: Any = None, client: Any = None, **kw: Any) -> None:
        h = config.get("adviser") or {}
        l = config.get("llm", {})
        self.decider = str(h.get("decider", "planner"))
        self.mode = str(h.get("mode", "blocking"))
        self.gate_p = None if h.get("gate_p") is None else float(h["gate_p"])
        self.fixed_latency = None if h.get("latency_s") is None else float(h["latency_s"])
        # decider knee_rule: on exactly the images the model is asked about, the choice is "store:knee" (the
        # planner's own choice if that option is not feasible); no call, no latency. Everything else is the
        # planner, as for the other deciders.
        if self.decider not in ("llm", "planner", "knee_rule") or self.mode not in ("blocking", "non_blocking", "energy_only"):
            raise ValueError("adviser: decider is llm | planner | knee_rule, mode is blocking | non_blocking | energy_only")
        if self.decider == "knee_rule" and self.mode != "blocking":
            raise ValueError("decider knee_rule decides at once: use mode blocking (it charges no latency)")
        if self.decider == "llm" and self.mode == "energy_only":
            raise ValueError("mode energy_only is a planner control")
        if self.mode == "non_blocking" and not (config.get("sim") or {}).get("stored_ops", False):
            raise ValueError("non_blocking handling needs sim.stored_ops: true")
        self.jetson_w = float(l.get("power_w", 15.0))
        self.hover_w = float(config["energy"]["hover_power_w"])
        self.max_tokens = int(l.get("max_tokens", 200))
        self.temperature = float(l.get("temperature", 0.0))
        self.client = client
        if self.decider == "llm" and client is None:
            from controllers.llm_client import LLMClient
            self.client = LLMClient.from_config(config)
        self.examples = load_examples() if self.decider == "llm" else []
        self.fixed_s = fixed_latency(config, "adviser") if self.decider == "llm" else None
        super().__init__(seed, config, env, **kw)

    def reset(self) -> None:
        super().reset()
        self._compute_s = 0.0                     # latency not yet charged by the runner
        self._choice: tuple[str | None, str] | None = None     # decided for the image in hand
        self._submit: dict[str, Any] | None = None             # non-blocking decision riding on the next STORE
        self._exec: dict[str, Any] | None = None               # stored image whose decision is being executed
        self.tags: list[dict[str, Any]] = []                   # one per stored image, parallel to stored_levels
        self._queue_free_t = 0.0                               # when the decider is free again (one call at a time)
        self.decisions: list[dict[str, Any]] = []
        self.stats_ = {"llm_calls": 0, "llm_cache_hits": 0, "llm_latency_s": 0.0, "llm_inference_wh": 0.0, "llm_hover_wh": 0.0,
                       "llm_energy_wh": 0.0, "llm_fallbacks": 0, "llm_tokens_in": 0, "llm_tokens_out": 0,
                       "decisions": 0, "gated_to_planner": 0, "agree_with_planner": 0, "dominated_choices": 0,
                       "infeasible_at_execution": 0, "immediate_instead_of_deferred": 0, "deferred": 0,
                       "pending_at_landing": 0, "executed_same_cell": 0, "wait_s_sum": 0.0, "llm_measured_latency_s": 0.0}

    # -- runner hooks --------------------------------------------------------------------------
    def _charge_power(self) -> float:
        return self.jetson_w + (self.hover_w if self.mode == "blocking" else 0.0)

    def pending_energy_wh(self) -> float:
        return self._charge_power() * self._compute_s / 3600.0

    def pop_compute(self) -> tuple[float, float, bool] | None:
        if self._compute_s <= 0:
            return None
        s, self._compute_s = self._compute_s, 0.0
        return s, self._charge_power(), self.mode == "blocking"

    def stats(self) -> dict[str, Any]:
        s = {**super().stats(), **self.stats_}
        s["pending_at_landing"] = sum(1 for t in self.tags if t.get("pending"))
        s["llm_mean_latency_s"] = s["llm_latency_s"] / s["llm_calls"] if s["llm_calls"] else 0.0
        s["adviser"] = {"decider": self.decider, "mode": self.mode, "gate_p": self.gate_p, "latency_s": self.fixed_latency,
                        "charged_latency": "measured" if self.fixed_s is None else "fixed", "fixed_latency_s": self.fixed_s}
        return s

    # -- the decision as data ------------------------------------------------------------------
    def describe(self, obs: Observation, ev: DroneState, p: float, score_bin: int | None, priority: float,
                 age_s: float, store_factor: Any, deferred: bool) -> dict[str, Any]:
        """Everything the decider is shown for this image, as plain data: the state and, per feasible
        option, size, recall in this score bin, transmit time and energy, and the on-time prediction.
        `ev` is the state the options are evaluated in."""
        pol, fm, tl = self.policy, self.fm, self.tl
        spare = ev.battery_wh - fm.return_cost_wh(ev.position) - fm.margin_wh
        cell_wh = pol.opp.cell_energy_wh
        opts = []
        for o in pol.options(ev):
            name = option_name(o["level"], o["mode"])
            if o["mode"] == "discard":
                opts.append({"name": name, "mode": "discard", "level": None})
                continue
            dt_c = pol.compress_s if o["level"] is not None else 0.0
            if o["mode"] == "transmit":
                f = tl.f(age_s + dt_c + o["seconds"])
                wh = fm.hover_wh(o["seconds"])
                opts.append({"name": name, "mode": "transmit", "level": o["level"], "size_mb": o["size_mb"],
                             "recall": self.tables.recall(o["level"], score_bin), "seconds": o["seconds"], "wh": wh,
                             "cells": wh / cell_wh, "on_time": f >= 1.0})
            else:
                f = 1.0 if store_factor is None else float(store_factor(o["level"], o["size_mb"], age_s + dt_c))
                opts.append({"name": name, "mode": "store", "level": o["level"], "size_mb": o["size_mb"],
                             "recall": self.tables.recall(o["level"], score_bin), "on_time": f > tl.late_value + 1e-9 or tl.late_value >= 1.0})
        state = {"p": p, "bin": 2 if score_bin is None else int(score_bin), "priority": priority, "battery_wh": ev.battery_wh,
                 "spare_wh": spare, "spare_cells": max(0, int(spare / cell_wh)), "phi": float(self.scarcity_now()),
                 "storage_free_mb": ev.storage_free_mb, "storage_capacity_mb": float(self.cfg["storage"]["capacity_mb"]),
                 "n_stored": len(ev.stored_images), "bandwidth_mbps": ev.bandwidth_mbps, "deadline_s": tl.deadline_s,
                 "late_value": tl.late_value, "age_s": age_s, "deferred": deferred}
        return {"state": state, "options": opts}

    def _is_dominated(self, name: str, case: dict[str, Any]) -> bool:
        """Another feasible option of the same mode is smaller and has at least the same recall."""
        me = next((o for o in case["options"] if o["name"] == name), None)
        if me is None or me["mode"] == "discard":
            return False
        return any(o["mode"] == me["mode"] and o["name"] != name and o["size_mb"] < me["size_mb"] - 1e-12
                   and o["recall"] >= me["recall"] - 1e-12 for o in case["options"])

    def _ask(self, case: dict[str, Any], planner_name: str) -> tuple[str, float, bool]:
        """(choice, latency_s, fell back to the planner). decider planner: the planner's choice
        with the artificial latency."""
        names = [o["name"] for o in case["options"]]
        if self.decider == "planner":
            return planner_name, float(self.fixed_latency or 0.0), False
        if self.decider == "knee_rule":
            return ("store:knee", 0.0, False) if "store:knee" in names else (planner_name, 0.0, True)
        choice, latency, fallback = None, 0.0, False
        try:
            resp = self.client.chat(handling_messages(case, self.examples), handling_schema(names), self.max_tokens, self.temperature)
            latency = float(resp["latency_s"])
            self.stats_["llm_cache_hits"] += int(bool(resp.get("cached")))
            self.stats_["llm_tokens_in"] += int(resp.get("tokens_in") or 0)
            self.stats_["llm_tokens_out"] += int(resp.get("tokens_out") or 0)
            choice = json.loads(resp["text"]).get("choice")
        except Exception:  # noqa: BLE001 - server error or unparseable output
            pass
        if choice not in names:
            self.stats_["llm_fallbacks"] += 1
            choice, fallback = planner_name, True
        self.stats_["llm_measured_latency_s"] += latency
        if self.fixed_s is not None:                                 # charge the fixed latency, not the wall clock
            latency = self.fixed_s
        return choice, latency, fallback

    def _account(self, latency: float) -> None:
        self._compute_s += latency
        self.stats_["llm_calls"] += 1
        self.stats_["llm_latency_s"] += latency
        self.stats_["llm_inference_wh"] += self.jetson_w * latency / 3600.0
        hover = self.hover_w * latency / 3600.0 if self.mode == "blocking" else 0.0
        self.stats_["llm_hover_wh"] += hover
        self.stats_["llm_energy_wh"] += self.jetson_w * latency / 3600.0 + hover

    def _log(self, obs: Observation, case: dict[str, Any], choice: str, planner_name: str, executed: str, latency: float,
             fallback: bool, infeasible: bool, deferred: bool) -> dict[str, Any]:
        dom = self._is_dominated(choice, case)
        self.stats_["decisions"] += 1
        self.stats_["agree_with_planner"] += int(choice == planner_name)
        self.stats_["dominated_choices"] += int(dom)
        d = {"step": obs.step, "p_defect": case["state"]["p"], "bin": case["state"]["bin"], "priority": case["state"]["priority"],
             "bandwidth_mbps": case["state"]["bandwidth_mbps"], "options": [o["name"] for o in case["options"]],
             "choice": choice, "planner_choice": planner_name, "executed": executed, "dominated": dom, "fallback": fallback,
             "infeasible": infeasible, "deferred": deferred, "latency_s": latency}
        self.decisions.append(d)
        return d

    # -- handling ------------------------------------------------------------------------------
    def _sync(self, obs: Observation) -> None:
        super()._sync(obs)
        if not obs.has_current_image:
            self._choice = None
        n = len(obs.stored_image_summaries)
        self.tags = self.tags[:n] + [{} for _ in range(n - len(self.tags))]

    def _execute(self, state: DroneState, level: str | None, mode: str) -> tuple[Action, dict[str, Any]]:
        if mode == "discard":
            return Action.DISCARD, {}
        if level != state.current_image.level:
            return Action.COMPRESS, {"k": level}
        return (Action.TRANSMIT, {}) if mode == "transmit" else (Action.STORE, {})

    def handle(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]]:
        if obs.onboard_score is None:
            return super().handle(obs, state)                       # ANALYZE first, as the planner does
        p = self.p_current(obs)
        self.current_p = p
        self.current_bin = self.tables.score_bin(self.tables.p_defect(obs.onboard_score))
        prio, age = self.priority(obs), self.image_age()
        paid = dataclasses.replace(state, battery_wh=max(0.0, state.battery_wh - self.pending_energy_wh()))

        if self._choice is not None:                                 # second step of a decision already taken
            if self.decider == "planner":                            # the planner decides again at every step
                return self.handle_with_policy(obs, paid, p)
            level, mode = self._choice
            if option_name(level, mode) in [option_name(o["level"], o["mode"]) for o in self.policy.options(paid)]:
                return self._execute(paid, level, mode)
            self.stats_["infeasible_at_execution"] += 1              # bandwidth or battery moved: planner decides
            h = self.policy.best(paid, prio, p, age_s=age, store_factor=self.store_outlook(obs, paid), score_bin=self.current_bin)
            self._choice = (h.level, h.mode)
            return self._execute(paid, h.level, h.mode)
        if state.current_image.level is not None:                    # second step of a plain planner decision
            return self.handle_with_policy(obs, state, p)

        if self.gate_p is not None and p < self.gate_p:              # gated: the planner takes the easy ones, at no charge
            self.stats_["gated_to_planner"] += 1
            return self.handle_with_policy(obs, state, p)
        if self.decider == "planner" and self.fixed_latency is None:
            return self.handle_with_policy(obs, state, p)            # plain planner
        if self.mode == "non_blocking" and not (self.decider == "planner" and self.fixed_latency == 0.0):
            deferred = self._defer(obs, state, p, prio, age)
            if deferred is not None:
                return deferred
            self.stats_["immediate_instead_of_deferred"] += 1        # raw image cannot wait: planner decides now
            return self.handle_with_policy(obs, state, p)

        # blocking, energy_only, and the zero-latency anchor of non_blocking: decide here and now
        outlook = self.store_outlook(obs, paid)
        case = self.describe(obs, paid, p, self.current_bin, prio, age, outlook, deferred=False)
        if [o["name"] for o in case["options"]] == ["discard"]:
            self._choice = (state.current_image.level, "discard")
            return Action.DISCARD, {}
        h = self.policy.best(paid, prio, p, age_s=age, store_factor=outlook, score_bin=self.current_bin)
        planner_name = option_name(h.level, h.mode)
        choice, latency, fallback = self._ask(case, planner_name)
        self._account(latency)
        # check again after paying for the call (blocking: the clock has moved by the latency too)
        paid = dataclasses.replace(state, battery_wh=max(0.0, state.battery_wh - self.pending_energy_wh()))
        if self.decider == "planner":                                # control: the planner's choice on the battery it has left
            self._choice = (h.level, h.mode)
            self._log(obs, case, planner_name, planner_name, planner_name, latency, False, False, deferred=False)
            return self.handle_with_policy(obs, paid, p)
        still = [option_name(o["level"], o["mode"]) for o in self.policy.options(paid)]
        infeasible = choice not in still
        if infeasible:
            self.stats_["infeasible_at_execution"] += 1
            h2 = self.policy.best(paid, prio, p, age_s=age + (latency if self.mode == "blocking" else 0.0),
                                  store_factor=outlook, score_bin=self.current_bin)
            level, mode = h2.level, h2.mode
        else:
            level, mode = parse_name(choice)
        self._choice = (level, mode)
        self._log(obs, case, choice, planner_name, option_name(level, mode), latency, fallback, infeasible, deferred=False)
        return self._execute(paid, level, mode)

    # -- non-blocking: store raw, decide while flying, execute later ---------------------------
    def _defer(self, obs: Observation, state: DroneState, p: float, prio: float, age: float) -> tuple[Action, dict[str, Any]] | None:
        ok, after = self.fm.step(state, Action.STORE)
        path = self.lookahead_path(obs, state)
        if not ok or not self.fm.return_ok(after) or not path or self.fm.steps_left(obs) < 6:
            return None
        nxt = path[0]
        d = manhattan(state.position, nxt)
        # the state the choice will most likely be executed in: at the next planned cell, at its coverage prior
        ev = dataclasses.replace(state, position=nxt, battery_wh=max(0.0, state.battery_wh - self.pending_energy_wh() - d * self.fm.move_wh),
                                 bandwidth_mbps=self.prior_bw(obs, nxt), time_s=state.time_s + d * self.move_s)
        age_ev = age + d * self.move_s
        outlook = self.store_outlook(obs, ev)
        case = self.describe(obs, ev, p, self.current_bin, prio, age_ev, outlook, deferred=True)
        if [o["name"] for o in case["options"]] == ["discard"]:
            return None
        h = self.policy.best(ev, prio, p, age_s=age_ev, store_factor=outlook, score_bin=self.current_bin)
        planner_name = option_name(h.level, h.mode)
        choice, latency, fallback = self._ask(case, planner_name)
        self._account(latency)
        ready = max(self.now, self._queue_free_t) + latency         # one call at a time on the onboard module
        self._queue_free_t = ready
        entry = self._log(obs, case, choice, planner_name, "pending", latency, fallback, False, deferred=True)
        self._submit = {"pending": True, "ready_t": ready, "choice": parse_name(choice), "p": p, "bin": self.current_bin,
                        "priority": prio, "capture_t": self.current_capture_t if self.current_capture_t is not None else self.now,
                        "submitted_t": self.now, "cell": tuple(obs.position), "entry": entry}
        self.stats_["deferred"] += 1
        return Action.STORE, {}

    def _stored_feasible(self, obs: Observation, state: DroneState, i: int, level: str | None, mode: str) -> bool:
        st = state
        if mode == "discard":
            return self.fm.step(st, Action.DISCARD, stored_index=i)[0]
        if level is not None and st.stored_images[i].level is None:
            ok, st = self.fm.step(st, Action.COMPRESS, k=level, stored_index=i)
            if not ok or not self.fm.return_ok(st):
                return False
        if mode == "transmit":
            ok, st = self.fm.step(st, Action.TRANSMIT, stored_index=i)
            return bool(ok and self.fm.return_ok(st) and self.fm.steps_left(obs) >= 3)
        return True

    def _exec_step(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]] | None:
        """Next primitive action of the stored-image decision being executed, or None when done."""
        ex = self._exec
        i = next((k for k, t in enumerate(self.tags) if t is ex["tag"]), None)
        if i is None:
            self._exec = None
            return None
        level, mode = ex["level"], ex["mode"]
        if mode == "discard":
            self._exec = None
            return Action.DISCARD, {"stored_index": i}
        if level is not None and self.stored_levels[i] is None:
            return Action.COMPRESS, {"k": level, "stored_index": i}
        self._exec = None
        if mode == "transmit":
            ok, st = self.fm.step(state, Action.TRANSMIT, stored_index=i)
            if ok and self.fm.return_ok(st) and self.fm.steps_left(obs) >= 2:
                return Action.TRANSMIT, {"stored_index": i}
            self.stats_["infeasible_at_execution"] += 1             # the link moved between the two steps: it stays stored
        return None

    def pre_capture(self, obs: Observation, state: DroneState) -> tuple[Action, dict[str, Any]] | None:
        if self.mode != "non_blocking":
            return None
        while True:
            if self._exec is not None:
                step = self._exec_step(obs, state)
                if step is not None:
                    return step
            ready = [(t["ready_t"], k) for k, t in enumerate(self.tags) if t.get("pending") and t["ready_t"] <= self.now + 1e-9]
            if not ready:
                return None
            _, i = min(ready)
            tag = self.tags[i]
            level, mode = tag["choice"]
            infeasible = not self._stored_feasible(obs, state, i, level, mode)
            if infeasible:
                # the planner's choice here and now, for the raw image as if it were in hand
                self.stats_["infeasible_at_execution"] += 1
                raw = state.stored_images[i]
                hyp = dataclasses.replace(state, current_image=Image(size_mb=raw.size_mb, level=None),
                                          stored_images=state.stored_images[:i] + state.stored_images[i + 1:],
                                          storage_free_mb=state.storage_free_mb + raw.size_mb)
                age = max(0.0, self.now - tag["capture_t"])
                h = self.policy.best(hyp, tag["priority"], tag["p"], age_s=age, store_factor=self.store_outlook(obs, hyp), score_bin=tag["bin"])
                level, mode = h.level, h.mode
                if not self._stored_feasible(obs, state, i, level, mode):
                    level, mode = None, "store"                     # nothing else fits: it stays stored as it is
            tag["pending"] = False
            tag["entry"].update(executed=option_name(level, mode), infeasible=infeasible, wait_s=self.now - tag["submitted_t"],
                                executed_bandwidth_mbps=state.bandwidth_mbps, executed_same_cell=tuple(obs.position) == tag["cell"])
            self.stats_["wait_s_sum"] += self.now - tag["submitted_t"]
            self.stats_["executed_same_cell"] += int(tuple(obs.position) == tag["cell"])
            self._exec = {"tag": tag, "level": level, "mode": mode}

    def flush_timely(self, obs: Observation, state: DroneState, nearly_full: bool) -> tuple[Action, dict[str, Any]] | None:
        """The planner's flushing, blind to raw images that still wait for their decision."""
        keep = [i for i, t in enumerate(self.tags) if not t.get("pending")]
        if len(keep) == len(state.stored_images):
            return super().flush_timely(obs, state, nearly_full)
        if not keep:
            return None
        sub = dataclasses.replace(state, stored_images=tuple(state.stored_images[i] for i in keep))
        saved = self.stored_meta
        self.stored_meta = [saved[i] for i in keep]
        try:
            r = super().flush_timely(obs, sub, nearly_full)
        finally:
            self.stored_meta = saved
        if r is None:
            return None
        return r[0], {"stored_index": keep[int(r[1]["stored_index"])]}

    def _record(self, act_kw: tuple[Action, dict[str, Any]]) -> tuple[Action, dict[str, Any]]:
        action, kw = act_kw
        if "stored_index" in kw and action in (Action.COMPRESS, Action.DISCARD):
            i = int(kw["stored_index"])
            if action is Action.DISCARD:
                for lst in (self.stored_levels, self.stored_values, self.stored_meta, self.tags):
                    del lst[i]
            else:
                tag = self.tags[i]
                self.stored_levels[i] = kw["k"]
                self.stored_meta[i]["worth"] = tag["priority"] * tag["p"] * self.tables.recall(kw["k"], tag["bin"])
            return action, kw
        if action is Action.STORE:
            self.tags.append(self._submit or {})
            self._submit = None
        elif action is Action.TRANSMIT and "stored_index" in kw:
            del self.tags[int(kw["stored_index"])]
        return super()._record(act_kw)
