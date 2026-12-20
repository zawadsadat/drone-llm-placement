"""LLMController: an onboard LLM picks every action of the flight.

At each decision point the controller
  1. computes the legal action set with the resource model as a forward model (only actions that
     succeed and that make progress are offered; RETURN_TO_CHARGE is offered only when no
     uncaptured cell can be reached and still returned from),
  2. builds a prompt: state (battery, return cost, storage, bandwidth now and the coverage prior of
     nearby cells, onboard score and calibrated P(defect) if analysed, region priorities, active
     operator rules verbatim, the compression table, the deadline, the late value, the mission clock,
     the age of the image in hand, its recall per level for its score bin, the ages of the stored
     images, the last actions), three examples of the handling decision, and the legal actions,
  3. asks the LLM for JSON {"reason", "action", "args"} with the action enum restricted to the legal
     actions (guided decoding), and repairs out-of-set arguments,
  4. applies the hard guard: if the chosen action breaks the return rule (battery after it must
     cover the flight home plus the margin) it is replaced by RETURN_TO_CHARGE and the override is
     logged.
config llm_controller.charge: free (a call costs no time and no energy) or charged (hover plus
inference power for the charged latency, and the mission clock advances). The charged latency is
llm.fixed_latency_s["controller"] with llm.charged_latency = fixed, else the measured one.
Calls are cached by prompt hash (controllers/llm_client.py). The LLM never sees ground truth, the
score file, or a rule's structured effect."""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

from controllers.common import SweepController
from controllers.llm_client import LLMClient, fixed_latency
from sim.env import Observation
from sim.resources import Action, DroneState, manhattan

SYSTEM = """You are the onboard decision module of a building-inspection drone on a {n}x{n} grid.
Row 0 is the south edge and the base is at (0, 0); higher rows are further north.
Goal: deliver images of defects to the backend. Value = cell priority x chance of a defect x backend recall of the delivered image. Operator rules change which cells matter: follow them.
An image is delivered if you TRANSMIT it, or STORE it and later land at base. Stored images are lost if you never land.
Facts:
- After CAPTURE, ANALYZE_ONBOARD gives p_defect for the image. Analyse before deciding.
- An image can be compressed once. Smaller levels are cheaper to send or store but the backend misses more.
- TRANSMIT needs bandwidth > 0 and costs hover time (shown). With zero bandwidth, STORE instead.
- High p_defect: keep recall high (near_lossless or knee). Low p_defect: use minimal, which is nearly free to store, or DISCARD.
- Storage is limited. If it is nearly full, compress harder or transmit stored images when bandwidth is good.
- Timeliness: an image counts in full only if it reaches the backend within the deadline after its capture; later it counts for the late value. Landing usually comes too late for images captured early.
- A stored image can be uploaded later in flight (TRANSMIT with stored_index) from a cell with good bandwidth. Do this before its deadline passes.
- The recall shown for the image in hand is the recall for this image, given how confident the onboard detector was.
- You must keep battery_wh >= return_cost_wh + margin_wh. An action that breaks this is replaced by a forced return.
- RETURN_TO_CHARGE ends the mission. It is only offered when no uncaptured cell can be reached safely any more.
- When there is no image in hand: CAPTURE if this cell is uncaptured and worth it, otherwise MOVE to the most valuable uncaptured cell (rules first, then priority, then distance).
Answer with one JSON object: {{"reason": "<one short sentence>", "action": "<one legal action>", "args": {{...}}}}. Choose only from the legal actions listed."""

FEW_SHOT = """Examples of the handling decision:
Example 1. image in hand: 3.42 MB, uncompressed, analysed, p_defect 0.97; bandwidth_now 1.6 Mbps; storage_free 40 MB.
{"reason": "Likely defect: knee keeps recall at 0.958 and is ten times smaller to send.", "action": "COMPRESS", "args": {"k": "knee"}}
Example 2. image in hand: 0.34 MB, compressed knee, p_defect 0.97; bandwidth_now 1.4 Mbps (TRANSMIT takes 1.9 s).
{"reason": "Bandwidth is available and the image is small, so send it now.", "action": "TRANSMIT", "args": {}}
Example 3. image in hand: 3.42 MB, uncompressed, analysed, p_defect 0.01; bandwidth_now 0.0 Mbps; storage_free 3 MB.
{"reason": "Almost certainly clean: minimal costs 0.02 MB to keep, just in case.", "action": "COMPRESS", "args": {"k": "minimal"}}"""

CELL_RE = re.compile(r"\((\d+)\s*,\s*(\d+)\)")
NORTH_ROW = 7


class LLMController(SweepController):
    analyze = True

    def __init__(self, seed: int, config: dict[str, Any], env: Any = None, client: Any = None, **kw: Any) -> None:
        l = config.get("llm", {})
        self.charge = str((config.get("llm_controller") or {}).get("charge", "free"))
        if self.charge not in ("free", "charged"):
            raise ValueError("llm_controller.charge is free | charged")
        self.power_w = float(l.get("power_w", 15.0))
        self.max_tokens = int(l.get("max_tokens", 120))
        self.temperature = float(l.get("temperature", 0.0))
        self.history_n = int(l.get("history", 5))
        self.n_cand = int(l.get("n_candidates", 4))
        self.client = client if client is not None else LLMClient.from_config(config)
        super().__init__(seed, config, env, **kw)
        self.levels = list(config["compression"]["levels"])
        self.system = SYSTEM.format(n=self.n)
        self.schema_mode = "anyof"
        self.hover_w = float(config["energy"]["hover_power_w"])
        self.fixed_s = fixed_latency(config, "controller")

    def reset(self) -> None:
        super().reset()
        self.pending_compute: tuple[float, float] | None = None
        self.stats_ = {"llm_calls": 0, "llm_cache_hits": 0, "llm_latency_s": 0.0, "llm_energy_wh": 0.0,
                       "overrides": 0, "arg_repairs": 0, "llm_fallbacks": 0, "llm_tokens_in": 0, "llm_tokens_out": 0,
                       "voluntary_return": 0, "cells_affordable_at_return": 0}
        self.decisions: list[dict[str, Any]] = []

    # -- legal actions from the forward model ------------------------------------------------
    def move_candidates(self, obs: Observation) -> list[tuple[int, int]]:
        pos = obs.position
        free = [(r, c) for r in range(self.n) for c in range(self.n) if (r, c) not in self.captured and (r, c) != pos]
        free.sort(key=lambda c: (manhattan(pos, c), c))
        picks = free[: self.n_cand]
        for region in sorted({x for row in obs.region_map for x in row}):      # nearest of each region
            picks += [c for c in free if obs.region_map[c[0]][c[1]] == region][:1]
        picks += [c for c in free if c[0] >= NORTH_ROW][:1]                     # nearest northern cell
        for rule in obs.active_rules:                                           # cells named by a rule
            picks += [(int(a), int(b)) for a, b in CELL_RE.findall(rule["text"])
                      if (int(a), int(b)) in free]
        out: list[tuple[int, int]] = []
        for c in picks:
            if c not in out:
                out.append(c)
        return out

    def legal(self, obs: Observation, state: DroneState) -> dict[str, Any]:
        """{action name: info}. Only actions the resource model accepts and that make progress."""
        L: dict[str, Any] = {}
        if obs.has_current_image:
            if obs.onboard_score is None and self.fm.step(state, Action.ANALYZE_ONBOARD)[0]:
                L["ANALYZE_ONBOARD"] = {}
            if state.current_image.level is None:
                ks = [k for k in self.levels if self.fm.step(state, Action.COMPRESS, k=k)[0]]
                if ks:
                    L["COMPRESS"] = {"k": ks}
            if state.bandwidth_mbps > 0 and self.fm.step(state, Action.TRANSMIT)[0]:
                L["TRANSMIT"] = {"seconds": self.fm.transmit_time_s(state.current_image.size_mb, state.bandwidth_mbps)}
            if self.fm.step(state, Action.STORE)[0]:
                L["STORE"] = {}
            L["DISCARD"] = {}
            return L
        if obs.position not in self.captured and self.fm.step(state, Action.CAPTURE)[0]:
            L["CAPTURE"] = {}
        cands = [c for c in self.move_candidates(obs) if self.fm.step(state, Action.MOVE, to=c)[0]]
        if cands:
            L["MOVE"] = {"to": cands}
        safe_move = any(self.fm.return_ok(self.fm.step(state, Action.MOVE, to=c)[1]) for c in cands)
        if state.stored_images and state.bandwidth_mbps > 0:
            i = max(range(len(state.stored_images)), key=lambda j: self.stored_values[j])
            if self.fm.step(state, Action.TRANSMIT, stored_index=i)[0]:
                L["TRANSMIT"] = {"stored_index": i,
                                 "seconds": self.fm.transmit_time_s(state.stored_images[i].size_mb, state.bandwidth_mbps)}
        if not safe_move or not L:                # offered only when no uncaptured cell can be reached and still returned from
            L["RETURN_TO_CHARGE"] = {}
        return L

    # -- prompt -------------------------------------------------------------------------------
    def describe_state(self, obs: Observation, state: DroneState, legal: dict[str, Any]) -> str:
        fm, t = self.fm, self.tables
        ret = fm.return_cost_wh(obs.position)
        lines = [
            f"step {obs.step}; position {obs.position}, region {obs.region_of_current_cell} "
            f"(base priority {obs.region_priorities[obs.region_of_current_cell]:g}); this cell is "
            f"{'already captured' if obs.position in self.captured else 'uncaptured'}",
            f"battery_wh {obs.battery_wh:.2f}; return_cost_wh {ret:.2f}; margin_wh {fm.margin_wh:.2f}; "
            f"spare_wh {obs.battery_wh - ret - fm.margin_wh:.2f}",
            f"storage_free_mb {obs.storage_free_mb:.2f} of {self.cfg['storage']['capacity_mb']:g}; "
            f"stored_images {len(obs.stored_image_summaries)}",
            f"bandwidth_now_mbps {obs.bandwidth_mbps:.2f}",
            f"uncaptured cells remaining: {self.n * self.n - len(self.captured)} of {self.n * self.n}; "
            f"spare battery is enough for about {self._cells_affordable(obs)} more cells",
        ]
        if obs.has_current_image:
            lvl = state.current_image.level or "uncompressed"
            if obs.onboard_score is None:
                a = "NOT analysed yet (p_defect unknown; ANALYZE_ONBOARD is nearly free)"
            else:
                a = f"analysed, onboard_score {obs.onboard_score:.2f}, p_defect {t.p_defect(obs.onboard_score):.2f}"
            lines.append(f"image in hand: {obs.current_image_size_mb:.2f} MB, {lvl}, {a}")
        else:
            lines.append("image in hand: none")
        lines.append("region priorities: " + ", ".join(f"{k} {v:g}" for k, v in obs.region_priorities.items()))
        if obs.active_rules:
            lines.append("operator rules in force:")
            lines += [f'- "{r["text"]}"' for r in obs.active_rules]
        else:
            lines.append("operator rules in force: none")
        lines.append("compression table (size MB, backend recall): " + "; ".join(
            f"{'original' if k is None else k} {fm.full_mb * t.size_ratio(k):.2f}/{t.recall(k):.3f}"
            for k in [None] + self.levels))
        if "MOVE" in legal:
            lines.append("uncaptured cells you can MOVE to (cell, region, coverage prior Mbps, distance in cells):")
            for c in legal["MOVE"]["to"]:
                north = ", north" if c[0] >= NORTH_ROW else ""
                lines.append(f'- "{c[0]},{c[1]}": {obs.region_map[c[0]][c[1]]}{north}, '
                             f"{obs.bandwidth_prior_map[c[0]][c[1]]:.1f} Mbps, {manhattan(obs.position, c)} cells")
        tl = self.tl
        lines.append(f"deadline {tl.deadline_s:g} s after capture; late value {tl.late_value:g}; mission clock {self.now:.0f} s")
        if obs.has_current_image:
            lines.append(f"image in hand: age {self.image_age():.0f} s")
            if obs.onboard_score is not None:
                b = t.score_bin(t.p_defect(obs.onboard_score))
                lines.append("recall for this image by level: " + "; ".join(
                    f"{'original' if k is None else k} {t.recall(k, b):.2f}" for k in [None] + self.levels))
        if self.stored_meta:
            ages = [max(0.0, self.now - m["capture_t"]) for m in self.stored_meta]
            lines.append(f"stored images: {len(ages)}; oldest age {max(ages):.0f} s; newest age {min(ages):.0f} s")
        hist = obs.action_history[-self.history_n:]
        lines.append("last actions: " + ("; ".join(
            f"{h['action']}{'' if not h['kwargs'] else ' ' + json.dumps(h['kwargs'])}{'' if h['ok'] else ' (failed)'}"
            for h in hist) if hist else "none"))
        lines.append("legal actions:")
        for name, info in legal.items():
            if name == "COMPRESS":
                lines.append(f"- COMPRESS, args k one of {info['k']}")
            elif name == "MOVE":
                lines.append('- MOVE, args to = "row,col" of one cell listed above')
            elif name == "TRANSMIT":
                what = "the image in hand" if obs.has_current_image else f"stored image {info['stored_index']} (args stored_index)"
                lines.append(f"- TRANSMIT {what}; takes {info['seconds']:.1f} s of hover")
            elif name == "RETURN_TO_CHARGE":
                left = self.n * self.n - len(self.captured)
                lines.append(f"- RETURN_TO_CHARGE (ends the mission now; {left} cells would stay uninspected)")
            else:
                lines.append(f"- {name}")
        return "\n".join(lines)

    def _cells_affordable(self, obs: Observation) -> int:
        """How many more cells the spare battery covers at the planner's per-cell energy."""
        spare = obs.battery_wh - self.fm.return_cost_wh(obs.position) - self.fm.margin_wh
        return max(0, int(spare / self.policy.opp.cell_energy_wh))

    @staticmethod
    def legal_names(schema: dict[str, Any]) -> list[str]:
        """Action names a schema allows (works for both schema forms)."""
        if "anyOf" in schema:
            return [b["properties"]["action"]["enum"][0] for b in schema["anyOf"]]
        return list(schema["properties"]["action"]["enum"])

    def schema(self, legal: dict[str, Any]) -> dict[str, Any]:
        """One branch per legal action, each with exactly its own required, enumerated args."""
        if self.schema_mode == "flat":
            return self.flat_schema(legal)
        reason = {"type": "string", "maxLength": 160}
        branches = []
        for name, info in legal.items():
            props: dict[str, Any] = {}
            if name == "COMPRESS":
                props["k"] = {"type": "string", "enum": info["k"]}
            elif name == "MOVE":
                props["to"] = {"type": "string", "enum": [f"{c[0]},{c[1]}" for c in info["to"]]}
            elif name == "TRANSMIT" and "stored_index" in info:
                props["stored_index"] = {"type": "integer", "enum": [info["stored_index"]]}
            args = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
            branches.append({"type": "object",
                             "properties": {"reason": reason, "action": {"type": "string", "enum": [name]}, "args": args},
                             "required": ["reason", "action", "args"], "additionalProperties": False})
        return {"anyOf": branches}

    def flat_schema(self, legal: dict[str, Any]) -> dict[str, Any]:
        """Used when the server rejects anyOf: one object, action enum, optional args."""
        args: dict[str, Any] = {}
        if "COMPRESS" in legal:
            args["k"] = {"type": "string", "enum": legal["COMPRESS"]["k"]}
        if "MOVE" in legal:
            args["to"] = {"type": "string", "enum": [f"{c[0]},{c[1]}" for c in legal["MOVE"]["to"]]}
        if "TRANSMIT" in legal and "stored_index" in legal["TRANSMIT"]:
            args["stored_index"] = {"type": "integer", "enum": [legal["TRANSMIT"]["stored_index"]]}
        return {"type": "object",
                "properties": {"reason": {"type": "string", "maxLength": 160},
                               "action": {"type": "string", "enum": list(legal)},
                               "args": {"type": "object", "properties": args, "additionalProperties": False}},
                "required": ["reason", "action", "args"], "additionalProperties": False}

    def messages(self, obs: Observation, state: DroneState, legal: dict[str, Any]) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": FEW_SHOT + "\n\nCurrent state:\n" + self.describe_state(obs, state, legal)
                 + "\n\nChoose the single best legal action."}]

    # -- decision -----------------------------------------------------------------------------
    def _complete_args(self, name: str, args: dict[str, Any], legal: dict[str, Any], obs: Observation) -> tuple[dict, bool]:
        """Fill or repair arguments so the action is one of the legal ones. Returns (kwargs, repaired)."""
        info = legal[name]
        if name == "COMPRESS":
            k = args.get("k")
            if k in info["k"]:
                return {"k": k}, False
            return {"k": "knee" if "knee" in info["k"] else info["k"][0]}, True
        if name == "MOVE":
            to = args.get("to")
            cands = info["to"]
            want = None
            try:
                if isinstance(to, str):
                    a, b = to.replace("(", "").replace(")", "").split(",")
                    want = (int(a), int(b))
                elif isinstance(to, (list, tuple)) and len(to) == 2:
                    want = (int(to[0]), int(to[1]))
            except (ValueError, TypeError):
                want = None
            if want in cands:
                return {"to": want}, False
            if want is not None:
                return {"to": min(cands, key=lambda c: (manhattan(want, c), c))}, True
            return {"to": cands[0]}, True
        if name == "TRANSMIT" and "stored_index" in info:
            return {"stored_index": info["stored_index"]}, args.get("stored_index") != info["stored_index"]
        return {}, False

    def act(self, obs: Observation) -> tuple[Action, dict[str, Any]]:
        self._sync(obs)
        state = self.state(obs)
        legal = self.legal(obs, state)
        if list(legal) == ["RETURN_TO_CHARGE"]:
            return Action.RETURN_TO_CHARGE, {}

        msgs, schema = self.messages(obs, state, legal), self.schema(legal)
        name, args, reason, latency, cached, fallback = None, {}, "", 0.0, False, False
        try:
            try:
                resp = self.client.chat(msgs, schema, self.max_tokens, self.temperature)
            except Exception as e:  # noqa: BLE001
                if self.schema_mode == "anyof" and getattr(e, "code", None) in (400, 422):
                    self.schema_mode = "flat"                 # server cannot compile anyOf: use the flat form
                    schema = self.schema(legal)
                    resp = self.client.chat(msgs, schema, self.max_tokens, self.temperature)
                else:
                    raise
            latency, cached = float(resp["latency_s"]), bool(resp.get("cached"))
            obj = json.loads(resp["text"])
            name, args, reason = obj.get("action"), obj.get("args") or {}, str(obj.get("reason", ""))
            self.stats_["llm_tokens_in"] += int(resp.get("tokens_in") or 0)
            self.stats_["llm_tokens_out"] += int(resp.get("tokens_out") or 0)
        except Exception as e:  # noqa: BLE001 - server error or unparseable output
            reason, fallback = f"LLM call failed: {type(e).__name__}: {e}"[:160], True
        if name not in legal:
            fallback = True
            name = next(a for a in ("ANALYZE_ONBOARD", "CAPTURE", "STORE", "MOVE", "DISCARD", "RETURN_TO_CHARGE") if a in legal)
        kw, repaired = self._complete_args(name, args if isinstance(args, dict) else {}, legal, obs)

        # account for this call
        energy = self.power_w * latency / 3600.0
        self.pending_compute = (latency, self.power_w)
        self.stats_["llm_calls"] += 1
        self.stats_["llm_cache_hits"] += int(cached)
        self.stats_["llm_latency_s"] += latency
        self.stats_["llm_energy_wh"] += energy
        self.stats_["arg_repairs"] += int(repaired)
        self.stats_["llm_fallbacks"] += int(fallback)

        # hard guard: the return rule, evaluated after the inference energy of this call at its measured latency
        action = Action[name]
        override = False
        if action is not Action.RETURN_TO_CHARGE:
            paid = dataclasses.replace(state, battery_wh=max(0.0, state.battery_wh - energy))
            ok, after = self.fm.step(paid, action, **kw)
            if not ok or not self.fm.return_ok(after):
                override = True
                self.stats_["overrides"] += 1
                action, kw = Action.RETURN_TO_CHARGE, {}

        p = self.tables.p_defect(obs.onboard_score) if obs.onboard_score is not None else None
        self.decisions.append({"step": obs.step, "position": list(obs.position), "legal": list(legal),
                               "chosen": name, "args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}
                               if not override else {}, "executed": action.name, "reason": reason, "override": override,
                               "repaired": repaired, "fallback": fallback, "p_defect": p, "latency_s": latency,
                               "cached": cached, "n_rules": len(obs.active_rules)})
        if action is Action.CAPTURE:
            self.captured.add(obs.position)
        if action is Action.RETURN_TO_CHARGE:
            # does the LLM end the mission itself, and how many more cells does the spare battery cover?
            self.stats_["voluntary_return"] = int(not override)
            self.stats_["cells_affordable_at_return"] = self._cells_affordable(obs)
        if p is not None:
            self.current_p = p
        return self._record((action, kw))

    # -- hooks for the runner -----------------------------------------------------------------
    def pop_compute(self) -> tuple[float, float] | None:
        """(seconds, watts) the runner charges to the battery and the clock for the last call, or None."""
        c, self.pending_compute = self.pending_compute, None
        if c is None or self.charge == "free":
            return None                                   # free: the call costs no time and no energy
        lat = c[0] if self.fixed_s is None else self.fixed_s
        self.stats_["llm_hover_wh"] = self.stats_.get("llm_hover_wh", 0.0) + self.hover_w * lat / 3600.0
        self.stats_["llm_charged_s"] = self.stats_.get("llm_charged_s", 0.0) + lat
        return lat, self.power_w + self.hover_w           # charged: hover + inference, the clock advances

    def stats(self) -> dict[str, Any]:
        s = dict(self.stats_)
        s["llm_schema_mode"] = self.schema_mode
        s["llm_mean_latency_s"] = s["llm_latency_s"] / s["llm_calls"] if s["llm_calls"] else 0.0
        s["controller"] = {"charge": self.charge, "charged_latency": "measured" if self.fixed_s is None else "fixed"}
        if self.charge == "free":
            s["llm_energy_wh"] = 0.0                      # nothing is charged; the latency is still recorded
        elif self.fixed_s is None:
            s["llm_energy_wh"] = s["llm_energy_wh"] + s.get("llm_hover_wh", 0.0)
        else:                                             # fixed: charged seconds x (inference + hover power)
            s["llm_measured_latency_s"] = s["llm_latency_s"]
            s["llm_latency_s"] = s.get("llm_charged_s", 0.0)
            s["llm_mean_latency_s"] = s["llm_latency_s"] / s["llm_calls"] if s["llm_calls"] else 0.0
            s["llm_energy_wh"] = s["llm_latency_s"] * (self.power_w + self.hover_w) / 3600.0
        return s
