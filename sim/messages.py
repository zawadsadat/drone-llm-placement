"""The environment of the message study: a building with nine fixed zones and one operator message.

The building is the same in every mission (three rows of three zones, south to north and west to east), so a
message's own zone and cell are its target; seeds vary the defects, the images and the link.

A message carries up to two parts (its situation: what the operator knows). The situation defines the mission's
true priorities from the start; the message only tells the drone. It becomes ready at ``t_arrive`` of the expected
flight time and is delivered by its origin:
  site  typed on a handheld at the building: visible at the first decision point at or after the ready time;
  base  typed at the base station: sent at the first decision point at or after the ready time at which the
        measured rate of the drone's cell is above zero, takes 2 KB / that rate, and is visible at the first
        decision point at or after its arrival.
information "on" makes the building agree with the message: a "report" part turns each cell of its zone into a
defect cell when the uniform draw that generated the building is below 3 x the defect rate; a "cell_alert" part
turns its cell into a defect cell. Such a cell gets a positive image the building does not use yet, drawn from a
random stream of its own; nothing else in the building changes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sim.env import REGIONS, InspectionEnv
from sim.rules import Rule

# rows south -> north, columns west -> east
ZONE_TYPES = (("hvac", "roof", "facade"), ("facade", "facade", "roof"), ("facade", "hvac", "facade"))
NS, EW = ("south", "mid", "north"), ("west", "center", "east")
ZONES = [f"{NS[i]}-{EW[j]} {ZONE_TYPES[i][j]}" for i in range(3) for j in range(3)]
BOUNDS = (0, 3, 7, 10)                                       # the 3 x 3 zones on the 10 x 10 grid
TEXT_MBIT = 2048 * 8 / 1e6                                   # assumed: 2 KB per message and per answer, in Mbit
REPORT_RATE_FACTOR = 3.0
STREAM = 7                                                   # random stream of the added positive images


def zone_of_cell(cell) -> str:
    r, c = int(cell[0]), int(cell[1])
    i = max(k for k in range(3) if BOUNDS[k] <= r)
    j = max(k for k in range(3) if BOUNDS[k] <= c)
    return ZONES[3 * i + j]


class MessageEnv(InspectionEnv):
    def __init__(self, seed: int, config: dict[str, Any], message: dict[str, Any], effect: dict[str, Any], t_arrive: float = 0.25,
                 information: str = "off", origin: str = "site", base_delay_s: float = 0.0) -> None:
        """``message``: a dict of scripts.messages_common.messages; ``effect``: the effect of its situation."""
        if origin not in ("base", "site"):
            raise ValueError(f"origin must be base or site, got {origin!r}")
        if information not in ("off", "on"):
            raise ValueError(f"information must be off or on, got {information!r}")
        self._message, self._information = message, information
        self._origin, self._base_delay = origin, float(base_delay_s)
        self.delivery: dict[str, Any] = {}
        self.info: dict[str, Any] = {}
        super().__init__(seed, config)
        m = message
        meta = {"kinds": m["kinds"], "parts": [{**p, "cell": list(p["cell"]) if p["cell"] else None} for p in m["parts"]],
                "situation": m["situation"], "message_key": m["message_key"], "message_id": m["id"], "writer": m["writer"]}
        self._static_rules = [Rule(text=m["text"], t_arrive=float(t_arrive), effect=effect, meta=meta)]
        self.reset()

    def _build_map(self) -> None:
        super()._build_map()
        type_priority = {k: float(v) for k, v in self.config["env"]["regions"]["priorities"].items()}
        n, k = self.n, 3
        bounds = np.round(np.linspace(0, n, k + 1)).astype(int)
        rm = np.empty((n, n), dtype=object)
        prio: dict[str, float] = {}
        for i in range(k):
            for j in range(k):
                name = f"{NS[i]}-{EW[j]} {ZONE_TYPES[i][j]}"
                rm[bounds[i]:bounds[i + 1], bounds[j]:bounds[j + 1]] = name
                prio[name] = type_priority[ZONE_TYPES[i][j]]
        self.region_map, self.region_priorities = rm, prio
        self.info = {"defects_generated": int(self.defect_map.sum()), "cells_made_defect": []}
        if self._information == "off":
            return
        # the uniform draws that generated the defect map (sim/env.py: stream [seed, 0], second draw)
        rng0 = np.random.default_rng([self.seed, 0])
        w = np.array([self.region_fractions[r] for r in REGIONS], dtype=float)
        rng0.choice(len(REGIONS), size=(n, n), p=w / w.sum())
        u = rng0.random((n, n))
        assert bool(((u < self.defect_rate) == self.defect_map).all()), "the defect draws are not reproduced"
        new: list[tuple[int, int]] = []
        for p in self._message["parts"]:
            if p["kind"] == "report":
                rate = min(1.0, REPORT_RATE_FACTOR * self.defect_rate)
                new += [(r, c) for r in range(n) for c in range(n)
                        if str(self.region_map[r, c]) == p["zone"] and u[r, c] < rate and not self.defect_map[r, c] and (r, c) not in new]
            elif p["kind"] == "cell_alert":
                cell = (int(p["cell"][0]), int(p["cell"][1]))
                if not self.defect_map[cell] and cell not in new:
                    new.append(cell)
        if new:
            used = {self.image_ids[(r, c)] for r in range(n) for c in range(n) if self.defect_map[r, c]}
            free = [str(x) for x in self.table.positives if str(x) not in used]
            if len(free) < len(new):
                raise ValueError(f"{len(new)} added defect cells but only {len(free)} unused positive images")
            pick = np.random.default_rng([self.seed, STREAM]).choice(np.array(free, dtype=object), size=len(new), replace=False)
            for cell, img in zip(new, (str(x) for x in pick)):
                del self.cell_of_image[self.image_ids[cell]]
                self.image_ids[cell] = img
                self.cell_of_image[img] = cell
                self.defect_map[cell] = True
            assert len(self.cell_of_image) == n * n and len(self.image_ids) == n * n
        self.info["cells_made_defect"] = [list(c) for c in new]

    def reset(self):
        self.delivery = {"ready_s": None, "sent_at_s": None, "rate_mbps": None, "arrives_at_s": None, "visible_at_s": None, "visible_at_step": None}
        for r in getattr(self, "_static_rules", None) or []:   # a fresh episode: forget the last arrival
            for k in ("arrived_at_s", "arrived_at_step", "zone_captured_at_arrival", "cells_captured_at_arrival"):
                (r.meta or {}).pop(k, None)
        return super().reset()

    def _active_rules(self):
        return tuple(r.as_obs() for r in self.rules if self.delivery.get("visible_at_s") is not None)

    def _deliver_messages(self, final: bool = False) -> None:
        if not self.rules:
            return
        d, rule = self.delivery, self.rules[0]
        meta = rule.meta
        if d.get("visible_at_s") is not None:
            return
        if final:
            meta["arrived_at_s"], meta["arrived_at_step"] = None, None      # the episode ended before the message arrived
            return
        s = self._state
        t, bw = s.time_s, float(s.bandwidth_mbps)
        ready = rule.t_arrive * self.expected_flight_time_s + self._base_delay
        d["ready_s"] = ready
        visible = False
        if self._origin == "site":
            visible = t + 1e-9 >= ready
        else:
            if d["sent_at_s"] is None and t + 1e-9 >= ready and bw > 0:
                d["sent_at_s"], d["rate_mbps"], d["arrives_at_s"] = t, bw, t + TEXT_MBIT / bw
            elif d["sent_at_s"] is not None and t + 1e-9 >= d["arrives_at_s"]:
                visible = True
        if visible:
            d["visible_at_s"], d["visible_at_step"] = t, self._step
            meta["arrived_at_s"], meta["arrived_at_step"] = t, self._step
            share = {}
            for p in self._message["parts"]:
                if p["zone"]:
                    zone = [(r, c) for r in range(self.n) for c in range(self.n) if str(self.region_map[r, c]) == p["zone"]]
                    share[p["zone"]] = sum(1 for c in zone if c in self._captured) / len(zone)
            meta["zone_captured_at_arrival"] = share
            meta["cells_captured_at_arrival"] = {f"{p['cell'][0]},{p['cell'][1]}": tuple(p["cell"]) in self._captured for p in self._message["parts"] if p["cell"]}
