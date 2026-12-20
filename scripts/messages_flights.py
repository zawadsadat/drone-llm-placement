#!/usr/bin/env python
"""Message study: every system's reading of every message, and the flights of both grids.

    python scripts/messages_flights.py readings --set test     readings of every system -> RESULTS/messages/readings/<set>.json
    python scripts/messages_flights.py fly --task N            one task: one design block, one seed set, 12 messages
    python scripts/messages_flights.py missing                 tasks whose flights are not all written
    python scripts/messages_flights.py tasks                   number of tasks

Systems of the main grid (normal link, message typed at the base, a model reads on the drone), in the four cells
battery normal | low x information off | on:
  ignored        the message changes nothing
  perfect        the reading is the message's situation (what the operator knows)
  message_key    the reading is the message key (what the text says)
  keyword        the keyword parser; "unsure" changes nothing
  llm:<model>    the model's reading, charged its latency on the drone
  backup:<model> the keyword parser, and the model's reading when the backup trigger fires
Systems of the placement grid (low battery, information on; link good | normal | poor x origin base | site):
  ignored, perfect, keyword, and for the messages on which the backup trigger fires
  ask:<s>            the operator answers with the message key after <s> seconds, over the path the message came by
  onboard:g2b[:x5]   Granite 2B on the drone (five times its latency with :x5)
  ground:<model>     the model at the base station: a base message is read before it is sent; for a site message
                     the text goes up over the link, is read, and the reading comes down over the link
Readings of the models are the first of the three stored runs (scripts/messages_read.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from controllers import keyword_parser  # noqa: E402
from controllers.message_controller import MessageController  # noqa: E402
from controllers.message_reading import effect_of, reading_of  # noqa: E402
from scripts.messages_common import MODEL_NAME, MODELS, OUT, ZONES, messages, settings  # noqa: E402
from sim.messages import MessageEnv  # noqa: E402
from sim.resources import load_config  # noqa: E402
from sim.scoring import score_episode, timeliness_params  # noqa: E402

MAIN_SYSTEMS = ("ignored", "perfect", "message_key", "keyword", "llm:g2b", "llm:l3b", "llm:g8b", "backup:g2b", "backup:l3b", "backup:g8b")
PLACE_SYSTEMS = ("ignored", "perfect", "keyword", "ask:30", "ask:10", "ask:90", "onboard:g2b", "onboard:g2b:x5", "ground:g2b", "ground:g8b")
MAIN_CELLS = tuple({"grid": "main", "battery": b, "information": i, "link": "normal", "origin": "base"} for b in ("normal", "low") for i in ("off", "on"))
PLACE_CELLS = tuple({"grid": "placement", "battery": "low", "information": "on", "link": l, "origin": o} for l in ("good", "normal", "poor") for o in ("base", "site"))
SEEDSETS = ((0, 29), (200, 229))
CHUNK = 12
LOW_WH = 20.0                                                # the low battery
T_ARRIVE = 0.25                                              # the message is ready at 25% of the expected flight time


def cell_name(c: dict) -> str:
    if c["grid"] == "main":
        return f"main/battery_{c['battery']}__information_{c['information']}"
    return f"placement/link_{c['link']}__origin_{c['origin']}"


def blocks() -> list[tuple[dict, str]]:
    return [(c, s) for c in MAIN_CELLS for s in MAIN_SYSTEMS] + [(c, s) for c in PLACE_CELLS for s in PLACE_SYSTEMS]


def n_tasks(n_msgs: int) -> int:
    return len(blocks()) * len(SEEDSETS) * ((n_msgs + CHUNK - 1) // CHUNK)


def sysdir(s: str) -> str:
    return s.replace(":", "_")


# ---------------------------------------------------------------- readings
def readings(which: str) -> dict:
    ms = messages(which)
    zones = list(ZONES)
    R: dict = {"keyword": {}, "answers": {"keyword": {}}, "trigger": {}, "llm_runs": {}}
    for m in ms:
        ans = keyword_parser.parse(m["text"], zones)
        R["answers"]["keyword"][m["id"]] = ans
        R["keyword"][m["id"]] = reading_of(ans, zones)
        R["trigger"][m["id"]] = keyword_parser.backup_needed(R["keyword"][m["id"]], m["text"], zones)
    for model in MODELS:
        runs = []
        for run in (1, 2, 3):
            f = OUT / "llm" / which / f"{MODEL_NAME[model]}_r{run}.json"
            if not f.is_file():
                break
            d = json.loads(f.read_text())
            runs.append({r["id"]: reading_of(r["answers"] if r["answers"] else [None], zones) for r in d["rows"]})
            if run == 1:
                R["answers"][f"llm:{model}"] = {r["id"]: r["answers"] for r in d["rows"]}
        if not runs:
            continue                                             # this model has not read the messages yet
        R[f"llm:{model}"] = runs[0]
        R["llm_runs"][model] = runs
        R[f"backup:{model}"] = {i: (R[f"llm:{model}"][i] if R["trigger"][i] else R["keyword"][i]) for i in R["keyword"]}
    R["settings"] = settings()
    out = OUT / "readings" / f"{which}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, default=list))
    print(f"readings of {len(ms)} {which} messages -> {out}")
    return R


# ---------------------------------------------------------------- plans
def plan_for(system: str, m: dict[str, Any], R: dict[str, Any], origin: str) -> dict[str, Any]:
    """The reading plan of one flight (controllers/message_controller.py), from the stored readings R."""
    i = m["id"]
    lat = R["settings"]["latency_s"]
    p: dict[str, Any] = {"initial": [], "final": None, "charge_s": 0.0, "legs": None, "base_delay_s": 0.0, "llm_called": False}
    if system == "ignored":
        return p
    if system in ("perfect", "message_key"):
        p["initial"] = list(m["situation"] if system == "perfect" else m["message_key"])
        return p
    if system == "keyword":
        p["initial"] = list(R["keyword"][i])
        return p
    kind, _, rest = system.partition(":")
    if kind == "llm":                                               # the model alone, on the drone
        p.update(initial=list(R[f"llm:{rest}"][i]), charge_s=lat[rest], llm_called=True)
        return p
    if kind in ("backup", "onboard"):                               # keyword parser, then the model on the drone
        model, _, x = rest.partition(":")
        scale = float(x[1:]) if x.startswith("x") else 1.0
        if R["trigger"][i]:
            p.update(initial=list(R[f"llm:{model}"][i]), charge_s=lat[model] * scale, llm_called=True)
        else:
            p["initial"] = list(R["keyword"][i])
        return p
    if kind == "ask":
        reply = float(rest)
        p["initial"] = list(R["keyword"][i])
        if R["trigger"][i]:
            p.update(final=list(m["message_key"]), legs=[["link", reply], ["link", 0.0]] if origin == "base" else [["local", reply], ["local", 0.0]])
        return p
    if kind == "ground":
        model = rest
        if not R["trigger"][i]:
            p["initial"] = list(R["keyword"][i])
        elif origin == "base":
            p.update(initial=list(R[f"llm:{model}"][i]), base_delay_s=lat[model], llm_called=True)
        else:
            p.update(initial=list(R["keyword"][i]), final=list(R[f"llm:{model}"][i]), legs=[["link", lat[model]], ["link", 0.0]], llm_called=True)
        return p
    raise ValueError(f"unknown system {system!r}")


# ---------------------------------------------------------------- one flight
def config_for(link: str, battery: str) -> dict[str, Any]:
    cfg = load_config(REPO / "configs" / "scenarios" / f"{link}.yaml")
    if battery == "low":
        cfg["battery"]["initial_wh"] = LOW_WH
    return cfg


def run_one(system: str, m: dict, seed: int, battery: str, information: str, link: str, origin: str, plan: dict[str, Any],
            t_arrive: float = T_ARRIVE) -> dict:
    config = config_for(link, battery)
    env = MessageEnv(seed, config, m, effect_of(m["situation"]), t_arrive, information, origin, plan.get("base_delay_s", 0.0))
    controller = MessageController(seed, config, env=env, plan=plan)
    obs = env.reset()
    controller.reset()
    done, failed = False, 0
    while not done:
        action, kwargs = controller.act(obs)
        compute = controller.pop_compute()
        if compute:
            env.charge_compute(*compute)
        obs, info, done = env.step(action, **kwargs)
        failed += (not info["ok"]) and not info.get("lost", False)
    result = env.result()
    s = score_episode(env, result, config)
    delivered = list(result.transmitted) + (list(result.final_state.stored_images) if result.final_state.landed else [])
    deadline_s, _ = timeliness_params(config)
    log_by_uid = {e["uid"]: e for e in result.image_log}
    detected, best_delay = set(), {}
    for img in delivered:
        cell = env.cell_of_image[img.image_id]
        if env.defect_map[cell] and env.table.backend_detect(img.image_id, img.level):
            detected.add(tuple(cell))
            e = log_by_uid.get(img.uid)
            if e is not None and e.get("delivery_time_s") is not None:
                best_delay[tuple(cell)] = min(best_delay.get(tuple(cell), float("inf")), float(e["delivery_time_s"]) - float(e["capture_time_s"]))
    on_time = {c for c in detected if best_delay.get(c, float("inf")) <= deadline_s}
    assert len(detected) == s["defects_detected"] and len(on_time) == s["defects_detected_on_time"], "the per-cell count differs from sim/scoring.py"
    captured = {tuple(c) for c in result.captured_cells}
    zone_stats: dict[str, dict[str, int]] = {}
    for r in range(env.n):
        for c in range(env.n):
            z = zone_stats.setdefault(str(env.region_map[r, c]), {"cells": 0, "captured": 0, "defects": 0, "detected": 0})
            z["cells"] += 1
            z["captured"] += (r, c) in captured
            z["defects"] += int(bool(env.defect_map[r, c]))
            z["detected"] += (r, c) in detected
    rule = env.ground_truth()["rules"][0]
    keep = ("timely_weighted_recall", "weighted_recall", "coverage_fraction", "battery_used", "termination", "steps",
            "delivery_delay_mean_s", "timely_fraction", "peak_storage_mb", "transmit_energy_wh", "end_time_s")
    total = int(s["defects_total"])
    parts = []
    for p in m["parts"]:
        e = {"kind": p["kind"], "zone": p["zone"]}
        if p["zone"]:
            zc = [(r, c) for r in range(env.n) for c in range(env.n) if str(env.region_map[r, c]) == p["zone"]]
            zd = [c for c in zc if env.defect_map[c]]
            e.update(zone_cells=len(zc), zone_captured=sum(1 for c in zc if c in captured), zone_defects=len(zd),
                     zone_detected=sum(1 for c in zd if c in detected), zone_detected_on_time=sum(1 for c in zd if c in on_time))
        if p["cell"]:
            tc = (int(p["cell"][0]), int(p["cell"][1]))
            e.update(cell=list(tc), urgent=p["urgent"], cell_defect=bool(env.defect_map[tc]), cell_captured=tc in captured, cell_detected=tc in detected,
                     cell_detected_on_time=tc in on_time)
        parts.append(e)
    return {"system": system, "message_id": m["id"], "writer": m["writer"], "group": m["kinds"], "seed": seed,
            "metrics": {**{k: s.get(k) for k in keep}, "failed_actions": int(failed), "compute_energy_wh": float(env._compute_wh)},
            "rule": {"text": rule["text"], "effect": rule["effect"], "meta": rule["meta"]}, "zones": list(obs.region_priorities),
            "zone_stats": zone_stats, "compute_s": float(env._compute_s),
            "mission": {"battery": battery, "information": information, "link": link, "origin": origin, "t_arrive": float(t_arrive),
                        "battery_wh": float(config["battery"]["initial_wh"]), "plan": plan, "delivery": env.delivery, "resolution": controller.resolution_log,
                        "defects_total": total, "defects_detected": len(detected), "defects_detected_on_time": len(on_time),
                        "unweighted_timely_recall": (len(on_time) / total) if total else None,
                        "unweighted_eventual_recall": (len(detected) / total) if total else None, "parts": parts, **env.info}}


def dumps(rec: dict) -> str:
    return json.dumps(rec, default=lambda o: o.item() if isinstance(o, np.generic) else (list(o) if isinstance(o, (tuple, set, frozenset)) else str(o)), ensure_ascii=False)


# ---------------------------------------------------------------- flights
def task_of(i: int, n_msgs: int) -> tuple[dict, str, tuple[int, int], int]:
    per = (n_msgs + CHUNK - 1) // CHUNK
    b, rest = divmod(i, len(SEEDSETS) * per)
    s, ch = divmod(rest, per)
    cell, system = blocks()[b]
    return cell, system, SEEDSETS[s], ch


def task_files(i: int, ms: list[dict], which: str) -> list[tuple[Path, dict, int]]:
    cell, system, (lo, hi), ch = task_of(i, len(ms))
    d = OUT / "runs" / which / cell_name(cell) / sysdir(system)
    return [(d / m["id"] / f"seed{s}.json", m, s) for m in ms[ch * CHUNK:(ch + 1) * CHUNK] for s in range(lo, hi + 1)]


def fly(i: int, which: str) -> int:
    ms = messages(which)
    R = json.loads((OUT / "readings" / f"{which}.json").read_text())
    cell, system, seeds, ch = task_of(i, len(ms))
    t0, n = time.time(), 0
    for f, m, seed in task_files(i, ms, which):
        if f.is_file():
            continue
        plan = plan_for(system, m, R, cell["origin"])
        rec = run_one(system, m, seed, cell["battery"], cell["information"], cell["link"], cell["origin"], plan)
        rec["mission"]["grid"], rec["mission"]["cell"] = cell["grid"], cell_name(cell)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(dumps(rec))
        tmp.replace(f)
        n += 1
    print(f"task {i}: {cell_name(cell)} / {system} / seeds {seeds} / messages {ch * CHUNK + 1}-{min(len(ms), (ch + 1) * CHUNK)}: {n} flights in {time.time() - t0:.0f}s", flush=True)
    return 0


def missing(which: str) -> int:
    ms = messages(which)
    todo = [i for i in range(n_tasks(len(ms))) if not all(f.is_file() for f, _, _ in task_files(i, ms, which))]
    print(" ".join(str(i) for i in todo))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("readings", "fly", "missing", "tasks"))
    ap.add_argument("--set", default="test", choices=("dev", "test"))
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.cmd == "readings":
        readings(a.set)
        return 0
    if a.cmd == "tasks":
        print(n_tasks(len(messages(a.set))))
        return 0
    if a.cmd == "missing":
        return missing(a.set)
    return fly(a.task, a.set)


if __name__ == "__main__":
    sys.exit(main())
