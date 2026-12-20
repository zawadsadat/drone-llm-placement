"""Post-episode scoring. Runs only after the episode ends and may read ground truth.

An image reaches the backend if it is transmitted, or if it is in onboard
storage when the drone landed. Images still in storage when the episode ends
without landing (battery depleted or step limit) are lost.

A delivered image is detected iff the per-image score file says the backend model fires
on that image at the level it is delivered at: its last compression level, or the
untouched original. Several delivered images of one defect cell combine as
1 - prod(1 - detected_i), so a cell is never counted twice.

Timeliness (config block scoring.timeliness; both constants are assumptions): every image has
a capture time and a delivery time (the sim clock when its TRANSMIT completes, or the landing
time for images still in storage). delay = delivery - capture and

    freshness f(delay) = 1.0 if delay <= deadline_s else late_value

``timely_weighted_recall`` = sum(priority * detected * f) / sum(priority) over defect cells,
with the same final priority map as ``weighted_recall`` (the "eventual" recall).
A cell delivered more than once takes its earliest detected delivery. With late_value = 1.0
the two metrics are identical.
"""

from __future__ import annotations

import statistics
from typing import Any

from sim.env import EpisodeResult, InspectionEnv
from sim.resources import Image


def _delivered_and_lost(result: EpisodeResult) -> tuple[list[Image], list[Image]]:
    stored = list(result.final_state.stored_images)
    if result.final_state.landed:
        return list(result.transmitted) + stored, []
    return list(result.transmitted), stored


DELIVERED_ROUTES = ("tx_at_capture", "stored_uploaded", "landed")
ALL_ROUTES = DELIVERED_ROUTES + ("discarded", "lost", "undelivered")


def timeliness_params(config: dict[str, Any]) -> tuple[float, float]:
    """(deadline_s, late_value). Both are assumptions, set in scoring.timeliness."""
    tl = (config.get("scoring") or {}).get("timeliness") or {}
    return float(tl.get("deadline_s", 120.0)), float(tl.get("late_value", 0.5))


def freshness(delay_s: float, deadline_s: float, late_value: float) -> float:
    return 1.0 if delay_s <= deadline_s else late_value


def score_episode(env: InspectionEnv, result: EpisodeResult, config: dict[str, Any]) -> dict[str, Any]:
    defect_map = env.defect_map
    region_map = env.region_map
    delivered, lost = _delivered_and_lost(result)
    deadline_s, late_value = timeliness_params(config)
    log_by_uid = {e["uid"]: e for e in result.image_log}

    # Probability that each defect cell is detected given all delivered images of it.
    p_miss: dict[tuple[int, int], float] = {}
    best_delay: dict[tuple[int, int], float] = {}        # earliest detected delivery per defect cell
    for img in delivered:
        cell = env.cell_of_image[img.image_id]
        if not defect_map[cell]:
            continue
        detected = env.table.backend_detect(img.image_id, img.level)
        p_miss[cell] = p_miss.get(cell, 1.0) * (0.0 if detected else 1.0)
        entry = log_by_uid.get(img.uid)
        if detected and entry is not None and entry.get("delivery_time_s") is not None:
            delay = float(entry["delivery_time_s"]) - float(entry["capture_time_s"])
            best_delay[cell] = min(best_delay.get(cell, float("inf")), delay)
    # Priorities include the structured effect of every operator message (env.priority_map);
    # with no message this is the plain region priority.
    weighted_found = sum(env.cell_priority(c) * (1.0 - pm) for c, pm in p_miss.items())
    weighted_total = sum(env.cell_priority((r, c))
                         for r in range(env.n) for c in range(env.n) if defect_map[r, c])
    weighted_recall = weighted_found / weighted_total if weighted_total > 0 else 0.0

    wasted_bandwidth = sum(img.size_mb for img in result.transmitted
                           if not defect_map[env.cell_of_image[img.image_id]])
    wasted_storage = sum(img.size_mb for img in lost)

    # --- timeliness (same cells, same order, same priorities as the eventual recall) ---
    def cell_f(c: tuple[int, int]) -> float:
        return freshness(best_delay[c], deadline_s, late_value) if c in best_delay else 0.0

    timely_found = sum(env.cell_priority(c) * (1.0 - pm) * cell_f(c) for c, pm in p_miss.items())
    timely_recall = timely_found / weighted_total if weighted_total > 0 else 0.0
    detected_cells = [c for c, pm in p_miss.items() if pm == 0.0]
    on_time = [c for c in detected_cells if best_delay.get(c, float("inf")) <= deadline_s]
    log = list(result.image_log)
    delays = [float(e["delivery_time_s"]) - float(e["capture_time_s"]) for e in log
              if e["route"] in DELIVERED_ROUTES and e.get("delivery_time_s") is not None]
    n_cap = len(log)
    routes = {r: sum(1 for e in log if e["route"] == r) for r in ALL_ROUTES}
    n_delivered = sum(routes[r] for r in DELIVERED_ROUTES)
    levels: dict[str, int] = {}
    for e in log:
        if e["route"] in DELIVERED_ROUTES:
            name = e["level"] or "original"
            levels[name] = levels.get(name, 0) + 1
    cap = float(result.storage_capacity_mb) or float(config["storage"]["capacity_mb"])
    timeliness = {
        "timely_weighted_defects_found": float(timely_found),
        "timely_weighted_recall": float(timely_recall),
        "timely_fraction": (len(on_time) / len(detected_cells)) if detected_cells else None,
        "defects_detected": len(detected_cells),
        "defects_detected_on_time": len(on_time),
        "delivery_delay_mean_s": float(statistics.mean(delays)) if delays else None,
        "delivery_delay_median_s": float(statistics.median(delays)) if delays else None,
        "images_captured": n_cap,
        "images_delivered": n_delivered,
        "route_counts": routes,
        "route_share": {r: (routes[r] / n_cap if n_cap else 0.0) for r in ALL_ROUTES},
        "delivered_level_counts": levels,
        "delivered_level_share": {k: v / n_delivered for k, v in levels.items()} if n_delivered else {},
        "peak_storage_mb": float(result.peak_storage_mb),
        "peak_storage_frac": float(result.peak_storage_mb) / cap if cap > 0 else 0.0,
        "steps_storage_above_90": int(result.steps_storage_above_90),
        "transmit_time_s": float(result.transmit_time_s),
        "transmit_energy_wh": float(result.transmit_time_s) * float(config["energy"]["hover_power_w"]) / 3600.0,
        "end_time_s": float(result.end_time_s),
        "lost_at_s": result.lost_at_s,
        "deadline_s": deadline_s,
        "late_value": late_value,
    }

    return {
        **timeliness,
        "weighted_defects_found": float(weighted_found),
        "weighted_defects_total": float(weighted_total),
        "weighted_recall": float(weighted_recall),
        "defects_total": int(defect_map.sum()),
        "coverage_fraction": len(result.captured_cells) / float(env.n * env.n),
        "wasted_storage_mb": float(wasted_storage),
        "wasted_bandwidth_mb": float(wasted_bandwidth),
        "steps": int(result.steps),
        "battery_used": float(result.initial_battery_wh - result.final_state.battery_wh),
        "termination": result.termination,
    }
