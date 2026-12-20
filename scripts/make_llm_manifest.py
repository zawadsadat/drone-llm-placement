#!/usr/bin/env python
"""Write configs/manifests/llm.tsv: every run group of the LLM-in-the-loop experiments.

One line = set, scenario, controller, variant, overrides (JSON). Sets:

  handling    the per-image adviser: Granite 2B, Llama 3B and Granite 8B, waiting (blocking) and non-waiting
              (non_blocking); Granite 2B also gated (asked only when P(defect) >= 0.1)
  control     the planner's own choices charged what the adviser's calls cost: <variant>_ctrl (waiting),
              <variant>_ctrl_energy (inference energy only) and <variant>_ctrl_delay (delayed planner)
  knee        the fixed rule "store at knee" on exactly the images the gated adviser is asked about
  latency     the image-decision delay sweep: the planner's choices with an artificial delay per image
  controller  the LLM picks every action: Granite 2B (free and charged), Granite 8B (free)
  repeat      the gated non-waiting Granite 2B adviser a second time, on an empty answer cache
  k11, without_B14   adviser robustness: the planner, the waiting Granite 2B adviser and its waiting control with
              the untuned weights (1, 1), and with building B14 (the test building with the most positive images)
              left out of the image pool

    python scripts/make_llm_manifest.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import GATE_P, LLM_SCENARIOS, REPO  # noqa: E402

OUT = REPO / "configs" / "manifests" / "llm.tsv"
LATENCIES = (0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20)             # seconds per image, decision-delay sweep
DELAY_SCENARIOS = ("normal", "poor")                         # the delay sweep and the charged controller
A = "adviser."
ROBUSTNESS = (("k11", {"planner.cost_k_t": 1.0, "planner.cost_k_s": 1.0}), ("without_B14", {"dataset.exclude_buildings": ["B14"]}))


def adviser(mode: str, gated: bool = False) -> dict:
    o = {A + "decider": "llm", A + "mode": mode}
    if gated:
        o[A + "gate_p"] = GATE_P
    if mode == "non_blocking":
        o["sim.stored_ops"] = True
    return o


def fixed(lat: dict, model: str) -> dict:
    """Overrides that charge every call the single-stream latency of `model`."""
    return {"llm.charged_latency": "fixed", "llm.fixed_latency_s": {"adviser": float(lat[model]["adviser"]), "controller": float(lat[model]["controller"])}}


def controls(variant: str, mode: str, gated: bool, latency_s: float) -> list[tuple[str, dict]]:
    """(variant name, overrides) of the planner controls of one adviser variant."""
    b = {A + "decider": "planner", A + "latency_s": float(latency_s), **({A + "gate_p": GATE_P} if gated else {})}
    if mode == "blocking":
        return [(f"{variant}_ctrl", {**b, A + "mode": "blocking"})]
    return [(f"{variant}_ctrl_energy", {**b, A + "mode": "energy_only"}), (f"{variant}_ctrl_delay", {**b, A + "mode": "non_blocking", "sim.stored_ops": True})]


def rows(lat: dict) -> list[tuple]:
    out = []
    for sc in LLM_SCENARIOS:
        for m in ("g2b", "l3b", "g8b"):
            for mode, tag in (("blocking", "blocking"), ("non_blocking", "nonblocking")):
                for gated in ((False, True) if m == "g2b" else (False,)):
                    v = f"{m}_{tag}{'_gated' if gated else ''}"
                    out.append(("handling", sc, "adviser", v, {**adviser(mode, gated), **fixed(lat, m)}))
                    out += [("control", sc, "adviser", n, o) for n, o in controls(v, mode, gated, lat[m]["adviser"])]
        out.append(("controller", sc, "llm_controller", "g2b_free", {"llm_controller.charge": "free"}))
        out.append(("knee", sc, "adviser", "g2b_knee_rule", {A + "decider": "knee_rule", A + "mode": "blocking", A + "gate_p": GATE_P}))
    for sc in DELAY_SCENARIOS:
        out.append(("controller", sc, "llm_controller", "g2b_charged", {"llm_controller.charge": "charged", **fixed(lat, "g2b")}))
        out.append(("controller", sc, "llm_controller", "g8b_free", {"llm_controller.charge": "free"}))
        for mode, tag in (("blocking", "blocking"), ("non_blocking", "nonblocking")):
            for L in LATENCIES:
                o = {A + "decider": "planner", A + "mode": mode, A + "latency_s": float(L), **({"sim.stored_ops": True} if mode == "non_blocking" else {})}
                out.append(("latency", sc, "adviser", f"{tag}_L{L:g}", o))
    for sc in ("good", "normal"):
        out.append(("repeat", sc, "adviser", "g2b_nonblocking_gated", {**adviser("non_blocking", True), **fixed(lat, "g2b")}))
    for set_name, setting in ROBUSTNESS:
        for sc in LLM_SCENARIOS:
            out.append((set_name, sc, "receding_horizon", "planner", dict(setting)))
            out.append((set_name, sc, "adviser", "g2b_blocking", {**setting, **adviser("blocking"), **fixed(lat, "g2b")}))
            out += [(set_name, sc, "adviser", n, {**setting, **o}) for n, o in controls("g2b_blocking", "blocking", False, lat["g2b"]["adviser"])]
    return out


def main() -> int:
    lat = yaml.safe_load((REPO / "configs" / "llm_latency.yaml").read_text())
    r = rows(lat)
    assert len({(s, sc, v) for s, sc, _, v, _ in r}) == len(r), "duplicate group"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join("\t".join([s, sc, c, v, json.dumps(o)]) + "\n" for s, sc, c, v, o in r))
    print(f"{len(r)} groups -> {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
