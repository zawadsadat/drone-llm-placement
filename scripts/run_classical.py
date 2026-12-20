#!/usr/bin/env python
"""Fly one group of the classical runs: one line of configs/manifests/classical.tsv, that is one
controller on one scenario with optional config overrides, over a range of seeds. CPU only.

    python scripts/run_classical.py --index 3 --seeds 0-29,200-229
    python scripts/run_classical.py --list                      print the groups with their index

A line holds: set, scenario, controller, variant, overrides (JSON). Sets: link (good, normal,
poor, none), stress (low_battery, poor_tight, none_tight), distance (base-station distance sweep
at deadlines of 60, 120 and 300 s), leaveout (one building of the test split left out), and each
of them with the suffix _k11 for the untuned weights (1, 1).
Writes RESULTS/runs/<set>/<scenario>/<variant>/seed<N>.json (metrics only) and config.json once
per group. A seed whose file exists is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from controllers import make_controller  # noqa: E402
from scripts.common import RESULTS, seeds_of  # noqa: E402
from sim.env import InspectionEnv  # noqa: E402
from sim.resources import apply_overrides, load_config  # noqa: E402
from sim.scoring import score_episode  # noqa: E402

MANIFEST = REPO / "configs" / "manifests" / "classical.tsv"


def episode(controller_name: str, seed: int, config: dict) -> dict:
    """One mission; returns the record that is stored."""
    env = InspectionEnv(seed=seed, config=config)
    controller = make_controller(controller_name, seed, config, env=env)
    obs = env.reset()
    controller.reset()
    done, failed = False, 0
    while not done:
        action, kwargs = controller.act(obs)
        obs, info, done = env.step(action, **kwargs)
        failed += (not info["ok"]) and not info.get("lost", False)
    result = env.result()
    hist = result.action_history
    metrics = {**score_episode(env, result, config), "failed_actions": failed,
               "captures": sum(1 for h in hist if h["action"] == "CAPTURE" and h["ok"]),
               "captures_discarded": sum(1 for h in hist if h["action"] == "DISCARD" and h["ok"])}
    if hasattr(controller, "stats"):
        metrics.update(controller.stats())
    bw = env.bandwidth_map
    metrics["link"] = {"mean_mbps": float(bw.mean()), "median_mbps": float(np.median(bw)), "dead_share": float((bw <= 0).mean())}
    return {"controller": controller_name, "seed": seed, "metrics": metrics, "final_position": list(result.final_state.position),
            "landed": result.final_state.landed}


def groups(manifest: Path = MANIFEST) -> list[tuple[str, str, str, str, dict]]:
    out = []
    for ln in manifest.read_text().splitlines():
        s, sc, c, v, o = ln.split("\t")
        out.append((s, sc, c, v, json.loads(o)))
    return out


def run_group(index: int, seeds: list[int], out_root: Path, manifest: Path = MANIFEST, force: bool = False) -> None:
    set_name, scenario, controller, variant, overrides = groups(manifest)[index]
    out_dir = out_root / set_name / scenario / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = REPO / "configs" / "scenarios" / f"{scenario}.yaml"
    (out_dir / "config.json").write_text(json.dumps({"scenario": scenario, "controller": controller, "variant": variant, "overrides": overrides,
                                                     "config": apply_overrides(load_config(cfg_path), overrides)}, indent=1, default=str))
    t0 = time.time()
    for seed in seeds:
        out = out_dir / f"seed{seed}.json"
        if out.is_file() and not force:
            continue
        rec = episode(controller, seed, apply_overrides(load_config(cfg_path), overrides))
        rec.update(set=set_name, scenario=scenario, variant=variant, overrides=overrides)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2, default=str))
        tmp.replace(out)
    print(f"group {index}: {set_name}/{scenario}/{variant} ({controller}, {overrides}) done in {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--index", type=int, help="0-based line of the manifest")
    ap.add_argument("--set", dest="set_name", default=None, help="run every group of this set instead of one index")
    ap.add_argument("--seeds", default="0-29,200-229")
    ap.add_argument("--out-root", type=Path, default=RESULTS / "runs")
    ap.add_argument("--force", action="store_true", help="fly seeds again whose record exists")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    gs = groups(a.manifest)
    if a.list:
        for i, (s, sc, c, v, o) in enumerate(gs):
            print(i, s, sc, c, v, json.dumps(o), sep="\t")
        return 0
    todo = [a.index] if a.index is not None else [i for i, g in enumerate(gs) if g[0] == a.set_name]
    if not todo:
        ap.error("give --index or --set")
    for i in todo:
        run_group(i, seeds_of(a.seeds), a.out_root, a.manifest, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
