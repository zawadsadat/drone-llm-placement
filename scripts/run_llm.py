#!/usr/bin/env python
"""Fly run groups of the LLM-in-the-loop experiments. One group = one line of configs/manifests/llm.tsv
= one controller configuration on one scenario over a range of seeds.

Writes <results>/llm/runs/<set>/<scenario>/<variant>/seed<N>.json with the metrics, the controller's
statistics and its decision log, and a config.json per group with the resolved configuration.
An episode whose file exists is skipped, so a run can be started again.

    python scripts/run_llm.py --set handling --scenario good --variant g2b_nonblocking_gated --seeds 0-29
    python scripts/run_llm.py --set control latency knee --seeds 0-29 --without-model --workers 8

Groups with an LLM (the adviser with decider llm, and the LLM controller) need a running vLLM server
(scripts/start_llm_server.sh; environment LLM_BASE_URL and LLM_MODEL) and are flown one episode at a
time, one request at a time. Their answers are cached in LLM_CACHE_PATH; when it is not set the file
is <results>/llm/cache/<model>/<set>_<scenario>.sqlite. Groups without a model (the planner controls,
the decision-delay sweep, the knee rule) can use several workers.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.common import RESULTS, seeds_of  # noqa: E402

OUT = RESULTS / "llm" / "runs"
MANIFEST = REPO / "configs" / "manifests" / "llm.tsv"


def needs_model(controller: str, overrides: dict) -> bool:
    return controller == "llm_controller" or overrides.get("adviser.decider") == "llm"


def make(name: str, seed: int, config: dict, env):
    if name == "adviser":
        from controllers.llm_adviser import HandlingRoleController
        return HandlingRoleController(seed, config)
    if name == "llm_controller":
        from controllers.llm_controller import LLMController
        return LLMController(seed, config)
    from controllers import make_controller
    return make_controller(name, seed, config, env=env)


def episode(controller_name: str, seed: int, config: dict) -> dict:
    from sim.env import InspectionEnv
    from sim.scoring import score_episode

    env = InspectionEnv(seed=seed, config=config)
    controller = make(controller_name, seed, config, env)
    obs = env.reset()
    controller.reset()
    done, failed = False, 0
    t0 = time.time()
    while not done:
        action, kwargs = controller.act(obs)
        compute = controller.pop_compute() if hasattr(controller, "pop_compute") else None
        if compute:
            env.charge_compute(*compute)
        obs, info, done = env.step(action, **kwargs)
        failed += (not info["ok"]) and not info.get("lost", False)
    result = env.result()
    hist = result.action_history
    metrics = {**score_episode(env, result, config), "failed_actions": int(failed),
               "captures": sum(1 for h in hist if h["action"] == "CAPTURE" and h["ok"]),
               "llm_calls": 0, "llm_energy_wh": 0.0}
    if hasattr(controller, "stats"):
        metrics.update(controller.stats())
    metrics["compute_energy_wh"] = float(env._compute_wh)
    metrics["compute_s"] = float(env._compute_s)
    metrics["wall_s"] = time.time() - t0
    rec = {"controller": controller_name, "seed": seed, "metrics": metrics}
    if hasattr(controller, "decisions"):
        rec["decisions"] = controller.decisions
    return rec


def task(a: tuple) -> str:
    set_name, scenario, controller, variant, overrides, seed, out_root = a
    from sim.resources import apply_overrides, load_config
    out = Path(out_root) / set_name / scenario / variant / f"seed{seed}.json"
    if out.is_file():
        return f"skip {out}"
    config = apply_overrides(load_config(REPO / "configs" / "scenarios" / f"{scenario}.yaml"), overrides)
    rec = episode(controller, seed, config)
    rec.update(set=set_name, scenario=scenario, variant=variant, overrides=overrides)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    tmp.rename(out)
    m = rec["metrics"]
    return (f"{set_name}/{scenario}/{variant} seed {seed}: timely {m['timely_weighted_recall']:.3f} eventual {m['weighted_recall']:.3f} "
            f"cov {m['coverage_fraction']:.2f} calls {m.get('llm_calls', 0)} lat {m.get('llm_mean_latency_s', 0):.2f}s {m['termination']} ({m['wall_s']:.0f}s)")


def rows(manifest: Path = MANIFEST) -> list[tuple]:
    out = []
    for ln in Path(manifest).read_text().splitlines():
        s, sc, c, v, o = ln.split("\t")
        out.append((s, sc, c, v, json.loads(o)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--set", dest="sets", nargs="+", default=None, help="one or several sets of the manifest (default: all)")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--variant", default="*", help="variant name, or a glob such as 'g2b_*'")
    ap.add_argument("--seeds", default="0-29", help="for example 0-29 or 0-29,200-229")
    ap.add_argument("--workers", type=int, default=1, help="worker processes for the groups without a model")
    ap.add_argument("--without-model", action="store_true", help="fly only the groups that need no LLM server")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    groups = [r for r in rows(args.manifest) if (args.sets is None or r[0] in args.sets) and (args.scenario is None or r[1] == args.scenario)
              and fnmatch.fnmatch(r[3], args.variant) and not (args.without_model and needs_model(r[2], r[4]))]
    if not groups:
        print("no group matches")
        return 1
    from sim.resources import apply_overrides, load_config
    for s, sc, c, v, o in groups:
        d = args.out / s / sc / v
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({"controller": c, "overrides": o, "config": apply_overrides(
            load_config(REPO / "configs" / "scenarios" / f"{sc}.yaml"), o)}, indent=1, default=str))
    seeds = seeds_of(args.seeds)
    t0, n = time.time(), 0
    cpu = [(s, sc, c, v, o, seed, str(args.out)) for s, sc, c, v, o in groups if not needs_model(c, o) for seed in seeds]
    if cpu and args.workers > 1:
        with Pool(args.workers) as pool:
            for i, msg in enumerate(pool.imap_unordered(task, cpu, chunksize=4)):
                if i % 100 == 0:
                    print(msg, flush=True)
    else:
        for t in cpu:
            print(task(t), flush=True)
    n += len(cpu)
    explicit_cache = os.environ.get("LLM_CACHE_PATH")
    for s, sc, c, v, o in groups:
        if not needs_model(c, o):
            continue
        if not explicit_cache:                                    # one answer cache per set and scenario
            model = os.environ.get("LLM_MODEL", "model").replace("/", "__")
            os.environ["LLM_CACHE_PATH"] = str(RESULTS / "llm" / "cache" / model / f"{s}_{sc}.sqlite")
        for seed in seeds:
            print(task((s, sc, c, v, o, seed, str(args.out))), flush=True)
            n += 1
    print(f"{len(groups)} groups, {n} episodes in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
