#!/usr/bin/env python
"""Single-stream latency of a served model for the adviser prompt and the controller prompt.

    python scripts/llm_latency.py bank       prompt bank: 300 adviser prompts and 300 controller prompts
    python scripts/llm_latency.py measure    time every prompt of the bank on the served model
    python scripts/llm_latency.py summary    medians per model -> <results>/llm/latency/medians.yaml

bank     needs the Granite 2B server. The prompts come from flights on the validation pool (no test
         image), development seeds from 100 on: waiting-adviser flights on the good, normal and poor
         link and with the low battery (the first 75 prompts per scenario) and controller flights
         (calls not charged) on the normal and the poor link, seeds 100 and 101 (the first 75 prompts
         per flight). The same bank is sent to every model.
measure  needs the server of the model to time (LLM_BASE_URL, LLM_MODEL), alone on its GPU and with
         no other request in flight: one request at a time, no answer cache, ten warm-up calls per
         kind of prompt, then every prompt of the bank in order.
summary  the medians are the values of configs/llm_latency.yaml.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.common import LLM_SCENARIOS, MODEL_LABEL, MODEL_NAME, RESULTS  # noqa: E402

OUT = RESULTS / "llm" / "latency"
PER_FLIGHT, N, WARMUP = 75, 300, 10
BANK_MODEL = MODEL_NAME["g2b"]
ROLES = ("adviser", "controller")


class Recorder:
    """The client on a cache file of its own; keeps every prompt it is asked."""

    def __init__(self, cache: Path) -> None:
        from controllers.llm_client import LLMClient
        self.inner = LLMClient(os.environ["LLM_BASE_URL"], BANK_MODEL, str(cache))
        self.model, self.calls = BANK_MODEL, []

    def chat(self, messages, schema, max_tokens=120, temperature=0.0):
        resp = self.inner.chat(messages, schema, max_tokens, temperature)
        self.calls.append({"messages": messages, "schema": schema, "max_tokens": max_tokens, "temperature": temperature})
        return resp


def fly(controller_cls, scenario: str, seed: int, overrides: dict, cache: Path, limit: int) -> list[dict]:
    """The prompts of one flight on the validation pool; the flight stops when `limit` prompts are collected."""
    from sim.env import InspectionEnv
    from sim.resources import apply_overrides, load_config
    config = apply_overrides(load_config(REPO / "configs" / "scenarios" / f"{scenario}.yaml"), {"dataset.pool": "val", **overrides})
    env, rec = InspectionEnv(seed=seed, config=config), Recorder(cache)
    c = controller_cls(seed, config, client=rec)
    obs, done = env.reset(), False
    c.reset()
    while not done and len(rec.calls) < limit:
        a, kw = c.act(obs)
        comp = c.pop_compute()
        if comp:
            env.charge_compute(*comp)
        obs, _, done = env.step(a, **kw)
    return rec.calls[:limit]


def bank() -> int:
    from controllers.llm_adviser import HandlingRoleController
    from controllers.llm_controller import LLMController
    cache = RESULTS / "llm" / "cache" / BANK_MODEL / "bank.sqlite"
    cache.parent.mkdir(parents=True, exist_ok=True)
    roles: dict = {"adviser": [], "controller": []}
    for sc in LLM_SCENARIOS:
        got: list[dict] = []
        for seed in (100, 101, 102):                         # continue into the next seed when a flight has too few images
            if len(got) >= PER_FLIGHT:
                break
            one = fly(HandlingRoleController, sc, seed, {"adviser.decider": "llm", "adviser.mode": "blocking"}, cache, PER_FLIGHT - len(got))
            got += [{**c, "source": f"adviser/{sc}/seed{seed}"} for c in one]
            print(f"adviser {sc} seed {seed}: {len(one)} prompts", flush=True)
        roles["adviser"] += got[:PER_FLIGHT]
    for sc in ("normal", "poor"):
        for seed in (100, 101):
            got = fly(LLMController, sc, seed, {"llm_controller.charge": "free"}, cache, PER_FLIGHT)
            print(f"controller {sc} seed {seed}: {len(got)} prompts", flush=True)
            roles["controller"] += [{**c, "source": f"controller/{sc}/seed{seed}"} for c in got]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompt_bank.json").write_text(json.dumps({"model_of_origin": BANK_MODEL, "roles": roles}))
    print({k: len(v) for k, v in roles.items()})
    return 0 if all(len(v) == N for v in roles.values()) else 1


def measure() -> int:
    from controllers.llm_client import LLMClient
    model = os.environ["LLM_MODEL"]
    client = LLMClient(os.environ["LLM_BASE_URL"], model, None)            # no cache: every answer is generated now
    prompts_of = json.loads((OUT / "prompt_bank.json").read_text())["roles"]
    res: dict = {"model": model, "warmup_calls_per_role": WARMUP, "roles": {}}
    for role in ROLES:
        prompts = prompts_of[role]
        for p in prompts[:WARMUP]:
            client.chat(p["messages"], p["schema"], p["max_tokens"], p["temperature"])
        calls, errors, t0 = [], 0, time.time()
        for p in prompts:
            try:
                r = client.chat(p["messages"], p["schema"], p["max_tokens"], p["temperature"])
                calls.append({"latency_s": r["latency_s"], "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"]})
            except Exception as e:  # noqa: BLE001
                errors += 1
                calls.append({"latency_s": None, "error": f"{type(e).__name__}: {e}"[:120]})
        res["roles"][role] = {"n": len(calls), "errors": errors, "wall_s": time.time() - t0, "calls": calls}
        print(f"{model} {role}: {len(calls)} calls, {errors} errors, {time.time() - t0:.0f}s", flush=True)
    (OUT / f"{model}.json").write_text(json.dumps(res, indent=1))
    return 0 if all(v["errors"] == 0 for v in res["roles"].values()) else 1


def summary() -> int:
    import numpy as np
    med: dict = {}
    print("| model | prompt | calls | median s | mean s | 5th percentile s | 95th percentile s |\n|---|---|---:|---:|---:|---:|---:|")
    for short, model in MODEL_NAME.items():
        f = OUT / f"{model}.json"
        if not f.is_file():
            continue
        med[short] = {}
        for role, r in json.loads(f.read_text())["roles"].items():
            lat = np.array([c["latency_s"] for c in r["calls"] if c.get("latency_s") is not None])
            med[short][role] = round(float(np.median(lat)), 4)
            print(f"| {MODEL_LABEL[short]} | {role} | {len(lat)} | {np.median(lat):.3f} | {lat.mean():.3f} | {np.percentile(lat, 5):.3f} | {np.percentile(lat, 95):.3f} |")
    (OUT / "medians.yaml").write_text("# Single-stream medians in seconds, per model and kind of prompt (scripts/llm_latency.py)\n" + yaml.safe_dump(med, sort_keys=False))
    return 0 if med else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("bank", "measure", "summary"):
        print(__doc__)
        sys.exit(2)
    if cmd == "bank":
        os.environ.setdefault("LLM_MODEL", BANK_MODEL)
    sys.exit({"bank": bank, "measure": measure, "summary": summary}[cmd]())
