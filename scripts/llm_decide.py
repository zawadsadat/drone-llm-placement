#!/usr/bin/env python
"""Which LLM configurations are flown again on seeds 200-229, from the flights on seeds 0-29.

 confirm   every LLM configuration (adviser and LLM controller) whose paired 95% interval of timely
           recall against the planner on seeds 0-29 excludes zero in its favour is flown again on
           seeds 200-229, with its controls.
 knee      where a gated Granite 2B configuration is such a configuration, the fixed rule "store at
           knee on exactly the images the gated adviser is asked about" is flown on the same scenario,
           on seeds 0-29 and 200-229.

Writes <results>/llm/decide.json and prints the commands of the second flights.

    python scripts/llm_decide.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import FRESH_SEEDS, RESULTS, STD_SEEDS, STRESS, T, ci, load_runs, paired, seeds_of  # noqa: E402
from scripts.run_llm import MANIFEST, rows  # noqa: E402

LLM = RESULTS / "llm"


def planner(sc: str) -> dict:
    return load_runs(RESULTS / "runs" / ("stress" if sc in STRESS else "link") / sc / "receding_horizon")


def main() -> int:
    std = seeds_of(STD_SEEDS)
    table, winners, incomplete = [], [], []
    for s, sc, c, v, o in rows(MANIFEST):
        if s not in ("handling", "controller"):
            continue
        r = load_runs(LLM / "runs" / s / sc / v)
        d = paired(r, planner(sc), T, std)
        if len(d) < len(std):
            incomplete.append(f"{s}/{sc}/{v}: {len(d)} of {len(std)}")
            continue
        m, h = ci(d)
        win = bool(m > 0 and m > h)
        table.append({"set": s, "scenario": sc, "variant": v, "minus_planner": m, "ci95": h, "ahead": win})
        if win:
            winners.append({"set": s, "scenario": sc, "variant": v, "model": v.split("_")[0], "gated": v.endswith("_gated")})
    knee = sorted({w["scenario"] for w in winners if w["gated"]})
    LLM.mkdir(parents=True, exist_ok=True)
    (LLM / "decide.json").write_text(json.dumps({"winners": winners, "knee_rule_scenarios": knee, "incomplete": incomplete, "table": table}, indent=1))
    print(f"{len(table)} configurations compared with the planner on seeds {STD_SEEDS}; ahead with an interval excluding zero: {len(winners)}")
    for w in winners:
        print("  ", w["set"], w["scenario"], w["variant"])
    print("knee rule on:", knee or "not flown (no gated configuration is ahead)")
    if incomplete:
        print("INCOMPLETE:", incomplete)
    print("\nSecond flights (each LLM command with the server of its model and a cache file of its own):")
    for w in winners:
        print(f"  LLM_CACHE_PATH=<results>/llm/cache/<model>/confirm_{w['variant']}_{w['scenario']}.sqlite "
              f"python scripts/run_llm.py --set {w['set']} --scenario {w['scenario']} --variant {w['variant']} --seeds {FRESH_SEEDS}")
        if w["set"] == "handling":
            print(f"  python scripts/run_llm.py --set control --scenario {w['scenario']} --variant '{w['variant']}_ctrl*' --seeds {FRESH_SEEDS} --without-model")
    for sc in knee:
        print(f"  python scripts/run_llm.py --set knee --scenario {sc} --seeds {STD_SEEDS},{FRESH_SEEDS} --without-model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
