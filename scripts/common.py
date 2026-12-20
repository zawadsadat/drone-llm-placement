"""Paths, constants and small helpers shared by the scripts."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("RESULTS_DIR") or REPO / "results")        # every record and table is written below this folder
DATA_DIR = Path(os.environ.get("BFD_UAV2K_DIR") or REPO / "data" / "bfd_uav2k")
DATA_ROOT = DATA_DIR / "extracted" / "BFD-UAV2K-exact-dedup-r1"
SCORES = REPO / "data" / "scores" / "image_scores.csv"
TABLES_DIR = REPO / "configs" / "tables"

HF_REPO = "RealUAV-SD/UAV2K"
HF_REVISION = "f735a95bc524cea2dae9a8318708ede925c14829"
ZIP_NAME = "BFD-UAV2K.zip"
ZIP_SHA256 = "ed857ab1d8d43326eb02a31ef8f9ace7f81dc9859b4186acc4cc94ba38a9d610"
ZIP_BYTES = 7016056659

VAL_RECALL_TARGET = 0.95                                 # backend threshold: the highest threshold with validation recall >= this
LEVELS = ("original", "near_lossless", "knee", "lossy", "minimal")

LINKS = ("good", "normal", "poor", "none")
STRESS = ("low_battery", "poor_tight", "none_tight")
SCENARIOS = LINKS + STRESS
LLM_SCENARIOS = ("good", "normal", "poor", "low_battery")
STD_SEEDS, FRESH_SEEDS, DEV_SEEDS = "0-29", "200-229", "100-129"
MODELS = {"g2b": "ibm-granite/granite-3.1-2b-instruct", "l3b": "meta-llama/Llama-3.2-3B-Instruct", "g8b": "ibm-granite/granite-3.1-8b-instruct"}
MODEL_NAME = {k: v.split("/")[1] for k, v in MODELS.items()}
MODEL_LABEL = {"g2b": "Granite 2B", "l3b": "Llama 3B", "g8b": "Granite 8B"}
GATE_P = 0.1                                             # the adviser is asked only about images with P(defect) >= this
T, E, C = "timely_weighted_recall", "weighted_recall", "coverage_fraction"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def seeds_of(spec: str) -> list[int]:
    """"0-29,200-229" -> the list of seeds."""
    return [s for part in spec.split(",") for s in range(int(part.split("-")[0]), int(part.split("-")[1]) + 1)]


def load_runs(d: Path) -> dict[int, dict]:
    """{seed: metrics} of one run group (a folder of seed<N>.json files)."""
    out = {}
    for f in Path(d).glob("seed*.json"):
        try:
            out[int(f.stem[4:])] = json.loads(f.read_text())["metrics"]
        except Exception:  # noqa: BLE001 - a file still being written
            continue
    return out


def ci(xs: list[float]) -> tuple[float, float]:
    """Mean and half-width of the 95% Student t interval."""
    from scipy import stats
    xs = [float(x) for x in xs]
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    return m, float(stats.t.ppf(0.975, len(xs) - 1)) * sd / len(xs) ** 0.5


def paired(a: dict, b: dict, key: str = T, seeds=None) -> list[float]:
    """Differences a - b of one metric over the seeds both run groups hold."""
    ks = sorted(set(a) & set(b)) if seeds is None else [s for s in seeds if s in a and s in b]
    return [float(a[s][key]) - float(b[s][key]) for s in ks]
