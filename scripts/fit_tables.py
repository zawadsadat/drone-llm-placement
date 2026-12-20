#!/usr/bin/env python
"""Fitted tables of the simulator and the planner, from the score file and the compression sweep.

    python scripts/fit_tables.py            write the tables
    python scripts/fit_tables.py --check    recompute them from the score file and compare with the files

configs/tables/recall_table.yaml      the planner's recall model, from the validation positives only. For each
                                      compression level L:
                                          marginal     r_L    = hits_L / n_pos
                                          conditional  r_L|b  = (hits_{L,b} + m * r_L) / (n_b + m)
                                      b is the bin of the image's calibrated onboard probability (p < 0.1,
                                      0.1 <= p <= 0.5, p > 0.5), hits are backend detections at the threshold of
                                      configs/tables/backend_threshold.yaml, and m = 10 pseudo-images shrinks every
                                      cell toward its level's marginal recall (an assumption, not fitted).
configs/tables/compression_curve.yaml the measured sweep on the test split: recall, false alarms and size per level
                                      (needs results/detectors/sweep_test.csv; with --check the five ladder
                                      levels are recomputed from the score file).
results/detectors/size_constants.yaml image.full_mb and compression.size_ratio of configs/default.yaml: the mean
                                      size of the original validation images, and per level the mean over
                                      validation images of size(level) / size(original).
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_score_file import read_scores  # noqa: E402
from scripts.common import LEVELS, RESULTS, SCORES, TABLES_DIR  # noqa: E402
from scripts.detector_utils import ladder, level_key  # noqa: E402
from sim.dataset import CLASSES  # noqa: E402
from sim.detector import backend_threshold  # noqa: E402
from sim.resources import load_config  # noqa: E402

BIN_EDGES = (0.1, 0.5)
BIN_NAMES = ("p < 0.1", "0.1 <= p <= 0.5", "p > 0.5")
PRIOR_STRENGTH = 10.0


def score_bin(p: float) -> int:
    return 0 if p < BIN_EDGES[0] else (1 if p <= BIN_EDGES[1] else 2)


def recall_table(rows: list[dict], thr: float) -> dict:
    val = [r for r in rows if r["split"] == "val"]
    pos = [r for r in val if r["label"] == 1]
    bins = [score_bin(r["onboard_p_defect"]) for r in pos]
    out = {"split": "val", "n_images": len(val), "n_positive": len(pos),
           "bins": {"variable": "calibrated P(defect | onboard score), configs/tables/onboard_calibration.yaml",
                    "edges": list(BIN_EDGES), "names": list(BIN_NAMES), "n_positive_per_bin": [bins.count(b) for b in range(3)]},
           "prior_strength": PRIOR_STRENGTH,
           "formula": "conditional = (hits_in_bin + prior_strength * marginal) / (n_in_bin + prior_strength)",
           "levels": {}}
    for lv in LEVELS:
        hit = [r[f"backend_score_{lv}"] >= thr for r in pos]
        hits, n = sum(hit), len(pos)
        marg = hits / n
        cells = []
        for b in range(3):
            kb, nb = sum(h for h, x in zip(hit, bins) if x == b), bins.count(b)
            cells.append({"n": nb, "hits": kb, "raw": (kb / nb) if nb else None, "shrunk": (kb + PRIOR_STRENGTH * marg) / (nb + PRIOR_STRENGTH)})
        out["levels"][lv] = {"marginal": marg, "hits": hits, "n": n, "mean_size_mb": statistics.fmean(r[f"size_mb_{lv}"] for r in val),
                             "conditional": [c["shrunk"] for c in cells], "cells": cells}
    return out


def size_constants(rows: list[dict]) -> dict:
    val = [r for r in rows if r["split"] == "val"]
    full = statistics.fmean(r["size_mb_original"] for r in val)
    ratio = {lv: statistics.fmean(r[f"size_mb_{lv}"] / r["size_mb_original"] for r in val) for lv in LEVELS[1:]}
    return {"source": "validation images of the score file: mean original size, and mean over images of size(level) / size(original)",
            "full_mb": round(full, 2), "size_ratio": {k: round(v, 4) for k, v in ratio.items()}, "unrounded": {"full_mb": full, "size_ratio": ratio}}


def curve_level(recs: list[dict], base_size: dict[str, float], ref_recall: float, thr: float, ls: int, q: int) -> dict:
    """recs: {image_id, label, classes, size_mb, backend_score} of one level, every test image."""
    pos, neg = [r for r in recs if r["label"] == 1], [r for r in recs if r["label"] == 0]
    tp, fp = sum(r["backend_score"] >= thr for r in pos), sum(r["backend_score"] >= thr for r in neg)
    recall = tp / len(pos)
    per_class = {}
    for c in CLASSES:
        sub = [r for r in pos if c in r["classes"].split(";")]
        per_class[c] = {"n_images": len(sub), "recall": (sum(r["backend_score"] >= thr for r in sub) / len(sub)) if sub else None}
    return {"long_side": int(ls), "quality": int(q), "recall": recall, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "false_positive_rate": fp / len(neg), "tp": tp, "fp": fp, "fn": len(pos) - tp, "tn": len(neg) - fp,
            "mean_size_mb": statistics.fmean(r["size_mb"] for r in recs), "median_size_mb": statistics.median(r["size_mb"] for r in recs),
            "mean_size_ratio": statistics.fmean(r["size_mb"] / base_size[r["image_id"]] for r in recs),
            "accuracy_factor": (recall / ref_recall) if ref_recall else None,
            "mean_backend_score_positives": statistics.fmean(r["backend_score"] for r in pos), "recall_by_class": per_class}


def curve(by_level: dict[tuple[int, int], list[dict]], original: tuple[int, int], thr: float) -> dict:
    base = by_level[original]
    base_size = {r["image_id"]: r["size_mb"] for r in base}
    bpos = [r for r in base if r["label"] == 1]
    ref_recall = sum(r["backend_score"] >= thr for r in bpos) / len(bpos)
    return {"description": "Backend detector (YOLOv8m, imgsz 1280) image-level performance on BFD-UAV2K test images downscaled "
                           "(Pillow LANCZOS to long_side px, never upscaled) and JPEG re-encoded at quality. Level "
                           f"{level_key(*original)} is the original file. accuracy_factor a(k) = recall(level) / recall(original).",
            "split": "test", "n_images": len(base), "n_positive": len(bpos), "n_negative": len(base) - len(bpos),
            "score": "max box confidence at conf>=0.001", "threshold_backend": thr, "threshold_source": "configs/tables/backend_threshold.yaml",
            "reencode": "PIL resize(LANCZOS) if long_side < max(w,h); save(JPEG, quality, subsampling=original)",
            "original": {"long_side": original[0], "quality": original[1]},
            "long_sides": sorted({ls for ls, _ in by_level}, reverse=True), "qualities": sorted({q for _, q in by_level}, reverse=True),
            "levels": {level_key(ls, q): curve_level(recs, base_size, ref_recall, thr, ls, q) for (ls, q), recs in by_level.items()}}


def levels_from_scores(rows: list[dict], lad: list[tuple[str, int, int]]) -> dict[tuple[int, int], list[dict]]:
    test = [r for r in rows if r["split"] == "test"]
    return {(ls, q): [{"image_id": r["image_id"], "label": r["label"], "classes": r["classes"], "size_mb": r[f"size_mb_{name}"],
                       "backend_score": r[f"backend_score_{name}"]} for r in test] for name, ls, q in lad}


def levels_from_sweep(path: Path) -> dict[tuple[int, int], list[dict]]:
    out: dict[tuple[int, int], list[dict]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault((int(r["long_side"]), int(r["quality"])), []).append(
                {"image_id": r["image_id"], "label": int(r["label"]), "classes": r["classes"], "size_mb": float(r["size_mb"]),
                 "backend_score": float(r["backend_score"])})
    return out


def differences(a, b, where: str = "", tol: float = 1e-9) -> list[str]:
    """Paths at which two nested structures differ (numbers within `tol` count as equal)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b), key=str) for d in
                ([f"{where}/{k}: only in one"] if k not in a or k not in b else differences(a[k], b[k], f"{where}/{k}", tol))]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{where}[{i}]", tol)]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return [] if abs(float(a) - float(b)) <= tol else [f"{where}: {a} against {b}"]
    return [] if a == b else [f"{where}: {a!r} against {b!r}"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--sweep-test", type=Path, default=RESULTS / "detectors" / "sweep_test.csv")
    ap.add_argument("--check", action="store_true", help="compare with the files instead of writing them")
    args = ap.parse_args()
    cfg = load_config()
    lad = ladder(cfg)
    rows, thr = read_scores(args.scores), backend_threshold()
    table, sizes = recall_table(rows, thr), size_constants(rows)
    by_level = levels_from_sweep(args.sweep_test) if args.sweep_test.is_file() else levels_from_scores(rows, lad)
    cv = curve(by_level, (lad[0][1], lad[0][2]), thr)
    in_cfg = {"full_mb": float(cfg["image"]["full_mb"]), "size_ratio": {k: float(v) for k, v in cfg["compression"]["size_ratio"].items()}}
    size_diff = differences({"full_mb": sizes["full_mb"], "size_ratio": sizes["size_ratio"]}, in_cfg, "configs/default.yaml")
    print("recall table (validation positives detected per level): " + ", ".join(f"{lv} {table['levels'][lv]['hits']}/{table['n_positive']}" for lv in LEVELS))
    print(f"size constants: full_mb {sizes['full_mb']}, size_ratio {sizes['size_ratio']}" + ("" if not size_diff else "  DIFFERENT from configs/default.yaml"))
    print("test ladder (positives detected, mean MB): " + ", ".join(
        f"{name} {cv['levels'][level_key(ls, q)]['tp']}/{cv['n_positive']} {cv['levels'][level_key(ls, q)]['mean_size_mb']:.3f}" for name, ls, q in lad))
    if args.check:
        have_t = yaml.safe_load((TABLES_DIR / "recall_table.yaml").read_text())
        have_c = yaml.safe_load((TABLES_DIR / "compression_curve.yaml").read_text())
        bad = differences(table, have_t, "recall_table.yaml") + size_diff
        bad += [d for key, lv in cv["levels"].items() for d in differences(lv, have_c["levels"].get(key), f"compression_curve.yaml/levels/{key}")]
        bad += differences(cv["threshold_backend"], have_c["threshold_backend"], "compression_curve.yaml/threshold_backend")
        print("\n".join(bad[:40]) if bad else f"the tables agree with the score file ({len(cv['levels'])} levels of the compression curve compared)")
        return 1 if bad else 0
    (TABLES_DIR / "recall_table.yaml").write_text(
        "# Planner's recall model: backend recall per compression level and bin of the calibrated onboard probability.\n"
        "# Written by scripts/fit_tables.py from the validation positives of the score file; do not edit by hand.\n" + yaml.safe_dump(table, sort_keys=False))
    out = RESULTS / "detectors"
    out.mkdir(parents=True, exist_ok=True)
    (out / "size_constants.yaml").write_text(yaml.safe_dump(sizes, sort_keys=False))
    if args.sweep_test.is_file():
        (TABLES_DIR / "compression_curve.yaml").write_text(
            "# Measured compression sweep on the test split. Written by scripts/fit_tables.py; do not edit by hand.\n" + yaml.safe_dump(cv, sort_keys=False))
    else:
        print(f"{args.sweep_test} not found: configs/tables/compression_curve.yaml is left as it is (it holds more levels than the score file)")
    print("wrote configs/tables/recall_table.yaml and results/detectors/size_constants.yaml; put full_mb and size_ratio into configs/default.yaml if they differ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
