#!/usr/bin/env python
"""Compression sweep: run both detectors on the test and validation images at each compression level.

    python scripts/compression_ladder.py [--root DATASET] [--work SCRATCH] [--device 0]

A level is a (long side in px, JPEG quality) pair. Level (4000, 100) is the original file,
untouched. For every other level the image is downscaled with Pillow LANCZOS so that its long
side equals the level's (never upscaled), encoded as JPEG at the level's quality with the
original's chroma subsampling, and its file size is recorded. The backend model runs at its
usual image size on what it receives; the onboard model runs on the original only (the drone
analyses before it compresses). An image's score is its largest box confidence.

Test split: every level of the sweep in configs/detectors.yaml (the ladder levels of
configs/default.yaml are among them). Validation split: the five ladder levels.
Writes results/detectors/sweep_test.csv and sweep_val.csv, one row per image and level:
split, image_id, long_side, quality, size_mb, backend_score, onboard_score, label, building, classes.
scripts/build_score_file.py and scripts/fit_tables.py turn them into the score file and the fitted tables.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import DATA_ROOT, RESULTS  # noqa: E402
from scripts.detector_utils import MODELS_DIR, device_arg, ladder, level_key, max_conf, recipe, reencode  # noqa: E402
from sim.dataset import building_id, classes_in, load_split  # noqa: E402
from sim.resources import load_config  # noqa: E402

HEADER = ["split", "image_id", "long_side", "quality", "size_mb", "backend_score", "onboard_score", "label", "building", "classes"]


def sweep_levels(sw: dict) -> list[tuple[int, int]]:
    """Levels measured on the test split: the reference qualities at full resolution, then every long side at every quality."""
    o = (int(sw["original"]["long_side"]), int(sw["original"]["quality"]))
    levels = [(o[0], int(q)) for q in sw["reference_qualities"]]
    for ls in sw["long_sides"]:
        for q in sw["qualities"]:
            if (int(ls), int(q)) not in levels:
                levels.append((int(ls), int(q)))
    assert o in levels, "the original must be among the levels"
    return levels


def measure(split: str, items, root: Path, work: Path, backend, onboard, levels, original, rec: dict, device, batch: int) -> list[list]:
    conf = float(rec["predict"]["conf"])
    ids = [p.stem for p, _ in items]
    classes = [";".join(classes_in(root / "labels" / split / f"{i}.txt")) for i in ids]
    t0 = time.time()
    onboard_score = max_conf(onboard, [str(p) for p, _ in items], int(rec["models"]["onboard"]["imgsz"]), device, batch, conf)
    print(f"[sweep] {split}: onboard on {len(ids)} originals: {time.time() - t0:.0f}s", flush=True)
    rows = []
    for ls, q in levels:
        t0 = time.time()
        if (ls, q) == original:
            paths = [p for p, _ in items]
        else:
            qdir = work / split / level_key(ls, q)
            qdir.mkdir(parents=True, exist_ok=True)
            paths = []
            for p, _ in items:
                dst = qdir / p.name
                if not dst.exists():
                    reencode(p, dst, ls, q)
                paths.append(dst)
        sizes = np.array([os.path.getsize(p) for p in paths]) / 1e6
        scores = max_conf(backend, [str(p) for p in paths], int(rec["models"]["backend"]["imgsz"]), device, batch, conf)
        for i, image_id in enumerate(ids):
            rows.append([split, image_id, int(ls), int(q), repr(float(sizes[i])), repr(float(scores[i])), repr(float(onboard_score[i])),
                         int(items[i][1]), building_id(image_id), classes[i]])
        print(f"[sweep] {split} {level_key(ls, q)}: mean size {sizes.mean():.3f} MB, {time.time() - t0:.0f}s", flush=True)
    return rows


def main() -> int:
    rec = recipe()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_ROOT, help="dataset folder (holds images/ and labels/)")
    ap.add_argument("--work", type=Path, default=RESULTS / "detectors" / "reencoded", help="folder for the re-encoded JPEGs (fast local disk)")
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS / "detectors")
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=int(rec["sweep"]["batch"]))
    ap.add_argument("--limit", type=int, default=None, help="only the first N images of each split (a quick trial)")
    args = ap.parse_args()
    from ultralytics import YOLO

    device = device_arg(args.device)
    sw = rec["sweep"]
    original = (int(sw["original"]["long_side"]), int(sw["original"]["quality"]))
    lad = [(ls, q) for _, ls, q in ladder(load_config())]
    test_levels = sweep_levels(sw)
    missing = [lv for lv in lad if lv not in test_levels]
    if missing or lad[0] != original:
        print(f"the ladder levels {missing or lad[0]} are not in the sweep of configs/detectors.yaml"); return 2
    backend, onboard = YOLO(str(args.models_dir / "backend.pt")), YOLO(str(args.models_dir / "onboard.pt"))
    args.out.mkdir(parents=True, exist_ok=True)
    for split, levels in (("test", test_levels), ("val", lad)):
        items = load_split(split, args.root)
        if args.limit:
            items = items[: args.limit]
        print(f"[sweep] {split}: {len(items)} images, {len(levels)} levels {[level_key(*lv) for lv in levels]}", flush=True)
        rows = measure(split, items, args.root, args.work, backend, onboard, levels, original, rec, device, args.batch)
        with (args.out / f"sweep_{split}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(HEADER)
            w.writerows(rows)
        print(f"[sweep] wrote {args.out / f'sweep_{split}.csv'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
