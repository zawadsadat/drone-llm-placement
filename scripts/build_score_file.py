#!/usr/bin/env python
"""Build the per-image score file from the compression sweep.

    python scripts/build_score_file.py

Input: results/detectors/sweep_val.csv and sweep_test.csv (scripts/compression_ladder.py) and the onboard
calibration (configs/tables/onboard_calibration.yaml). Output: data/scores/image_scores.csv, one row per
validation and test image and no pixel:

    image_id, split, building, label, classes       label 1 = at least one annotated defect; classes joined by ";"
    onboard_score                                   onboard detector, largest box confidence on the original image
    onboard_p_defect                                the calibrated P(defect) of that score
    backend_score_<level>                           backend detector, largest box confidence on the image at that level
    size_mb_<level>                                 file size at that level, in MB (10^6 bytes)

for the five levels original, near_lossless, knee, lossy and minimal of configs/default.yaml.
The simulator reads only this file (sim/detector.py).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import LEVELS, RESULTS, SCORES, TABLES_DIR  # noqa: E402
from scripts.detector_utils import ladder  # noqa: E402
from sim.calibration import OnboardCalibration  # noqa: E402

HEADER = (["image_id", "split", "building", "label", "classes", "onboard_score", "onboard_p_defect"]
          + [f"backend_score_{lv}" for lv in LEVELS] + [f"size_mb_{lv}" for lv in LEVELS])


def score_rows(measurements: list[dict], lad: list[tuple[str, int, int]], cal: OnboardCalibration) -> list[dict]:
    """One score-file row per image from sweep rows {split, image_id, long_side, quality, size_mb, backend_score,
    onboard_score, label, building, classes}; only the ladder levels are kept."""
    name_of = {(ls, q): name for name, ls, q in lad}
    assert tuple(name for name, _, _ in lad) == LEVELS, f"the ladder of the configuration is not {LEVELS}"
    out: dict[str, dict] = {}
    for m in measurements:
        name = name_of.get((int(m["long_side"]), int(m["quality"])))
        if name is None:
            continue
        r = out.setdefault(m["image_id"], {"image_id": m["image_id"], "split": m["split"], "building": m["building"], "label": int(m["label"]),
                                           "classes": m["classes"], "onboard_score": float(m["onboard_score"])})
        if (r["split"], r["label"], r["onboard_score"]) != (m["split"], int(m["label"]), float(m["onboard_score"])):
            raise ValueError(f"{m['image_id']}: split, label or onboard score differs between levels")
        r[f"backend_score_{name}"], r[f"size_mb_{name}"] = float(m["backend_score"]), float(m["size_mb"])
    rows = sorted(out.values(), key=lambda r: (r["split"] != "val", r["image_id"]))
    for r in rows:
        lack = [c for c in HEADER if c not in r and c != "onboard_p_defect"]
        if lack:
            raise ValueError(f"{r['image_id']}: no measurement for {lack}")
        r["onboard_p_defect"] = cal.p_defect(r["onboard_score"])
    return rows


def write_scores(rows: list[dict], out: Path) -> None:
    """Floats are written with repr, so reading the file gives back the measured values exactly."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for r in rows:
            w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in HEADER])


def read_scores(path: Path = SCORES) -> list[dict]:
    """The score file as dicts with numbers converted."""
    with Path(path).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"] = int(r["label"])
        for c in HEADER[5:]:
            r[c] = float(r[c])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweeps", type=Path, default=RESULTS / "detectors", help="folder with sweep_val.csv and sweep_test.csv")
    ap.add_argument("--calibration", type=Path, default=TABLES_DIR / "onboard_calibration.yaml")
    ap.add_argument("--out", type=Path, default=SCORES)
    args = ap.parse_args()
    from sim.resources import load_config
    measurements = []
    for split in ("val", "test"):
        with (args.sweeps / f"sweep_{split}.csv").open(newline="") as fh:
            measurements += list(csv.DictReader(fh))
    rows = score_rows(measurements, ladder(load_config()), OnboardCalibration.load(args.calibration))
    write_scores(rows, args.out)
    n = {s: sum(1 for r in rows if r["split"] == s) for s in ("val", "test")}
    print(f"wrote {args.out}: {len(rows)} images ({n['val']} validation, {n['test']} test), {len(HEADER)} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
