#!/usr/bin/env python
"""Fit the onboard detector's score -> P(defect) calibration on the validation split only.

    python scripts/calibrate_onboard.py [--root DATASET] [--device 0]

Runs models/onboard.pt (640 px) on every validation image, takes score = largest box confidence
(0 if no box at conf >= 0.001), fits Platt scaling p = sigmoid(a*score + b) on the binary
image label (with Platt's smoothed targets), and prior-shifts the output from the validation class
prior to the simulator's defect rate (configs/default.yaml env.defect_rate):

    p_shift = p*w+ / (p*w+ + (1-p)*w-),   w+ = pi_target/pi_val,  w- = (1-pi_target)/(1-pi_val)

Writes configs/tables/onboard_calibration.yaml. Test images are not read.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import DATA_ROOT, TABLES_DIR  # noqa: E402
from scripts.detector_utils import MODELS_DIR, device_arg, recipe  # noqa: E402
from sim.calibration import OnboardCalibration, fit_platt  # noqa: E402
from sim.dataset import load_split  # noqa: E402
from sim.resources import load_config  # noqa: E402


def main() -> int:
    rec = recipe()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_ROOT, help="dataset folder (the validation split is used)")
    ap.add_argument("--weights", type=Path, default=MODELS_DIR / "onboard.pt")
    ap.add_argument("--out", type=Path, default=TABLES_DIR / "onboard_calibration.yaml")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    device = device_arg(args.device)
    imgsz, conf = int(rec["models"]["onboard"]["imgsz"]), float(rec["predict"]["conf"])
    pi_target = float(load_config()["env"]["defect_rate"])

    from ultralytics import YOLO

    items = load_split("val", args.root)
    labels = np.array([l for _, l in items])
    model = YOLO(str(args.weights))
    scores = []
    for r in model.predict(source=[str(p) for p, _ in items], imgsz=imgsz, conf=conf, device=device,
                           batch=16, stream=True, verbose=False, quantize="fp16" if device != "cpu" else "fp32"):
        scores.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
    scores = np.array(scores)
    pi_val = float(labels.mean())

    a, b = fit_platt(scores, labels)
    unshifted = OnboardCalibration(platt={"a": a, "b": b, "pi_fit": pi_val, "pi_target": pi_val})
    p_val = np.array([unshifted.p_defect(s) for s in scores])
    brier = float(np.mean((p_val - labels) ** 2))
    cal = OnboardCalibration(platt={"a": a, "b": b, "pi_fit": pi_val, "pi_target": pi_target})

    header = (
        "# Onboard detector calibration: largest box confidence -> P(defect).\n"
        f"# Fitted on the validation split only ({len(items)} images, {int(labels.sum())} positive) by scripts/calibrate_onboard.py.\n"
        "# Platt scaling p = sigmoid(a*score + b) with Platt's smoothed targets, then prior-shifted from the\n"
        "# validation class prior pi_fit to the simulator's defect rate pi_target (configs/default.yaml env.defect_rate):\n"
        "#   p_shift = p*w_pos / (p*w_pos + (1-p)*w_neg),\n"
        "#   w_pos = pi_target/pi_fit, w_neg = (1-pi_target)/(1-pi_fit)\n"
    )
    doc = {
        "fit_split": "val", "n_images": int(len(items)), "n_positive": int(labels.sum()),
        "model": f"{args.weights.parent.name}/{args.weights.name}", "imgsz": imgsz,
        "score": f"max box confidence at conf>={conf} (0 if no box)",
        "method": "Platt scaling (log-loss, smoothed targets) + prior shift",
        "brier_on_val_unshifted": brier,
        "platt": {"a": a, "b": b, "pi_fit": pi_val, "pi_target": pi_target,
                  "shift": "p*w_pos/(p*w_pos+(1-p)*w_neg); w_pos=pi_target/pi_fit; w_neg=(1-pi_target)/(1-pi_fit)"},
        "examples": {f"score_{s:.2f}": round(cal.p_defect(s), 4) for s in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header + yaml.safe_dump(doc, sort_keys=False))
    print(f"[calibrate] Platt a={a:.3f} b={b:.3f}, pi_val={pi_val:.3f} -> pi_target={pi_target:.3f}, "
          f"Brier(val, unshifted)={brier:.4f}; wrote {args.out}")
    print("[calibrate] shifted p at example scores:", doc["examples"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
