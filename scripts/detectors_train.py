#!/usr/bin/env python
"""Train the backend (YOLOv8m at 1280 px) and the onboard (YOLOv8n at 640 px) detector with Ultralytics.

    python scripts/detectors_train.py [--root DATASET] [--devices 0,1]

The recipe is configs/detectors.yaml: COCO-pretrained weights, 60 epochs, seed 0, AMP, total batch 16
(backend) and 64 (onboard), Ultralytics defaults otherwise. Both models use the release's own split;
the kept checkpoint is Ultralytics' best.pt, chosen on the validation split. The weights are copied
to models/<name>.pt and the training curves to results/detectors/<name>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import DATA_ROOT, RESULTS  # noqa: E402
from scripts.detector_utils import MODELS_DIR, recipe, write_data_yaml  # noqa: E402


def read_results_csv(path: Path) -> list[dict[str, float]]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [{k.strip(): float(v) for k, v in r.items() if v not in (None, "")} for r in rows]


def summarize(run_dir: Path) -> dict:
    rows = read_results_csv(run_dir / "results.csv")
    key50, key5095 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
    best = max(rows, key=lambda r: r.get(key5095, 0.0))
    last = rows[-1]
    return {
        "epochs_completed": len(rows),
        "best_epoch": int(best.get("epoch", 0)),
        "best_val_mAP50": best.get(key50),
        "best_val_mAP50_95": best.get(key5095),
        "final_val_mAP50": last.get(key50),
        "final_val_mAP50_95": last.get(key5095),
        "final_val_precision": last.get("metrics/precision(B)"),
        "final_val_recall": last.get("metrics/recall(B)"),
        "final_train_box_loss": last.get("train/box_loss"),
        "final_val_box_loss": last.get("val/box_loss"),
    }


def train_one(name: str, data: str, rec: dict, epochs: int, devices: list[int], workers: int, project: Path,
              models_dir: Path, out: Path) -> dict:
    from ultralytics import YOLO

    spec, tr = rec["models"][name], rec["train"]
    t0 = time.time()
    model = YOLO(spec["weights"])
    model.train(
        data=data, epochs=epochs, imgsz=spec["imgsz"], batch=spec["batch"], device=devices,
        workers=workers, project=str(project), name=name, exist_ok=True, pretrained=True,
        amp=bool(tr["amp"]), seed=int(tr["seed"]), plots=True, verbose=True,
    )
    run_dir = project / name
    elapsed = time.time() - t0

    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "weights" / "best.pt", models_dir / f"{name}.pt")
    out_dir = out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in run_dir.iterdir():
        if f.is_file() and f.suffix in (".csv", ".png", ".jpg", ".yaml", ".json"):
            shutil.copy2(f, out_dir / f.name)

    summary = {
        "name": name, "pretrained": spec["weights"], "imgsz": spec["imgsz"], "batch_total": spec["batch"],
        "devices": devices, "epochs_requested": epochs, "train_time_s": round(elapsed, 1),
        "weights": f"{models_dir.name}/{name}.pt", **summarize(run_dir),
    }
    print(f"[train] {name}: {json.dumps(summary, indent=1)}", flush=True)
    return summary


def main() -> int:
    rec = recipe()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_ROOT, help="dataset folder (holds images/ and labels/)")
    ap.add_argument("--data", default=None, help="Ultralytics data file; written from --root when not given")
    ap.add_argument("--project", type=Path, default=RESULTS / "detectors" / "runs", help="Ultralytics run folder (fast local disk)")
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS / "detectors")
    ap.add_argument("--epochs", type=int, default=int(rec["train"]["epochs"]))
    ap.add_argument("--devices", default=",".join(str(d) for d in rec["train"]["devices"]))
    ap.add_argument("--workers", type=int, default=int(rec["train"]["workers"]))
    ap.add_argument("--models", nargs="+", default=list(rec["models"]), choices=list(rec["models"]))
    args = ap.parse_args()
    devices = [int(d) for d in args.devices.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.data or str(write_data_yaml(args.root, args.out / "bfd_uav2k.yaml"))

    summaries = {}
    for name in args.models:                      # one after the other: the onboard model starts when the backend model is done
        summaries[name] = train_one(name, data, rec, args.epochs, devices, args.workers, args.project, args.models_dir, args.out)
        (args.out / "train_summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"[train] wrote {args.out / 'train_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
