#!/usr/bin/env python
"""Evaluate models/backend.pt and models/onboard.pt on the test split.

    python scripts/detectors_eval.py [--root DATASET] [--device 0]

Writes results/detectors/eval.json with, per model:
  - detection mAP@50 and mAP@50:95 on test (and AP50 per class);
  - image-level AUROC on test and on validation, with score = largest box confidence;
  - inference time per image on one GPU at the model's image size, batch 1 (fp32 and fp16).
The backend's decision threshold and its recall and false alarms at that threshold come from the
score file (scripts/backend_threshold.py, scripts/score_metrics.py).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import DATA_ROOT, RESULTS  # noqa: E402
from scripts.detector_utils import MODELS_DIR, auroc, device_arg, recipe, write_data_yaml  # noqa: E402
from sim.dataset import load_split  # noqa: E402


def image_scores(model, items, imgsz: int, device, conf: float, batch: int = 16) -> np.ndarray:
    paths = [str(p) for p, _ in items]
    out = []
    for r in model.predict(source=paths, imgsz=imgsz, conf=conf, device=device, batch=batch,
                           stream=True, verbose=False, quantize="fp16"):
        out.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
    assert len(out) == len(paths)
    return np.array(out)


def time_inference(model, items, imgsz: int, device, half: bool, n_warmup: int = 10) -> dict[str, float]:
    import torch

    paths = [str(p) for p, _ in items]
    q = "fp16" if half else "fp32"
    for p in paths[:n_warmup]:
        model.predict(p, imgsz=imgsz, device=device, verbose=False, quantize=q)
    wall, pre, inf, post = [], [], [], []
    for p in paths:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = model.predict(p, imgsz=imgsz, device=device, verbose=False, quantize=q)[0]
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1000.0)
        pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    return {
        "precision": q, "n_images": len(paths), "batch": 1, "imgsz": imgsz,
        "wall_ms_mean": statistics.mean(wall), "wall_ms_median": statistics.median(wall),
        "preprocess_ms_mean": statistics.mean(pre), "inference_ms_mean": statistics.mean(inf),
        "postprocess_ms_mean": statistics.mean(post),
    }


def evaluate(name: str, weights: Path, data_yaml: str, root: Path, device, out_dir: Path, rec: dict) -> dict:
    import torch
    from ultralytics import YOLO

    imgsz, conf = int(rec["models"][name]["imgsz"]), float(rec["predict"]["conf"])
    model = YOLO(str(weights))
    val_items, test_items = load_split("val", root), load_split("test", root)

    det = model.val(data=data_yaml, split="test", imgsz=imgsz, batch=16, device=device,
                    plots=False, verbose=False, project=str(out_dir), name=f"{name}_test", exist_ok=True)
    names = det.names
    detection = {
        "split": "test", "imgsz": imgsz,
        "mAP50": float(det.box.map50), "mAP50_95": float(det.box.map),
        "precision": float(det.box.mp), "recall": float(det.box.mr),
        "per_class_AP50": {names[int(i)]: float(v) for i, v in zip(det.ap_class_index, det.box.ap50)},
        "per_class_AP50_95": {names[int(i)]: float(v) for i, v in enumerate(det.box.maps)},
    }

    val_scores = image_scores(model, val_items, imgsz, device, conf)
    test_scores = image_scores(model, test_items, imgsz, device, conf)
    val_labels = np.array([l for _, l in val_items]); test_labels = np.array([l for _, l in test_items])
    image_level = {
        "score": f"largest box confidence (0 if no box at conf >= {conf})",
        "test_auroc": auroc(test_scores, test_labels), "val_auroc": auroc(val_scores, val_labels),
        "n_val": len(val_items), "n_test": len(test_items),
        "test_positives": int(test_labels.sum()), "val_positives": int(val_labels.sum()),
    }
    timing = {
        "gpu": torch.cuda.get_device_name(0),
        "fp32": time_inference(model, test_items, imgsz, device, half=False),
        "fp16": time_inference(model, test_items, imgsz, device, half=True),
    }
    return {"weights": f"{weights.parent.name}/{weights.name}", "imgsz": imgsz, "detection": detection,
            "image_level": image_level, "inference_time_single_gpu": timing}


def main() -> int:
    rec = recipe()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_ROOT, help="dataset folder (holds images/ and labels/)")
    ap.add_argument("--data", default=None, help="Ultralytics data file; written from --root when not given")
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS / "detectors")
    ap.add_argument("--device", default="0")
    ap.add_argument("--models", nargs="+", default=list(rec["models"]), choices=list(rec["models"]))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.data or str(write_data_yaml(args.root, args.out / "bfd_uav2k.yaml"))

    report = {"splits": {"metrics": "test", "auroc": ["test", "val"]}, "models": {}}
    for name in args.models:
        report["models"][name] = evaluate(name, args.models_dir / f"{name}.pt", data, args.root, device_arg(args.device), args.out, rec)
        (args.out / "eval.json").write_text(json.dumps(report, indent=2))
        print(f"[eval] {name} done", flush=True)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
