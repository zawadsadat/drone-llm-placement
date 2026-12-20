#!/usr/bin/env python
"""Image-level detector metrics from the score file alone (no image, no model).

    python scripts/score_metrics.py [--expect] [--json results/detectors/score_metrics.json]

Backend, original level: recall on the test positives and false alarms on the clean test images at the
threshold of configs/tables/backend_threshold.yaml, and AUROC of the score. Onboard: AUROC of the score on
the original image. The same on the validation split, and the compression ladder on test (positives detected
and mean size per level). --expect compares the test numbers with the values of the study and exits 1 if
one differs.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_score_file import read_scores  # noqa: E402
from scripts.common import LEVELS, SCORES  # noqa: E402
from scripts.detector_utils import auroc  # noqa: E402
from sim.detector import backend_threshold  # noqa: E402

EXPECTED = {"backend_detected": 87, "test_positives": 103, "backend_false_alarms": 5, "test_clean": 97,
            "backend_recall": 0.845, "backend_auroc": 0.966, "onboard_auroc": 0.904}


def metrics(rows: list[dict], split: str, thr: float) -> dict:
    d = [r for r in rows if r["split"] == split]
    pos, neg = [r for r in d if r["label"] == 1], [r for r in d if r["label"] == 0]
    labels = [r["label"] for r in d]
    tp, fp = sum(r["backend_score_original"] >= thr for r in pos), sum(r["backend_score_original"] >= thr for r in neg)
    return {"images": len(d), "positives": len(pos), "clean": len(neg), "backend_threshold": thr,
            "backend_detected": tp, "backend_recall": tp / len(pos), "backend_false_alarms": fp, "backend_false_alarm_rate": fp / len(neg),
            "backend_auroc": auroc([r["backend_score_original"] for r in d], labels), "onboard_auroc": auroc([r["onboard_score"] for r in d], labels),
            "ladder": [{"level": lv, "detected": sum(r[f"backend_score_{lv}"] >= thr for r in pos), "positives": len(pos),
                        "false_alarms": sum(r[f"backend_score_{lv}"] >= thr for r in neg), "mean_size_mb": statistics.fmean(r[f"size_mb_{lv}"] for r in d)}
                       for lv in LEVELS]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--expect", action="store_true", help="exit 1 unless the test numbers are those of the study")
    ap.add_argument("--json", type=Path, default=None, help="also write the numbers to this file")
    args = ap.parse_args()
    rows, thr = read_scores(args.scores), backend_threshold()
    res = {s: metrics(rows, s, thr) for s in ("test", "val")}
    for s, name in (("test", "test"), ("val", "validation")):
        m = res[s]
        print(f"{name}: backend recall {m['backend_recall']:.3f} ({m['backend_detected']} of {m['positives']}), false alarms {m['backend_false_alarms']} of "
              f"{m['clean']}, backend AUROC {m['backend_auroc']:.3f}, onboard AUROC {m['onboard_auroc']:.3f} (threshold {thr})")
    print("test ladder: " + "; ".join(f"{x['level']} {x['detected']}/{x['positives']}, {x['mean_size_mb']:.3f} MB" for x in res["test"]["ladder"]))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=1))
    if args.expect:
        t = res["test"]
        got = {"backend_detected": t["backend_detected"], "test_positives": t["positives"], "backend_false_alarms": t["backend_false_alarms"],
               "test_clean": t["clean"], "backend_recall": round(t["backend_recall"], 3), "backend_auroc": round(t["backend_auroc"], 3),
               "onboard_auroc": round(t["onboard_auroc"], 3)}
        bad = {k: (got[k], v) for k, v in EXPECTED.items() if got[k] != v}
        print("expected values: " + ("all met" if not bad else f"NOT met (found, expected): {bad}"))
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
