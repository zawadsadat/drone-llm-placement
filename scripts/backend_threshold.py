#!/usr/bin/env python
"""Backend decision threshold: the highest threshold with validation recall of at least 0.95.

    python scripts/backend_threshold.py            write configs/tables/backend_threshold.yaml
    python scripts/backend_threshold.py --check    recompute it and compare with the file

The rule uses the validation positives of the score file at the original level: with n positives and
k = ceil(0.95 x n), the threshold is the k-th highest backend score among them. A detection is a score
of at least the threshold, so exactly the k highest-scoring positives (and ties) are detected.
Test images are not read.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_score_file import read_scores  # noqa: E402
from scripts.common import SCORES, TABLES_DIR, VAL_RECALL_TARGET  # noqa: E402

HEAD = ("# Backend decision threshold: a detection is a largest box confidence of at least `threshold`.\n"
        "# k = ceil(0.95 x validation positives); the threshold is the k-th highest validation positive score.\n"
        "# Written by scripts/backend_threshold.py; do not edit by hand.\n")


def threshold_from(rows: list[dict], target: float = VAL_RECALL_TARGET) -> dict:
    val = [r for r in rows if r["split"] == "val"]
    pos = sorted((r["backend_score_original"] for r in val if r["label"] == 1), reverse=True)
    neg = [r["backend_score_original"] for r in val if r["label"] == 0]
    k = math.ceil(target * len(pos) - 1e-9)
    thr = pos[k - 1]
    tp, fp = sum(s >= thr for s in pos), sum(s >= thr for s in neg)
    assert tp / len(pos) >= target
    higher = [s for s in pos if s > thr]
    return {"rule": f"the highest threshold at which the backend's recall on the validation split, at the original level, is at least {target}",
            "validation_recall_target": target, "validation_positives": len(pos), "k": k, "threshold": thr,
            "validation_recall_at_threshold": tp / len(pos), "next_higher_positive_score": min(higher) if higher else None,
            "validation_recall_just_above": len(higher) / len(pos),
            "validation_at_threshold": {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / len(pos), "accuracy": (tp + len(neg) - fp) / len(val),
                                        "tp": tp, "fp": fp, "fn": len(pos) - tp, "tn": len(neg) - fp}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--out", type=Path, default=TABLES_DIR / "backend_threshold.yaml")
    ap.add_argument("--check", action="store_true", help="compare with the file instead of writing it")
    args = ap.parse_args()
    t = threshold_from(read_scores(args.scores))
    print(f"backend threshold {t['threshold']!r}: validation recall {t['validation_at_threshold']['tp']}/{t['validation_positives']}, "
          f"validation false alarms {t['validation_at_threshold']['fp']}")
    if args.check:
        have = yaml.safe_load(args.out.read_text())
        same = all(have.get(k) == t[k] for k in ("validation_positives", "k", "threshold", "next_higher_positive_score")) and \
            all(have["validation_at_threshold"][k] == t["validation_at_threshold"][k] for k in ("tp", "fp", "fn", "tn"))
        print(f"{args.out.name}: {'the same' if same else 'DIFFERENT'}")
        return 0 if same else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(HEAD + yaml.safe_dump(t, sort_keys=False))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
