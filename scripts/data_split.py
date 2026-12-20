#!/usr/bin/env python
"""The split by building of BFD-UAV2K as the study uses it: 1,600 training, 200 validation and 200 test
images from 32, 5 and 5 buildings (42 in all); no building is in two splits.

    python scripts/data_split.py --check               check data/split/buildings.csv alone (no images needed)
    python scripts/data_split.py                       count the dataset folder and compare it with that file
    python scripts/data_split.py --write               rewrite the file from the dataset folder
    python scripts/data_split.py --exact-duplicates    also look for identical images (same decoded pixels)

data/split/buildings.csv has one row per building: building, split, images, positive, clean. An image is
positive when its YOLO label file holds at least one box. The split is the release's own
(``images/{train,val,test}``); nothing is reshuffled. A summary is written to results/data/split.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import DATA_ROOT, HF_REVISION, REPO, RESULTS  # noqa: E402
from sim.dataset import EXPECTED_COUNTS, SPLITS, building_id, dataset_available, load_split  # noqa: E402

SPLIT_FILE = REPO / "data" / "split" / "buildings.csv"
HEADER = ["building", "split", "images", "positive", "clean"]


def read_file(path: Path = SPLIT_FILE) -> list[dict]:
    with path.open(newline="") as fh:
        return [{"building": r["building"], "split": r["split"], "images": int(r["images"]), "positive": int(r["positive"]), "clean": int(r["clean"])}
                for r in csv.DictReader(fh)]


def count_folder(root: Path) -> list[dict]:
    """One row per building, counted from the image and label files of the dataset folder."""
    per: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for split in SPLITS:
        for path, label in load_split(split, root):
            c = per[(building_id(path), split)]
            c["images"] += 1
            c["positive"] += label
            c["clean"] += 1 - label
    return [{"building": b, "split": s, **{k: int(c[k]) for k in ("images", "positive", "clean")}} for (b, s), c in sorted(per.items())]


def totals(rows: list[dict]) -> dict:
    return {s: {"images": sum(r["images"] for r in rows if r["split"] == s), "positive": sum(r["positive"] for r in rows if r["split"] == s),
                "negative": sum(r["clean"] for r in rows if r["split"] == s), "buildings": sum(1 for r in rows if r["split"] == s)} for s in SPLITS}


def problems(rows: list[dict]) -> list[str]:
    """What differs from the counts of the release used by the study (sim.dataset.EXPECTED_COUNTS)."""
    out = []
    t = totals(rows)
    for s in SPLITS:
        if t[s] != EXPECTED_COUNTS[s]:
            out.append(f"{s}: {t[s]} instead of {EXPECTED_COUNTS[s]}")
    names = [r["building"] for r in rows]
    twice = sorted({b for b in names if names.count(b) > 1})
    if twice:
        out.append(f"buildings in more than one split: {twice}")
    if any(r["images"] != r["positive"] + r["clean"] for r in rows):
        out.append("a row whose images differ from positive + clean")
    return out


def pixel_hash(path: str) -> tuple[str, str]:
    """SHA-256 of "<width>x<height>:" + the RGB bytes of the decoded image."""
    from PIL import Image
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return path, hashlib.sha256(f"{rgb.size[0]}x{rgb.size[1]}:".encode() + rgb.tobytes()).hexdigest()


def exact_duplicates(root: Path, workers: int) -> dict:
    paths = [str(p) for s in SPLITS for p, _ in load_split(s, root)]
    with Pool(workers) as pool:
        hashes = pool.map(pixel_hash, paths, chunksize=8)
    groups: dict[str, list[str]] = defaultdict(list)
    for p, h in hashes:
        groups[h].append("/".join(Path(p).parts[-2:]))
    same = sorted(sorted(g) for g in groups.values() if len(g) > 1)
    across = [g for g in same if len({x.split("/")[0] for x in g}) > 1]
    return {"image_files": len(paths), "distinct_by_pixels": len(groups), "groups_of_identical_images": len(same),
            "groups_across_splits": len(across), "groups": same}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_ROOT, help="dataset folder (holds images/ and labels/)")
    ap.add_argument("--check", action="store_true", help="check data/split/buildings.csv alone; the images are not needed")
    ap.add_argument("--write", action="store_true", help="write data/split/buildings.csv from the dataset folder")
    ap.add_argument("--exact-duplicates", action="store_true", help="hash the decoded pixels of every image and report identical images")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()

    if args.check or not dataset_available(args.root):
        if not args.check:
            print(f"no dataset under {args.root}: checking {SPLIT_FILE.relative_to(REPO)} alone")
        rows = read_file()
        bad = problems(rows)
        t = totals(rows)
        print(f"{SPLIT_FILE.relative_to(REPO)}: {len(rows)} buildings; " + "; ".join(
            f"{s} {t[s]['images']} images ({t[s]['positive']} positive, {t[s]['negative']} clean) in {t[s]['buildings']} buildings" for s in SPLITS))
        print("\n".join(bad) if bad else "the split matches the release used by the study (1600/200/200 images, 42 buildings)")
        return 1 if bad else 0

    rows = count_folder(args.root)
    bad = problems(rows)
    if args.write:
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with SPLIT_FILE.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(HEADER)
            w.writerows([r[k] for k in HEADER] for r in rows)
    elif rows != read_file():
        bad.append(f"the dataset folder differs from {SPLIT_FILE.relative_to(REPO)}")
    summary = {"revision": HF_REVISION, "per_split": totals(rows), "buildings": len(rows), "per_building": rows, "problems": bad}
    if args.exact_duplicates:
        summary["exact_duplicates"] = exact_duplicates(args.root, args.workers)
        if summary["exact_duplicates"]["groups_across_splits"]:
            bad.append("identical images in more than one split")
    out = RESULTS / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_building"}, indent=1)[:3000])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
