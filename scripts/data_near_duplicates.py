#!/usr/bin/env python
"""Search for perceptual near-duplicates (resized, re-encoded or cropped copies) between the
training split and the validation and test splits, and inside the test split. Reports counts and
lists the pairs. Nothing is removed.

The definition is strict: a pair counts only when one image is, pixel for pixel, a copy of (part of)
the other up to scale, small rotation and re-encoding. Two photographs of the same wall from slightly
different positions are not near-duplicates; they are listed separately as "same scene".

Every image is read as greyscale and resized so its long side is 1024 px. A pair is a
near-duplicate if route W or route G holds.

  W (whole image)  the 64-bit DCT perceptual hashes differ in at most PHASH_MAX_HAMMING bits AND
                   the zero-mean normalised cross-correlation (NCC) of the two images, both
                   resized to 128 x 128, is at least NCC_MIN.
  G (geometric)    ORB features (ORB_FEATURES per image, ratio test RATIO) give a similarity
                   transform (RANSAC, RANSAC_PX px) with at least MIN_INLIERS inliers, rotation
                   within MAX_ROT_DEG degrees and scale within SCALE_RANGE; the overlap covers at
                   least MIN_OVERLAP of the smaller image; AND the NCC of the two images on the
                   overlap, after warping one onto the other, at half that resolution, is at
                   least NCC_MIN.

Listed but not counted: pairs that pass the perceptual-hash test or the geometric test and fail
the NCC test ("same scene, not a copy").

All pairs are compared (no sampling): 1,600 training images against every validation and test
image, and every pair of test images.

Self-test (reported, not used to set a threshold): copies made by this script from a seeded random
sample of training images (downscaled and re-encoded, cropped, cropped and downscaled) must be
found, and the next image by file name of the same building (a different photograph) must not.

Known limit: a cropped copy of an image with very little texture can give too few ORB matches
and be missed by route G; route W does not see crops.

    python scripts/data_near_duplicates.py --workers 2

Writes results/data/near_duplicates.json and near_duplicates.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import DATA_ROOT, RESULTS  # noqa: E402
from sim.dataset import building_id, load_split  # noqa: E402

# ---- definition of a near-duplicate (see the module docstring) ------------------------------
LONG_SIDE = 1024
PHASH_MAX_HAMMING = 10
NCC_MIN = 0.95
ORB_FEATURES = 1000
RATIO = 0.75
RANSAC_PX = 3.0
MIN_INLIERS = 25
MAX_ROT_DEG = 3.0
SCALE_RANGE = (0.25, 4.0)
MIN_OVERLAP = 0.20
SELFTEST_N = 60
SELFTEST_SEED = 20261205
# ---------------------------------------------------------------------------------------------

_F: dict = {}        # per-process feature store: key -> {"g": grey 1024, "des": ..., "kp": ..., "ph": int, "v": unit vector}


def read_grey(path: str):
    import cv2

    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if g is None:
        raise OSError(f"cannot read {path}")
    return shrink(g)


def shrink(g):
    import cv2

    h, w = g.shape
    s = LONG_SIDE / max(h, w)
    return cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else g


def features(g) -> dict:
    import cv2

    small = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:8, :8].flatten()
    bits = d > np.median(d[1:])
    ph = int("".join("1" if b else "0" for b in bits), 2)
    v = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    v -= v.mean()
    n = float(np.linalg.norm(v))
    v = v / n if n > 0 else v
    kp, des = cv2.ORB_create(nfeatures=ORB_FEATURES).detectAndCompute(g, None)
    pts = np.array([k.pt for k in kp], dtype=np.float32) if kp else np.zeros((0, 2), np.float32)
    return {"g": g, "ph": ph, "v": v, "pts": pts, "des": des}


def load_feature(a: tuple[str, str]) -> tuple[str, dict]:
    key, path = a
    return key, features(read_grey(path))


def ncc(a, b, mask=None) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    if a.size < 100:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


def geometric(fa: dict, fb: dict) -> dict | None:
    """Similarity transform a -> b from ORB matches, or None."""
    import cv2

    if fa["des"] is None or fb["des"] is None or len(fa["des"]) < MIN_INLIERS or len(fb["des"]) < MIN_INLIERS:
        return None
    good = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(fa["des"], fb["des"], k=2)
            if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    pa = fa["pts"][[m.queryIdx for m in good]]
    pb = fb["pts"][[m.trainIdx for m in good]]
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX)
    if M is None or inl is None or int(inl.sum()) < MIN_INLIERS:
        return None
    scale = math.hypot(M[0, 0], M[1, 0])
    rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    if not (SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]) or abs(rot) > MAX_ROT_DEG:
        return None
    hb, wb = fb["g"].shape
    ha, wa = fa["g"].shape
    warped = cv2.warpAffine(fa["g"], M, (wb, hb), flags=cv2.INTER_LINEAR)
    cover = cv2.warpAffine(np.full((ha, wa), 255, np.uint8), M, (wb, hb), flags=cv2.INTER_NEAREST) > 0
    overlap = float(cover.sum()) / min(hb * wb, ha * wa * scale * scale)
    half = lambda x: cv2.resize(x, (max(1, wb // 2), max(1, hb // 2)), interpolation=cv2.INTER_AREA)  # noqa: E731
    c = ncc(half(warped), half(fb["g"]), half(cover.astype(np.uint8) * 255) > 254)
    return {"inliers": int(inl.sum()), "scale": scale, "rotation_deg": rot, "overlap": overlap, "ncc_aligned": c}


def compare(fa: dict, fb: dict, ncc_whole: float | None = None) -> dict | None:
    """Full test of one pair. None when neither the hash nor the geometric test fires."""
    ham = bin(fa["ph"] ^ fb["ph"]).count("1")
    w = float(fa["v"] @ fb["v"]) if ncc_whole is None else ncc_whole
    geo = geometric(fa, fb)
    geo_ok = geo is not None and geo["overlap"] >= MIN_OVERLAP
    if ham > PHASH_MAX_HAMMING and not geo_ok:
        return None
    route_w = ham <= PHASH_MAX_HAMMING and w >= NCC_MIN
    route_g = geo_ok and geo["ncc_aligned"] >= NCC_MIN
    return {"phash_hamming": ham, "ncc_whole": w, **(geo or {}), "route": ("W" if route_w else "") + ("G" if route_g else ""),
            "near_duplicate": bool(route_w or route_g)}


def _row(a: tuple[str, list[str]]) -> list[dict]:
    q, refs = a
    out = []
    fq = _F[q]
    for r in refs:
        res = compare(fq, _F[r])
        if res is not None:
            out.append({"a": q, "b": r, **res})
    return out


def selftest(train_items: list) -> dict:
    """Copies made here from training images must be found; the neighbouring photograph must not."""
    import cv2

    rng = np.random.default_rng(SELFTEST_SEED)
    names = [p for p, _ in train_items]
    pick = [names[i] for i in sorted(rng.choice(len(names), size=SELFTEST_N, replace=False).tolist())]
    by_b: dict[str, list[Path]] = {}
    for p, _ in train_items:
        by_b.setdefault(building_id(p), []).append(p)
    kinds = ("long side 1280, JPEG q50", "same size, JPEG q30", "centre crop 60% x 60%, JPEG q90", "corner crop 70% x 70%, half size, JPEG q75")
    found = {k: 0 for k in kinds}
    neighbour, neighbour_scene = 0, 0
    for p in pick:
        full = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        h, w = full.shape
        base = features(shrink(full))

        def enc(img, q):
            return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_GRAYSCALE)

        s = 1280 / max(h, w)
        copies = [enc(cv2.resize(full, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), 50), enc(full, 30),
                  enc(full[int(0.2 * h):int(0.8 * h), int(0.2 * w):int(0.8 * w)], 90),
                  enc(cv2.resize(full[:int(0.7 * h), :int(0.7 * w)], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 75)]
        for k, c in zip(kinds, copies):
            r = compare(features(shrink(c)), base)
            found[k] += int(bool(r and r["near_duplicate"]))
        sib = sorted(by_b[building_id(p)])
        nxt = sib[(sib.index(p) + 1) % len(sib)]
        if nxt == p:
            continue
        r = compare(features(read_grey(str(nxt))), base)
        neighbour += int(bool(r and r["near_duplicate"]))
        neighbour_scene += int(r is not None and not r["near_duplicate"])
    return {"n": SELFTEST_N, "seed": SELFTEST_SEED, "copies_found": found, "neighbour_flagged_near_duplicate": neighbour,
            "neighbour_same_scene_only": neighbour_scene}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_ROOT, help="dataset folder (holds images/ and labels/)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=RESULTS / "data")
    args = ap.parse_args()
    import cv2

    cv2.setNumThreads(1)
    items = {s: load_split(s, args.root) for s in ("train", "val", "test")}
    paths = {f"{s}/{p.stem}": str(p) for s in ("train", "val", "test") for p, _ in items[s]}
    with Pool(args.workers) as pool:
        feats = dict(pool.imap_unordered(load_feature, list(paths.items()), chunksize=8))
    keys = {s: sorted(k for k in feats if k.startswith(s + "/")) for s in ("train", "val", "test")}
    print({s: len(v) for s, v in keys.items()}, "images with features", flush=True)

    tasks = [(q, keys["train"]) for q in keys["val"] + keys["test"]]
    tasks += [(q, keys["test"][i + 1:]) for i, q in enumerate(keys["test"][:-1])]
    _F.update(feats)                     # workers are forked after this line and share the features
    with Pool(args.workers) as pool:
        hits = [h for row in pool.imap_unordered(_row, tasks, chunksize=4) for h in row]

    def which(h: dict) -> str:
        a, b = h["a"].split("/")[0], h["b"].split("/")[0]
        return "within test" if a == b == "test" else f"training vs {'validation' if a == 'val' else 'test'}"

    comps = ("training vs validation", "training vs test", "within test")
    summary = {}
    for c in comps:
        hs = [h for h in hits if which(h) == c]
        nd = [h for h in hs if h["near_duplicate"]]
        imgs = {h["a"] for h in nd} | ({h["b"] for h in nd} if c == "within test" else set())
        n_eval = len(keys["val"]) if "validation" in c else len(keys["test"])
        summary[c] = {"pairs_compared": (len(keys["train"]) * n_eval) if "training" in c else n_eval * (n_eval - 1) // 2,
                      "near_duplicate_pairs": len(nd), "evaluation_images_involved": len(imgs), "evaluation_images": n_eval,
                      "share": len(imgs) / n_eval, "same_scene_pairs": len(hs) - len(nd)}
    st = selftest(items["train"])
    const = {k: globals()[k] for k in ("LONG_SIDE", "PHASH_MAX_HAMMING", "NCC_MIN", "ORB_FEATURES", "RATIO", "RANSAC_PX", "MIN_INLIERS",
                                         "MAX_ROT_DEG", "SCALE_RANGE", "MIN_OVERLAP")}
    args.out.mkdir(parents=True, exist_ok=True)
    hits.sort(key=lambda h: (comps.index(which(h)), not h["near_duplicate"], h["a"], h["b"]))
    (args.out / "near_duplicates.json").write_text(json.dumps({"constants": const, "summary": summary,
                                                               "selftest": st, "pairs": [{**h, "comparison": which(h)} for h in hits]}, indent=1))

    def line(h: dict) -> str:
        g = (f"{h['inliers']} | {h['scale']:.3f} | {h['rotation_deg']:+.2f} | {h['overlap']:.2f} | {h['ncc_aligned']:.3f}"
             if "inliers" in h else "n/a | n/a | n/a | n/a | n/a")
        return f"| {h['a']} | {h['b']} | {h['route'] or 'none'} | {h['phash_hamming']} | {h['ncc_whole']:.3f} | {g} |"

    head = ["| image | image | route | hash bits that differ | NCC, whole image | ORB inliers | scale | rotation (deg) | overlap | NCC, aligned |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    L = ["# Near-duplicate search", "",
         "Definition and thresholds: scripts/data_near_duplicates.py. "
         "A near-duplicate is a resized, re-encoded or cropped copy of another image. Two photographs of the same wall are not; "
         "they are listed as \"same scene\". Nothing is removed.", "",
         f"Thresholds: hash distance at most {PHASH_MAX_HAMMING} of 64 bits; NCC at least {NCC_MIN}; at least {MIN_INLIERS} ORB inliers "
         f"({ORB_FEATURES} features, ratio {RATIO}, RANSAC {RANSAC_PX} px); rotation within {MAX_ROT_DEG} degrees; scale {SCALE_RANGE[0]} to "
         f"{SCALE_RANGE[1]}; overlap at least {MIN_OVERLAP:.0%} of the smaller image. All pairs are compared.", "",
         "| comparison | pairs compared | near-duplicate pairs | evaluation images with a near-duplicate | of | share | same-scene pairs (not counted) |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for c in comps:
        s = summary[c]
        L.append(f"| {c} | {s['pairs_compared']:,} | {s['near_duplicate_pairs']} | {s['evaluation_images_involved']} | {s['evaluation_images']} | "
                 f"{s['share']:.1%} | {s['same_scene_pairs']} |")
    L += ["", "## Self-test of the search", "",
          f"{st['n']} training images, seeded sample. Copies made by the script must be found; the next photograph of the same building must not.", "",
          "| made-up copy | found |", "|---|---:|"]
    L += [f"| {k} | {v}/{st['n']} |" for k, v in st["copies_found"].items()]
    L += [f"| next image by file name, same building (a different photograph) | {st['neighbour_flagged_near_duplicate']}/{st['n']} flagged; "
          f"{st['neighbour_same_scene_only']} listed as same scene only |", ""]
    for c in comps:
        nd = [h for h in hits if which(h) == c and h["near_duplicate"]]
        L += [f"## Near-duplicate pairs: {c} ({len(nd)})", ""] + (head + [line(h) for h in nd] if nd else ["None."]) + [""]
    for c in comps:
        sc = [h for h in hits if which(h) == c and not h["near_duplicate"]]
        show = sorted(sc, key=lambda h: -max(h["ncc_whole"], h.get("ncc_aligned", 0.0)))[:40]
        L += [f"## Same scene, not a copy: {c} ({len(sc)}{', the 40 closest shown; all in near_duplicates.json' if len(sc) > 40 else ''})", ""]
        L += (head + [line(h) for h in show] if show else ["None."]) + [""]
    (args.out / "near_duplicates.md").write_text("\n".join(L))
    print("\n".join(L[:30]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
