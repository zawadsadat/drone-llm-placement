"""Measured detector table of the simulator, read from the per-image score file.

data/scores/image_scores.csv holds one row per validation and test image (no pixels):

    image_id, split, building, label, classes, onboard_score, onboard_p_defect,
    backend_score_<level>, size_mb_<level>    for level in original, near_lossless, knee, lossy, minimal

``onboard_score`` is the onboard detector's largest box confidence on the original image
(0 with no box); ``backend_score_<level>`` is the backend detector's largest box confidence on
the image delivered at that compression level. The backend detects a defect when its score is
at least the threshold of configs/tables/backend_threshold.yaml.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCORES = REPO_ROOT / "data" / "scores" / "image_scores.csv"
THRESHOLD_PATH = REPO_ROOT / "configs" / "tables" / "backend_threshold.yaml"
ORIGINAL = "original"
LEVELS = (ORIGINAL, "near_lossless", "knee", "lossy", "minimal")
ORIGINAL_LONG_SIDE = 4000
ORIGINAL_QUALITY = 100


def level_spec(params: dict, level: str | None) -> tuple[int, int]:
    """(long_side_px, jpeg_quality) an image is delivered at: the spec of its last compression
    level, or the untouched original for an image that is not compressed."""
    comp = params["compression"]
    if level is None:
        o = comp.get("original") or {"long_side": ORIGINAL_LONG_SIDE, "quality": ORIGINAL_QUALITY}
        return int(o["long_side"]), int(o["quality"])
    spec = comp["specs"][str(level)]
    return int(spec["long_side"]), int(spec["quality"])


def base_id(image_id: str) -> str:
    """Image file behind an image id. A clean image may be shown in several cells of one
    building; its repeats are named ``<image>#2``, ``<image>#3``, ... so that every cell has
    its own id. The measurements are those of ``<image>``."""
    return image_id.split("#", 1)[0] if "#" in image_id else image_id


def backend_threshold(path: str | Path = THRESHOLD_PATH) -> float:
    with open(path) as f:
        return float(yaml.safe_load(f)["threshold"])


class DetectorTable:
    """Per-image measurements of both detectors for one split of the score file.

    ``positives`` and ``negatives`` are the image ids of ``split`` the environment draws from
    (sorted; ``exclude_buildings`` leaves whole buildings out of them). Lookups work for every
    image of the file. A level is a level name, or None for the untouched original.
    """

    def __init__(self, path: str | Path = DEFAULT_SCORES, split: str = "test",
                 exclude_buildings: tuple[str, ...] = (), threshold: float | None = None) -> None:
        self.path = Path(path)
        self.split = str(split)
        self.threshold = backend_threshold() if threshold is None else float(threshold)
        with open(self.path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"{self.path} holds no rows")
        missing = [c for lv in LEVELS for c in (f"backend_score_{lv}", f"size_mb_{lv}") if c not in rows[0]]
        if missing:
            raise ValueError(f"{self.path} lacks the columns {missing}")
        self.levels: tuple[str, ...] = LEVELS
        self._split = {r["image_id"]: r["split"] for r in rows}
        self._label = {r["image_id"]: int(r["label"]) for r in rows}
        self._onboard = {r["image_id"]: float(r["onboard_score"]) for r in rows}
        self._classes = {r["image_id"]: tuple(c for c in r["classes"].split(";") if c) for r in rows}
        self._building = {r["image_id"]: r["building"] for r in rows}
        self._score = {(r["image_id"], lv): float(r[f"backend_score_{lv}"]) for r in rows for lv in LEVELS}
        self._size = {(r["image_id"], lv): float(r[f"size_mb_{lv}"]) for r in rows for lv in LEVELS}
        if self.split not in set(self._split.values()):
            raise ValueError(f"{self.path} has no image of split {self.split!r}")
        self.exclude_buildings = tuple(sorted(str(x) for x in exclude_buildings))
        keep = lambda i: self._split[i] == self.split and self._building[i] not in self.exclude_buildings  # noqa: E731
        self.positives: tuple[str, ...] = tuple(sorted(i for i, l in self._label.items() if l == 1 and keep(i)))
        self.negatives: tuple[str, ...] = tuple(sorted(i for i, l in self._label.items() if l == 0 and keep(i)))

    def __len__(self) -> int:
        return sum(1 for s in self._split.values() if s == self.split)

    def true_label(self, image_id: str) -> int:
        return self._label[base_id(image_id)]

    def onboard_score(self, image_id: str) -> float:
        return self._onboard[base_id(image_id)]

    def classes(self, image_id: str) -> tuple[str, ...]:
        return self._classes[base_id(image_id)]

    def building(self, image_id: str) -> str:
        return self._building[base_id(image_id)]

    def _key(self, image_id: str, level: str | None) -> tuple[str, str]:
        key = (base_id(image_id), ORIGINAL if level is None else str(level))
        if key not in self._score:
            raise KeyError(f"no measurement for image {image_id!r} at level {key[1]!r}; the score file has {self.levels}")
        return key

    def backend_score(self, image_id: str, level: str | None = None) -> float:
        return self._score[self._key(image_id, level)]

    def backend_detect(self, image_id: str, level: str | None = None) -> bool:
        return self._score[self._key(image_id, level)] >= self.threshold

    def size_mb(self, image_id: str, level: str | None = None) -> float:
        return self._size[self._key(image_id, level)]


@lru_cache(maxsize=16)
def _load(path: str, mtime_ns: int, split: str, exclude_buildings: tuple[str, ...], threshold: float) -> DetectorTable:
    return DetectorTable(path, split, exclude_buildings, threshold)


def load_detector_table(path: str | Path | None = None, split: str = "test",
                        exclude_buildings: tuple[str, ...] = ()) -> DetectorTable:
    """Load (and cache by path, modification time, split and excluded buildings) the detector
    table; a relative path is relative to the repository."""
    p = Path(path) if path else DEFAULT_SCORES
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.is_file():
        raise FileNotFoundError(f"score file {p} not found; see the README (use the shipped file or run scripts/build_score_file.py)")
    excl = tuple(sorted(str(x) for x in exclude_buildings))
    return _load(str(p), p.stat().st_mtime_ns, str(split), excl, backend_threshold())
