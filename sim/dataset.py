"""BFD-UAV2K loader.

Returns ``(image_path, binary_label)`` lists per split, using the dataset's own split by
building exactly as shipped (``images/{train,val,test}``). Nothing is reshuffled across
splits. The binary label is 1 if the image's YOLO label file contains at least one box,
else 0. No pixel data is read here.

Expected location after ``python scripts/data_download.py``:
    data/bfd_uav2k/extracted/BFD-UAV2K-exact-dedup-r1/
(another folder can be given with the environment variable BFD_UAV2K_DIR or with ``root``).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = (Path(os.environ.get("BFD_UAV2K_DIR") or REPO_ROOT / "data" / "bfd_uav2k")
                / "extracted" / "BFD-UAV2K-exact-dedup-r1")
SPLITS = ("train", "val", "test")
CLASSES = ("hollow", "spalling", "crack")

# Counts of the release used by the study (Hugging Face revision f735a95). scripts/data_split.py
# checks the dataset folder and data/split/buildings.csv against them.
EXPECTED_COUNTS = {
    "train": {"images": 1600, "positive": 1033, "negative": 567, "buildings": 32},
    "val": {"images": 200, "positive": 164, "negative": 36, "buildings": 5},
    "test": {"images": 200, "positive": 103, "negative": 97, "buildings": 5},
}


def dataset_available(root: Path | str = DEFAULT_ROOT) -> bool:
    root = Path(root)
    return all((root / "images" / s).is_dir() and (root / "labels" / s).is_dir() for s in SPLITS)


def building_id(image_path: Path | str) -> str:
    """Building code of an image: file names are ``Bxx_NNNN.jpg``."""
    return Path(image_path).stem.split("_")[0]


def _label_path(root: Path, split: str, image_path: Path) -> Path:
    return root / "labels" / split / (image_path.stem + ".txt")


def classes_in(label_path: Path | str) -> list[str]:
    """Defect classes with at least one box in a YOLO label file, in the order of CLASSES."""
    present = set()
    for line in Path(label_path).read_text().splitlines():
        if line.strip():
            present.add(CLASSES[int(line.split()[0])])
    return [c for c in CLASSES if c in present]


def load_split(split: str, root: Path | str = DEFAULT_ROOT) -> list[tuple[Path, int]]:
    """List of (absolute image path, 1 if any box else 0) in file-name order."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    root = Path(root)
    img_dir = root / "images" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"{img_dir} not found; run scripts/data_download.py")
    out: list[tuple[Path, int]] = []
    for img in sorted(img_dir.glob("*.jpg")):
        lbl = _label_path(root, split, img)
        if not lbl.is_file():
            raise FileNotFoundError(f"missing YOLO label file {lbl}")
        has_box = any(line.strip() for line in lbl.read_text().splitlines())
        out.append((img.resolve(), int(has_box)))
    return out


def load_all(root: Path | str = DEFAULT_ROOT) -> dict[str, list[tuple[Path, int]]]:
    return {s: load_split(s, root) for s in SPLITS}


def load_image_metadata(root: Path | str = DEFAULT_ROOT) -> list[dict[str, str]]:
    """Rows of the release's metadata/images.csv (file name, building, split, size, counts)."""
    with open(Path(root) / "metadata" / "images.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
