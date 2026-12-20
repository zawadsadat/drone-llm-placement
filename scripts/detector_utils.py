"""Helpers shared by the detector scripts: the recipe of configs/detectors.yaml, image-level scores,
re-encoding of an image at a compression level, AUROC, and the Ultralytics data file."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import REPO  # noqa: E402
from sim.dataset import CLASSES, SPLITS  # noqa: E402

RECIPE_PATH = REPO / "configs" / "detectors.yaml"
MODELS_DIR = REPO / "models"                      # backend.pt and onboard.pt (not shipped)


def recipe(path: Path = RECIPE_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def device_arg(text: str):
    return int(text) if str(text).isdigit() else text


def level_key(long_side: int, quality: int) -> str:
    return f"L{long_side}_q{quality}"


def ladder(config: dict) -> list[tuple[str, int, int]]:
    """[(level name, long side, quality)] of the compression ladder, the original first."""
    comp = config["compression"]
    out = [("original", int(comp["original"]["long_side"]), int(comp["original"]["quality"]))]
    return out + [(name, int(comp["specs"][name]["long_side"]), int(comp["specs"][name]["quality"])) for name in comp["levels"]]


def write_data_yaml(root: Path, out: Path) -> Path:
    """Ultralytics data file that points at the release's own split folders."""
    root = Path(root).resolve()
    for s in SPLITS:
        if not (root / "images" / s).is_dir() or not (root / "labels" / s).is_dir():
            raise FileNotFoundError(f"missing {root / 'images' / s} or its labels folder")
    lines = [f"path: {root}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(CLASSES)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


def max_conf(model, paths: list[str], imgsz: int, device, batch: int, conf: float = 0.001) -> np.ndarray:
    """Image-level score of each image: the largest box confidence at conf >= `conf`, 0 with no box."""
    out = []
    for r in model.predict(source=paths, imgsz=imgsz, conf=conf, device=device, batch=batch,
                           stream=True, verbose=False, quantize="fp16" if device != "cpu" else "fp32"):
        out.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
    assert len(out) == len(paths)
    return np.array(out)


def reencode(src: Path, dst: Path, long_side: int, quality: int) -> None:
    """Downscale (LANCZOS, aspect kept, never upscale) then JPEG-encode at `quality` with the
    chroma subsampling of the source file."""
    from PIL import Image, JpegImagePlugin
    with Image.open(src) as im:
        sampling = JpegImagePlugin.get_sampling(im) if im.format == "JPEG" else -1
        w, h = im.size
        scale = long_side / max(w, h)
        if scale < 1.0:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        kw = {"subsampling": sampling} if sampling in (0, 1, 2) else {}
        im.save(dst, "JPEG", quality=quality, optimize=False, **kw)


def auroc(scores, labels) -> float:
    """Area under the ROC curve from the Mann-Whitney U statistic, with average ranks for ties."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    n_pos, n_neg = int(labels.sum()), int((1 - labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), float)
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))
