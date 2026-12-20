"""Resource model for the drone-inspection simulator.

Everything here is a pure function of (state, action, params, kwargs). No map,
no image content, no controller: this module only accounts for battery, time,
storage and bandwidth. Constants come from ``configs/default.yaml``.

Units: energy in Wh, power in W, time in s, sizes in MB, bandwidth in Mbps.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, auto
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


class Action(Enum):
    MOVE = auto()
    CAPTURE = auto()
    ANALYZE_ONBOARD = auto()
    COMPRESS = auto()
    STORE = auto()
    TRANSMIT = auto()
    DISCARD = auto()
    RETURN_TO_CHARGE = auto()


@dataclass(frozen=True)
class Image:
    """Bookkeeping for one captured image (no pixel data)."""

    size_mb: float
    accuracy: float = 1.0        # product of a(k) over applied compressions
    level: str | None = None     # name of the last compression level applied, None if raw
    analyzed: bool = False
    image_id: str | None = None  # opaque id assigned by the environment, no pixel data
    # Bookkeeping for delivery tracking; excluded from equality so image comparisons are unchanged.
    capture_time_s: float | None = field(default=None, compare=False)   # sim clock when CAPTURE completed
    uid: int | None = field(default=None, compare=False)                # per-episode capture counter (env)


@dataclass(frozen=True)
class DroneState:
    position: tuple[int, int]            # (row, col)
    battery_wh: float
    storage_free_mb: float
    bandwidth_mbps: float = 0.0          # current measured rate, set externally per step
    time_s: float = 0.0
    current_image: Image | None = None   # the one image held in the capture buffer
    stored_images: tuple[Image, ...] = field(default_factory=tuple)
    done: bool = False
    landed: bool = False                 # True once RETURN_TO_CHARGE reached the base


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into a copy of ``base`` (dicts merge, other values replace)."""
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml_with_extends(path: Path, depth: int = 0) -> dict[str, Any]:
    if depth > 8:
        raise ValueError(f"config 'extends' chain too deep at {path}")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base_ref = cfg.pop("extends", None)
    if base_ref is None:
        return cfg
    base_path = Path(base_ref)
    if not base_path.is_absolute():
        base_path = (path.parent / base_path).resolve()
    return deep_merge(_load_yaml_with_extends(base_path, depth + 1), cfg)


def set_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Set cfg["a"]["b"]["c"] = value for dotted = "a.b.c", creating dicts as needed."""
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Apply {"a.b.c": value} overrides in place and return cfg."""
    for k, v in (overrides or {}).items():
        set_path(cfg, k, v)
    return cfg


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML config (following ``extends:`` overlays) and normalise the compression ladder.

    A scenario file may start with ``extends: ../default.yaml``; its remaining keys are
    deep-merged over the base. Compression levels are *names* (e.g. "knee");
    ``compression.specs`` maps each name to the measured (long_side, quality) pair it
    stands for, ``size_ratio`` / ``accuracy`` are keyed by name, and ``original`` is the
    untouched capture.
    """
    cfg = _load_yaml_with_extends(Path(path))
    comp = cfg["compression"]
    comp["levels"] = [str(k) for k in comp["levels"]]
    comp["size_ratio"] = {str(k): float(v) for k, v in comp["size_ratio"].items()}
    comp["accuracy"] = {str(k): float(v) for k, v in (comp.get("accuracy") or {}).items()}
    comp["specs"] = {str(k): {"long_side": int(v["long_side"]), "quality": int(v["quality"])}
                     for k, v in (comp.get("specs") or {}).items()}
    orig = comp.get("original") or {"long_side": 4000, "quality": 100}
    comp["original"] = {"long_side": int(orig["long_side"]), "quality": int(orig["quality"])}
    missing = [k for k in comp["levels"] if k not in comp["specs"] or k not in comp["size_ratio"]]
    if missing:
        raise ValueError(f"compression levels without specs/size_ratio: {missing}")
    return cfg


def initial_state(params: dict[str, Any], position: tuple[int, int] = (0, 0)) -> DroneState:
    return DroneState(
        position=position,
        battery_wh=float(params["battery"]["initial_wh"]),
        storage_free_mb=float(params["storage"]["capacity_mb"]),
    )


def accuracy_factor(params: dict[str, Any], level: str) -> float:
    """a(k): accuracy retained after compressing at ``level``. Defaults to 1.0."""
    return float(params["compression"]["accuracy"].get(str(level), 1.0))


def hover_energy_wh(params: dict[str, Any], seconds: float) -> float:
    return float(params["energy"]["hover_power_w"]) * seconds / 3600.0


def base_position(params: dict[str, Any]) -> tuple[int, int]:
    """Charging base cell; configurable under ``base.position``, default (0, 0)."""
    pos = (params.get("base") or {}).get("position", (0, 0))
    return int(pos[0]), int(pos[1])


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ----------------------------------------------------------------------------
# apply
# ----------------------------------------------------------------------------

def _fail(state: DroneState, reason: str) -> tuple[DroneState, dict[str, Any]]:
    return state, {"ok": False, "reason": reason, "energy_wh": 0.0, "time_s": 0.0}


def _spend(
    state: DroneState,
    energy_wh: float,
    time_s: float,
    **changes: Any,
) -> tuple[DroneState, dict[str, Any]] | None:
    """Return the new state after paying energy/time, or None if battery would go negative."""
    new_battery = state.battery_wh - energy_wh
    if new_battery < 0:
        return None
    new_state = replace(state, battery_wh=new_battery, time_s=state.time_s + time_s, **changes)
    return new_state, {"ok": True, "reason": None, "energy_wh": energy_wh, "time_s": time_s}


def apply(
    state: DroneState,
    action: Action,
    params: dict[str, Any],
    **kwargs: Any,
) -> tuple[DroneState, dict[str, Any]]:
    """Apply one action and return ``(new_state, info)``.

    ``info["ok"]`` is False when the action is not possible; the returned state is
    then the input state, unchanged. Battery and storage never go negative.
    """
    if state.done:
        return _fail(state, "mission already finished")

    energy = params["energy"]
    timing = params["time"]

    if action is Action.MOVE:
        if "to" in kwargs:
            to = (int(kwargs["to"][0]), int(kwargs["to"][1]))
            cells = abs(to[0] - state.position[0]) + abs(to[1] - state.position[1])
        elif "cells" in kwargs:
            cells = int(kwargs["cells"])
            to = state.position
        else:
            return _fail(state, "MOVE needs to=(row, col) or cells=n")
        if cells < 0:
            return _fail(state, "cells must be non-negative")
        e = cells * float(energy["move_wh_per_cell"])
        t = cells * float(timing["move_s_per_cell"])
        result = _spend(state, e, t, position=to)
        if result is None:
            return _fail(state, "insufficient battery for move")
        new_state, info = result
        info["cells"] = cells
        return new_state, info

    if action is Action.CAPTURE:
        if state.current_image is not None:
            return _fail(state, "capture buffer occupied; STORE, TRANSMIT or DISCARD first")
        img = Image(size_mb=float(params["image"]["full_mb"]), image_id=kwargs.get("image_id"),
                    capture_time_s=state.time_s + float(timing["capture_s"]), uid=kwargs.get("uid"))
        result = _spend(state, float(energy["capture_wh"]), float(timing["capture_s"]), current_image=img)
        if result is None:
            return _fail(state, "insufficient battery for capture")
        new_state, info = result
        info["image_mb"] = img.size_mb
        return new_state, info

    if action is Action.ANALYZE_ONBOARD:
        if state.current_image is None:
            return _fail(state, "no current image to analyze")
        t = float(timing["inference_s"])
        e = float(energy["inference_wh"]) + hover_energy_wh(params, t)
        img = replace(state.current_image, analyzed=True)
        result = _spend(state, e, t, current_image=img)
        if result is None:
            return _fail(state, "insufficient battery for onboard analysis")
        return result

    # With sim.stored_ops, COMPRESS and DISCARD accept stored_index and act on that stored image
    # instead of the image in hand (a raw image that waits for a non-waiting adviser's answer).
    stored_ops = bool((params.get("sim") or {}).get("stored_ops", False))
    if stored_ops and action in (Action.COMPRESS, Action.DISCARD) and kwargs.get("stored_index") is not None:
        idx = int(kwargs["stored_index"])
        if not 0 <= idx < len(state.stored_images):
            return _fail(state, f"no stored image at index {idx}")
        img = state.stored_images[idx]
        rest_before, rest_after = state.stored_images[:idx], state.stored_images[idx + 1:]
        if action is Action.DISCARD:
            new_state = replace(state, stored_images=rest_before + rest_after, storage_free_mb=state.storage_free_mb + img.size_mb)
            return new_state, {"ok": True, "reason": None, "energy_wh": 0.0, "time_s": 0.0, "source": f"stored[{idx}]"}
        if img.level is not None:
            return _fail(state, f"stored image already compressed at level {img.level!r}")
        k = str(kwargs.get("k"))
        comp = params["compression"]
        if k not in comp["levels"]:
            return _fail(state, f"unknown compression level {k}; valid: {comp['levels']}")
        ratio = comp["size_ratio"][k]
        small = replace(img, size_mb=img.size_mb * ratio, accuracy=img.accuracy * accuracy_factor(params, k), level=k)
        result = _spend(state, float(energy["compress_wh"]), float(timing["compress_s"]),
                        stored_images=rest_before + (small,) + rest_after,
                        storage_free_mb=state.storage_free_mb + img.size_mb - small.size_mb)
        if result is None:
            return _fail(state, "insufficient battery for compression")
        new_state, info = result
        info.update(level=k, size_ratio=ratio, image_mb=small.size_mb, source=f"stored[{idx}]")
        return new_state, info

    if action is Action.COMPRESS:
        if state.current_image is None:
            return _fail(state, "no current image to compress")
        if state.current_image.level is not None:
            return _fail(state, f"image already compressed at level {state.current_image.level!r}")
        if "k" not in kwargs:
            return _fail(state, "COMPRESS needs k=<level>")
        k = str(kwargs["k"])
        comp = params["compression"]
        if k not in comp["levels"]:
            return _fail(state, f"unknown compression level {k}; valid: {comp['levels']}")
        ratio = comp["size_ratio"][k]
        a_k = accuracy_factor(params, k)
        img = replace(
            state.current_image,
            size_mb=state.current_image.size_mb * ratio,
            accuracy=state.current_image.accuracy * a_k,
            level=k,
        )
        result = _spend(state, float(energy["compress_wh"]), float(timing["compress_s"]), current_image=img)
        if result is None:
            return _fail(state, "insufficient battery for compression")
        new_state, info = result
        info.update(level=k, size_ratio=ratio, accuracy_factor=a_k, image_mb=img.size_mb)
        return new_state, info

    if action is Action.STORE:
        img = state.current_image
        if img is None:
            return _fail(state, "no current image to store")
        if img.size_mb > state.storage_free_mb:
            return _fail(state, f"image {img.size_mb} MB does not fit in {state.storage_free_mb} MB free")
        new_state = replace(
            state,
            current_image=None,
            stored_images=state.stored_images + (img,),
            storage_free_mb=state.storage_free_mb - img.size_mb,
        )
        return new_state, {"ok": True, "reason": None, "energy_wh": 0.0, "time_s": 0.0,
                           "stored_index": len(state.stored_images), "image_mb": img.size_mb}

    if action is Action.TRANSMIT:
        idx = kwargs.get("stored_index")
        if idx is None:
            img = state.current_image
            if img is None:
                return _fail(state, "no current image to transmit")
        else:
            idx = int(idx)
            if not 0 <= idx < len(state.stored_images):
                return _fail(state, f"no stored image at index {idx}")
            img = state.stored_images[idx]
        if state.bandwidth_mbps <= 0:
            return _fail(state, "bandwidth is zero; cannot transmit")
        t = img.size_mb * 8.0 / state.bandwidth_mbps   # MB -> Mb, / Mbps -> s
        e = hover_energy_wh(params, t)
        if idx is None:
            changes: dict[str, Any] = {"current_image": None}
        else:
            remaining = state.stored_images[:idx] + state.stored_images[idx + 1:]
            changes = {"stored_images": remaining, "storage_free_mb": state.storage_free_mb + img.size_mb}
        result = _spend(state, e, t, **changes)
        if result is None:
            return _fail(state, "insufficient battery to hover for the transfer")
        new_state, info = result
        info.update(image_mb=img.size_mb, accuracy=img.accuracy, analyzed=img.analyzed,
                    source="current" if idx is None else f"stored[{idx}]")
        return new_state, info

    if action is Action.DISCARD:
        if state.current_image is None:
            return _fail(state, "no current image to discard")
        new_state = replace(state, current_image=None)
        return new_state, {"ok": True, "reason": None, "energy_wh": 0.0, "time_s": 0.0}

    if action is Action.RETURN_TO_CHARGE:
        base = base_position(params)
        cells = manhattan(state.position, base)
        e = cells * float(energy["move_wh_per_cell"])
        t = cells * float(timing["move_s_per_cell"])
        result = _spend(state, e, t, position=base, done=True, landed=True)
        if result is None:
            return _fail(state, f"insufficient battery to return {cells} cells to base {base}")
        new_state, info = result
        info["cells"] = cells
        return new_state, info

    return _fail(state, f"unknown action {action!r}")
