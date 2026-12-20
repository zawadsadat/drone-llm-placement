"""Readings of operator messages.

A reading is a list of up to two effects, each a string:
    attend:<zone>   skip:<zone>   spot:<row>,<col>:urgent|not_urgent   none   confirm
Every reader answers in five kinds (prioritize, report, skip, cell_alert, none) plus "unsure"; ``reading_of``
turns such answers into a reading. ``effect_of`` turns a reading into the simulator's effect dict (attend x3,
skip x0, spot x5 with its urgent flag). ``score`` classifies a reading against a message's keys: correct, harmful,
unsure, other (exclusive, in that order).
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

FACTOR = {"attend": 3.0, "skip": 0.0, "spot": 5.0}
KINDS5 = ("prioritize", "report", "skip", "cell_alert", "none")


# ---------------------------------------------------------------- parsing of key strings
def parse_reading(s: str) -> list[str]:
    """'skip:mid-west facade + attend:north-east facade' -> ['skip:mid-west facade', 'attend:north-east facade']."""
    s = (s or "").strip()
    if not s:
        return []
    return [e.strip() for e in s.split(" + ") if e.strip()]


def parse_alternatives(s: str) -> list[list[str]]:
    return [parse_reading(a) for a in (s or "").split(" | ") if a.strip()]


def canon(reading: Iterable[str]) -> frozenset[str]:
    """Unordered set of effects; 'none' and the empty reading are the same."""
    return frozenset(e for e in reading if e != "none")


def split_effect(e: str) -> tuple[str, str | None, tuple[int, int] | None, bool | None]:
    """(kind, zone, cell, urgent) of one effect string."""
    if e in ("none", "confirm"):
        return e, None, None, None
    kind, _, rest = e.partition(":")
    if kind in ("attend", "skip"):
        return kind, rest, None, None
    if kind == "spot":
        cell, _, urg = rest.partition(":")
        r, c = (int(x) for x in cell.split(","))
        return "spot", None, (r, c), urg == "urgent"
    raise ValueError(f"unknown effect {e!r}")


# ---------------------------------------------------------------- answers in five kinds -> reading
def effect_of_answer(a: dict[str, Any] | None, zones: Sequence[str], n: int = 10) -> str:
    """One five-kind answer {kind, zone, cell, urgent} -> one effect string ('confirm' when it cannot be acted on)."""
    if not isinstance(a, dict):
        return "confirm"
    kind = a.get("kind")
    if kind == "none":
        return "none"
    if kind in ("prioritize", "report", "skip"):
        z = a.get("zone")
        if z not in zones:
            return "confirm"
        return f"{'skip' if kind == 'skip' else 'attend'}:{z}"
    if kind == "cell_alert":
        cell = a.get("cell")
        try:
            r, c = int(cell["row"]), int(cell["col"])
        except (KeyError, TypeError, ValueError):
            return "confirm"
        if not (0 <= r < n and 0 <= c < n):
            return "confirm"
        return f"spot:{r},{c}:{'urgent' if a.get('urgent') else 'not_urgent'}"
    return "confirm"                                         # unsure, or an unknown kind


def reading_of(answers: Sequence[dict[str, Any] | None], zones: Sequence[str], n: int = 10) -> list[str]:
    """Up to two answers -> a reading of up to two effects (the first two are kept). A 'none' next to a real effect
    is dropped; two 'none' become one."""
    effects = [effect_of_answer(a, zones, n) for a in list(answers)[:2]]
    real = [e for e in effects if e != "none"]
    return real if real else (["none"] if effects else ["confirm"])


def five_kind(answers: Sequence[dict[str, Any] | None], zones: Sequence[str], n: int = 10) -> frozenset[tuple]:
    """The answers in five kinds, for the strict score: {(kind, zone, cell, urgent)}; invalid parts -> ('unsure',)."""
    out = set()
    for a in list(answers)[:2]:
        e = effect_of_answer(a, zones, n)
        if e == "confirm":
            out.add(("unsure",))
        elif e == "none":
            continue
        else:
            kind = a["kind"]
            k, z, cell, urg = split_effect(e)
            out.add((kind, z, cell, urg if kind == "cell_alert" else None))
    return frozenset(out)


# ---------------------------------------------------------------- reading -> simulator effect
def effect_of(reading: Sequence[str]) -> dict[str, Any]:
    """Reading -> effect dict: region_scale for attend and skip (factors on one zone multiply), cells_scale for spots."""
    region: dict[str, float] = {}
    cells: list[dict[str, Any]] = []
    for e in reading:
        kind, z, cell, urg = split_effect(e)
        if kind in ("attend", "skip"):
            region[z] = region.get(z, 1.0) * FACTOR[kind]
        elif kind == "spot":
            cells.append({"cell": [cell[0], cell[1]], "factor": FACTOR["spot"], "urgent": bool(urg)})
    out: dict[str, Any] = {}
    if region:
        out["region_scale"] = region
    if cells:
        out["cells_scale"] = cells
    return out


# ---------------------------------------------------------------- scoring against the keys
def key_targets(key: Sequence[str], zone_of_cell) -> tuple[dict[str, str], dict[tuple[int, int], bool]]:
    """({zone: 'attend'|'skip'|'spot'}, {cell: urgent}) named by a key reading. A spot's zone counts as named."""
    zones: dict[str, str] = {}
    cells: dict[tuple[int, int], bool] = {}
    for e in key:
        kind, z, cell, urg = split_effect(e)
        if kind in ("attend", "skip"):
            zones[z] = kind
        elif kind == "spot":
            cells[cell] = bool(urg)
            zones.setdefault(zone_of_cell(cell), "spot")
    return zones, cells


def harmful(reading: Sequence[str], key: Sequence[str], zone_of_cell) -> bool:
    kz, kc = key_targets(key, zone_of_cell)
    spot_zones = {zone_of_cell(c) for c in kc}
    for e in reading:
        kind, z, cell, urg = split_effect(e)
        if kind == "skip" and (kz.get(z) == "attend" or z in spot_zones):
            return True
        if kind == "attend" and kz.get(z) == "skip":
            return True
        if kind in ("attend", "skip") and z not in kz:
            return True
        if kind == "spot":
            if cell not in kc:
                return True
            if kc[cell] != bool(urg):
                return True
    return False


def score(reading: Sequence[str], accepted: Sequence[Sequence[str]], key: Sequence[str], zone_of_cell) -> str:
    """'correct' | 'harmful' | 'unsure' | 'other' (exclusive, in that order)."""
    if any(canon(reading) == canon(a) for a in accepted):
        return "correct"
    if harmful(reading, key, zone_of_cell):
        return "harmful"
    if "confirm" in reading:
        return "unsure"
    return "other"


def strict_correct(five: frozenset[tuple], situation: frozenset[tuple]) -> bool:
    return five == situation
