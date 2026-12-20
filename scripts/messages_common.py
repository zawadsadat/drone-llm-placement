"""Message study: the message files and the paths used by its scripts.

    messages("dev")  -> the 36 development messages of data/messages/dev.csv
    messages("test") -> the 72 test messages of data/messages/test.csv

A message dict: id, set, writer, n, text, parts (its situation, one dict per part: kind, zone, cell, urgent),
situation (reading), message_key (reading), accepted (list of readings), differs (bool), situation_five (strict set).
The files carry anonymous writer IDs only.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from controllers.message_reading import parse_alternatives, parse_reading  # noqa: E402
from scripts.common import MODEL_LABEL, MODEL_NAME, RESULTS  # noqa: E402,F401
from sim.messages import ZONES, zone_of_cell  # noqa: E402,F401

OUT = RESULTS / "messages"
DATA = REPO / "data" / "messages"
SETTINGS = REPO / "configs" / "message_reading.yaml"
MODELS = ("g2b", "l3b", "g8b")


def settings() -> dict[str, Any]:
    return yaml.safe_load(SETTINGS.read_text())


def messages(which: str) -> list[dict[str, Any]]:
    path = DATA / f"{which}.csv"
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        kinds = [k.strip() for k in r["situation_kinds"].split(" + ")] if r["situation_kinds"].strip() else []
        parts = []
        for i, k in enumerate(kinds, 1):
            zone = r.get(f"situation_zone{i}", "").strip() or None
            cell = r.get(f"situation_cell{i}", "").strip()
            cell = tuple(int(x) for x in cell.split(",")) if cell else None
            urg = r.get(f"situation_urgent{i}", "").strip().lower()
            parts.append({"kind": k, "zone": zone, "cell": cell, "urgent": (urg == "yes") if k == "cell_alert" else None})
        for p in parts:
            assert p["kind"] in ("prioritize", "report", "skip", "cell_alert", "none"), (r["msg_id"], p)
            if p["kind"] == "cell_alert":
                assert p["cell"] is not None and zone_of_cell(p["cell"]) == p["zone"], (r["msg_id"], p)
            elif p["kind"] != "none":
                assert p["zone"] in ZONES, (r["msg_id"], p)
        five = frozenset((p["kind"], p["zone"] if p["kind"] != "cell_alert" else None, p["cell"], p["urgent"]) for p in parts if p["kind"] != "none")
        m = {"id": r["msg_id"], "set": r["set"], "writer": r["writer"], "n": int(r["n"]), "text": r["text"].strip(), "parts": parts,
             "kinds": " + ".join(kinds), "situation": parse_reading(r["situation_reading"]), "message_key": parse_reading(r["message_key"]),
             "accepted": parse_alternatives(r["accepted_readings"]), "differs": r["message_differs_from_situation"].strip().lower() == "yes",
             "key_note": r.get("key_note", ""), "situation_five": five}
        assert m["accepted"], r["msg_id"]
        out.append(m)
    assert len({m["id"] for m in out}) == len(out)
    return out
