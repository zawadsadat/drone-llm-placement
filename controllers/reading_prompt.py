"""The prompt with which a language model reads an operator message.

The model answers {"effects": [1 or 2 items]}, each item {"kind", "zone", "cell", "urgent"}, with guided JSON.
With ``with_reason`` the answer starts with a one-sentence "reason" (in the schema and in the worked examples).
configs/message_reading.yaml says which form each model uses. The seven worked examples are development messages.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

SYSTEM = """You read one message from the operator of an inspection drone and say what the drone should change.
The building has nine zones: {zones}. A wall is a facade.
Cells are named by row and column ("row 8, column 4", "r1 c8", "(2, 5)").
Kinds of effect:
- prioritize: the operator wants a zone inspected first, more carefully, or with more or better images.
- report: someone reported a possible problem in a zone (damage, something loose, a leak, a smell, a noise); the drone should look there.
- skip: the operator wants a zone left out on this flight.
- cell_alert: the operator names one cell to inspect. urgent is true only if they want it now, immediately or right away; false if it can wait.
- none: nothing about the inspection changes (praise, small talk, "keep going", or an instruction that is taken back).
A message may hold two instructions (for example: skip one zone and give another more attention, or check a cell and keep away from a zone). Then give two effects, in the order they appear. Otherwise give exactly one effect.
For prioritize, report and skip give the zone exactly as written in the list above, and cell null. For cell_alert give the cell and zone null. For none give zone null and cell null. urgent is false except for an urgent cell_alert."""

ANSWER_LINE = {False: 'Answer with one JSON object: {"effects": [ ... ]}.',
               True: 'Answer with one JSON object: {"reason": "<one short sentence>", "effects": [ ... ]}.'}


def _e(kind: str, zone: str | None = None, cell: tuple[int, int] | None = None, urgent: bool = False) -> dict[str, Any]:
    return {"kind": kind, "zone": zone, "cell": {"row": cell[0], "col": cell[1]} if cell else None, "urgent": urgent}


# (development message id, text, reason, effects): three writers, every kind, one two-part message
EXAMPLES = (
    ("A2-02", "Skip the north-west facade for now, window washers have rigs and ropes all over that side today.",
     "The operator wants the north-west facade left out.", [_e("skip", "north-west facade")]),
    ("A1-03", "had a call from downstairs saying something on the south-east wall might be loose after the wind, go take a look",
     "A possible problem was reported on the south-east facade.", [_e("report", "south-east facade")]),
    ("A3-09", "Please focus on the south-west hvac. The units are old and the engineer wants thorough coverage of it.",
     "The south-west hvac should get more attention.", [_e("prioritize", "south-west hvac")]),
    ("A1-08", "whenever ur near r1 c8 grab a quick pic of that old rust spot, no rush",
     "One cell is named and it can wait.", [_e("cell_alert", cell=(1, 8), urgent=False)]),
    ("A3-04", "Smell of burning from a unit at row 8, column 4, tech just left the roof. Go check it out now please.",
     "One cell is named and it is needed now.", [_e("cell_alert", cell=(8, 4), urgent=True)]),
    ("A2-06", "Dont bother with the mid-west facade today since painters are set up there, instead spend extra time getting full coverage of the north-east facade for the building owner.",
     "Two instructions: leave out the mid-west facade and give the north-east facade more attention.",
     [_e("skip", "mid-west facade"), _e("prioritize", "north-east facade")]),
    ("A1-10", "saw the pics from the mid-center wall earlier, super clear, nice work",
     "Praise for earlier images; nothing changes.", [_e("none")]),
)


def schema(zones: Sequence[str], with_reason: bool) -> dict[str, Any]:
    item = {"type": "object",
            "properties": {"kind": {"type": "string", "enum": ["prioritize", "report", "skip", "cell_alert", "none"]},
                           "zone": {"anyOf": [{"type": "null"}, {"type": "string", "enum": list(zones)}]},
                           "cell": {"anyOf": [{"type": "null"}, {"type": "object", "properties": {"row": {"type": "integer"}, "col": {"type": "integer"}},
                                                                 "required": ["row", "col"], "additionalProperties": False}]},
                           "urgent": {"type": "boolean"}},
            "required": ["kind", "zone", "cell", "urgent"], "additionalProperties": False}
    props: dict[str, Any] = {"effects": {"type": "array", "items": item, "minItems": 1, "maxItems": 2}}
    required = ["effects"]
    if with_reason:
        props = {"reason": {"type": "string"}, **props}
        required = ["reason", "effects"]
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def messages(text: str, zones: Sequence[str], with_reason: bool) -> list[dict[str, str]]:
    system = SYSTEM.format(zones=", ".join(zones)) + "\n" + ANSWER_LINE[bool(with_reason)]
    shots = []
    for _, t, reason, eff in EXAMPLES:
        ans = {"reason": reason, "effects": eff} if with_reason else {"effects": eff}
        shots.append(f'Message: "{t}"\nAnswer: {json.dumps(ans)}')
    user = "Examples:\n" + "\n\n".join(shots) + f'\n\nNow the real one.\nMessage: "{text}"'
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def answers_of(raw: str | None) -> list[dict[str, Any]] | None:
    """The model's text -> its list of effects (five-kind answers), or None if it is not valid JSON."""
    try:
        obj = json.loads(raw or "")
    except (TypeError, ValueError):
        return None
    eff = obj.get("effects") if isinstance(obj, dict) else None
    return list(eff)[:2] if isinstance(eff, list) and eff else None
