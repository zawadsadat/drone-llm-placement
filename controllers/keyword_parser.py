"""Keyword parser for operator messages: regular expressions only, no machine learning.

    parse(text, zones) -> list of 1 or 2 answers {"kind", "zone", "cell", "urgent"}
        kind: prioritize | report | skip | cell_alert | none | unsure ("unsure": the parser declines to act)
        zone: one of ``zones`` or None; cell: {"row", "col"} for a cell_alert, else None

Normalisation: lowercase, straighten quotes and dashes, c-cedilla -> c, collapse whitespace.
Zone: the first "<north|south|mid|middle>[- ]<east|west|center|centre|central>" phrase selects the
zone at that position (a position is unique among the nine zones). With no position phrase: a zone
type word (roof, facade, hvac) that exactly one zone carries.

  S  splitting: the text is cut into sentences and clauses (". ", "!", "?", ";", " also ", ", and ", ", instead ",
     " instead ", " plus "); a clause that names a zone or a cell starts a group, a clause that names neither joins
     the group before it (or the first group). Each group is read on its own; at most two groups are kept.
  C  cells: "(r, c)", "row r ... col(umn) c", "r1 c8", "r 1 c 8".
  N  "no change": strong retractions (never mind, disregard, scratch that, cancel that, ignore that, forget it, as you
     were, belay) always mean none; weak ones (carry on, as normal, as planned, nothing has changed, no changes,
     business as usual) and praise (nice work, good stuff, looks good, came out sharp/clear/crisp,
     keep doing) mean none only when no skip, priority, problem or cell cue is in the group.
  V  cue words: skip (skip, omit, avoid, pass on, stay clear, leave it out, already inspected, refurbished ...),
     priority (prioritize, focus, extra attention, take your time, close-ups, full coverage, do ... first ...),
     problem (crack, report, leak, loose, rattling, smell, burning, came loose ...). A cue is negated when a negator
     (do not, no need to, no longer, not, no, without ...) stands at most two words before it.
  U  urgency of a cell alert: urgent, immediately, asap, right away, now, at once, emergency, "stop (your) current",
     "need you (over) at" ...; a non-urgent cue (no rush, no hurry, low priority, whenever, next time, when you get
     there, add it to the list, when you get a chance) wins.
Unsure: a group with both a skip cue and a priority cue, or a zone and no cue.

``backup_needed`` is the trigger that hands a message to the backup reader (a language model).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

POSITION = re.compile(r"\b(north|south|mid(?:dle)?)[\s-]*(east|west|cent(?:er|re|ral))\b(?:\s+(?:roof|facade|hvac)\b)?")
_URGENT = (r"urgent|immediate|asap\b|as soon as possible|right away|right now|now\b|straight ?away|at once"
          r"|without delay|emergency|drop everything|hurry")
NEG = r"do not|don'?t|never|no need to|need not|needn'?t|no longer|not|stop|no|without|nothing|isn'?t|aren'?t|wasn'?t|weren'?t"
SKIP_CORE = r"skip|omit|exclude|bypass|avoid|ignore|leave out"
_LOOK = r"inspect|check|cover|visit|survey|scan|fly|image|photograph|look|go|bother|spend|waste"
_SKIP = (SKIP_CORE + r"|leave (?:off|alone)|pass over|(?:stay|keep) (?:away|clear|out)|steer clear|off[- ]limits"
        r"|out of (?:scope|bounds)|not worth|waste of|no[- ]fly|forget about|brand new"
        rf"|(?:do not|don'?t|no need to|need not|needn'?t|not necessary to) (?:\w+ )?(?:{_LOOK})"
        r"|already (?:been )?(?:inspected|checked|done|covered|surveyed|refurbished|renovated|repaired|fixed)"
        r"|refurbished|renovated|was (?:just |recently )?(?:redone|replaced|repaired|rebuilt)")
_REPORT = (r"crack|report|complain|damage|leak|stain|rust|corro|spall|defect|problem|issue|fault|anomal|fail|broken"
          r"|loose|water ingress|damp\b|mou?ld|deteriorat|worn\b|suspicious|something (?:wrong|odd|off|strange)"
          r"|noticed|spotted|flagged|tenant|resident|concern")
_PRIO = (r"prioriti[sz]e|priority|focus|concentrate|emphasi[sz]e|(?:extra|more|special|closer?|particular) (?:attention|care|look|time|effort)"
        r"|pay attention|important|critical|crucial|first\b|top of|above all|before (?:anything|everything|the rest)"
        r"|(?:start|begin) (?:with|at|on)|make sure|be sure|thorough|carefully|in detail|matters most|high[- ]value"
        r"|spend (?:more|extra)|double[- ]check|look closely")


def _has(pattern: str, t: str) -> bool:
    return re.search(rf"\b(?:{pattern})", t) is not None


def extract(text: str, zones: Sequence[str]) -> dict[str, Any]:
    """Normalised text and the zone it names (None if it names none)."""
    t = str(text).lower().translate(str.maketrans({"’": "'", "‘": "'", "–": "-", "—": "-", "ç": "c"}))
    t = re.sub(r"\s+", " ", t).strip()
    zone = None
    m = POSITION.search(t)
    if m:
        pos = ("mid" if m.group(1).startswith("mid") else m.group(1), "center" if m.group(2).startswith("cent") else m.group(2))
        zone = {tuple(re.split(r"[\s-]+", z.lower())[:2]): z for z in zones}.get(pos)
    else:
        for ty in ("roof", "facade", "hvac"):
            tm = re.search(rf"\b{ty}\b", t)
            cands = [z for z in zones if z.lower().split()[-1] == ty]
            if tm and len(cands) == 1:
                zone = cands[0]
                break
    return {"text": t, "zone": zone}


CELL_RC = re.compile(r"\br\s*(\d{1,2})\s*,?\s*c\s*(\d{1,2})\b|\brow\s*(\d{1,2})\W+(?:and\s+)?col(?:umn)?\s*(\d{1,2})|\(\s*(\d{1,2})\s*,\s*(\d{1,2})\s*\)")
SPLIT = re.compile(r"(?<=[.!?;])\s+|;\s*|\s+also\s+|,\s*and\s+|,\s*instead\s+|\s+instead\s+|\s+plus\s+")
STRONG_NONE = (r"never ?mind|disregard|scratch that|false alarm|belay|as you were|forget (?:it|that|what i said)"
               r"|ignore (?:that|this|my|the (?:last|previous|earlier))|cancel (?:that|this|my|the (?:last|previous|earlier))")
WEAK_NONE = (r"carry on|as (?:normal|planned|usual)|continue as|business as usual|no changes?\b|nothing (?:has )?changed"
             r"|stick (?:to|with) the (?:plan|original)|keep (?:doing|going|it up)|same as before|(?:resume|back to) (?:the )?(?:normal|original|usual)")
PRAISE = (r"(?:nice|good|great|excellent) (?:job|work|stuff|shots?|pics?)|well done|thanks|thank you|looks? (?:good|great|solid|fine)"
          r"|came out (?:\w+ )?(?:sharp|clear|crisp|great|good|fine)|super (?:clear|crisp|sharp)")
SKIP = (_SKIP + r"|pass on|(?:stay|keep) (?:\w+ )?(?:away|clear|out)|(?:can|could) skip|leave (?:it |them )?out|left out|not needed"
         r"|(?:does|do)n'?t need|off the list|dont bother|don'?t bother")
PRIO = (_PRIO + r"|take (?:ur|your) time|close-?ups?|detailed|documented|(?:full|complete) coverage|sweep|plenty of"
         r"|(?:done|do it|do that|hit) (?:\w+ )?(?:asap|first|now)|hit the|extra (?:time|effort|passes|coverage)|really well")
REPORT = _REPORT + r"|rattl|weird|sound|smell|burning|knocked|came loose|broke\b|flapping|ticket|worried"
URGENT = _URGENT + r"|stop (?:ur|your|the) current|need you (?:over )?(?:at|there)"
NOT_URGENT = (r"no rush|no hurry|low priority|whenever|next time|when (?:you|ur|u) (?:get|are) (?:there|near|nearby|close)"
              r"|add it to the list|when (?:you|u) (?:get|have) a (?:chance|minute)|not urgent|later is fine")


def _neg(pattern: str, t: str) -> bool:
    return re.search(rf"\b(?:{NEG})\W+(?:\w+\W+){{0,2}}(?:{pattern})", t) is not None


def _cell(t: str) -> dict[str, int] | None:
    m = CELL_RC.search(t)
    if not m:
        return None
    r, c = [int(g) for g in m.groups() if g is not None][:2]
    return {"row": r, "col": c}


def _zone(t: str, zones: Sequence[str]) -> str | None:
    return extract(t, zones)["zone"] if POSITION.search(t) else None


def groups(text: str, zones: Sequence[str]) -> list[str]:
    """Clauses grouped by target: a clause naming a zone or a cell starts a group."""
    t = extract(text, zones)["text"]
    clauses = [c.strip(" ,.") for c in SPLIT.split(t) if c and c.strip(" ,.")]
    out: list[str] = []
    for c in clauses:
        target = bool(POSITION.search(c) or _cell(c))
        if out and target and (POSITION.search(out[-1]) or _cell(out[-1])):
            out.append(c)                                         # a second target: another group
        elif out:
            out[-1] = out[-1] + ". " + c                          # no target, or the group so far had none
        else:
            out.append(c)
    return out or [t]


def classify(g: str, zones: Sequence[str]) -> dict[str, Any]:
    cell, zone = _cell(g), _zone(g, zones)
    if zone is None:                                              # a zone type word that only one zone has
        zone = extract(g, zones)["zone"]
    skip = _has(SKIP, g) and not _neg(SKIP_CORE, g)
    prio = _has(PRIO, g) and not _neg(PRIO, g)
    report = _has(REPORT, g) and not _neg(REPORT, g)
    if _has(STRONG_NONE, g):
        return {"kind": "none", "zone": None, "cell": None, "urgent": False}
    if cell is not None:
        urgent = _has(URGENT, g) and not _has(NOT_URGENT, g)
        return {"kind": "cell_alert", "zone": None, "cell": cell, "urgent": bool(urgent)}
    if _neg(SKIP_CORE, g):                                         # "do not skip"
        kind = "report" if report else "prioritize" if prio else "none"
        return {"kind": kind, "zone": zone if kind != "none" else None, "cell": None, "urgent": False}
    if skip and prio:
        return {"kind": "unsure", "zone": zone, "cell": None, "urgent": False}
    if skip:
        return {"kind": "skip" if zone else "unsure", "zone": zone, "cell": None, "urgent": False}
    if report:
        return {"kind": "report" if zone else "unsure", "zone": zone, "cell": None, "urgent": False}
    if prio:
        return {"kind": "prioritize" if zone else "unsure", "zone": zone, "cell": None, "urgent": False}
    if _has(WEAK_NONE, g) or _has(PRAISE, g) or zone is None:
        return {"kind": "none", "zone": None, "cell": None, "urgent": False}
    return {"kind": "unsure", "zone": zone, "cell": None, "urgent": False}


def parse(text: str, zones: Sequence[str]) -> list[dict[str, Any]]:
    gs = groups(text, zones)
    answers = [classify(g, zones) for g in gs[:2]]
    real = [a for a in answers if a["kind"] != "none"]
    return real or [answers[0]]


def backup_needed(reading: Sequence[str], text: str, zones: Sequence[str]) -> bool:
    """The backup trigger: the keyword reading (controllers.message_reading.reading_of) asks for confirmation, or it
    is "none" while the text names a zone (position phrase) or a cell."""
    if "confirm" in reading:
        return True
    t = extract(text, zones)["text"]
    return list(reading) == ["none"] and bool(POSITION.search(t) or _cell(t))
