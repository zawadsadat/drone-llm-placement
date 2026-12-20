#!/usr/bin/env python
"""Message study: readings of the 36 development messages and their scores.

    python scripts/messages_dev.py keyword     the keyword parser
    python scripts/messages_dev.py llm         every model whose development readings exist (scripts/messages_read.py dev), alone and as backup
    python scripts/messages_dev.py summary     the table of every reader scored so far

A reading is correct, harmful, unsure or other (controllers/message_reading.score). Writes
RESULTS/messages/dev/<reader>.json (reading, class and answers per message) and RESULTS/messages/dev/SCORES.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from controllers import keyword_parser  # noqa: E402
from controllers.message_reading import five_kind, reading_of, score  # noqa: E402
from scripts.messages_common import MODEL_NAME, MODELS, OUT, ZONES, messages, zone_of_cell  # noqa: E402

DEV = OUT / "dev"
ORDER = ("correct", "harmful", "unsure", "other")


def evaluate(name: str, answers: dict[str, list], ms: list[dict], extra: dict | None = None, out_dir: Path | None = None) -> dict:
    """answers[message id] = list of five-kind answers -> per-message reading and class, and the counts."""
    zones = list(ZONES)
    rows, cnt, strict = {}, Counter(), 0
    for m in ms:
        ans = answers[m["id"]]
        rd = reading_of(ans, zones)
        cls = score(rd, m["accepted"], m["message_key"], zone_of_cell)
        st = five_kind(ans, zones) == m["situation_five"]
        rows[m["id"]] = {"reading": rd, "class": cls, "strict": st, "answers": ans, "kinds": m["kinds"]}
        cnt[cls] += 1
        strict += st
    res = {"reader": name, "messages": len(ms), **{k: cnt[k] for k in ORDER}, "strict": strict, "rows": rows, **(extra or {})}
    d = out_dir or DEV
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"{name}: correct {cnt['correct']}, harmful {cnt['harmful']}, unsure {cnt['unsure']}, other {cnt['other']}, strict {strict} of {len(ms)}")
    for m in ms:
        r = rows[m["id"]]
        if r["class"] != "correct":
            print(f"   {m['id']} [{m['kinds']}] {r['class']}: {' + '.join(r['reading'])}   (key: {' + '.join(m['message_key'])})")
    return res


def keyword(ms: list[dict], which: str = "dev", out_dir: Path | None = None) -> dict:
    zones = list(ZONES)
    return evaluate("keyword", {m["id"]: keyword_parser.parse(m["text"], zones) for m in ms}, ms, out_dir=out_dir)


def llm(ms: list[dict], which: str = "dev", out_dir: Path | None = None) -> list[dict]:
    zones = list(ZONES)
    kw = {m["id"]: keyword_parser.parse(m["text"], zones) for m in ms}
    fired = {m["id"]: keyword_parser.backup_needed(reading_of(kw[m["id"]], zones), m["text"], zones) for m in ms}
    out = []
    for model in MODELS:
        f = OUT / "llm" / which / f"{MODEL_NAME[model]}_r1.json"
        if not f.is_file():
            continue
        la = {r["id"]: (r["answers"] if r["answers"] else [None]) for r in json.loads(f.read_text())["rows"]}
        out.append(evaluate(f"llm_{model}", la, ms, {"model": model}, out_dir))
        out.append(evaluate(f"backup_{model}", {i: (la[i] if fired[i] else kw[i]) for i in fired}, ms,
                            {"model": model, "llm_calls": sum(fired.values()), "llm_called_on": sorted(i for i, x in fired.items() if x)}, out_dir))
    return out


def summary(out_dir: Path | None = None) -> int:
    d = out_dir or DEV
    L = ["# Scores of the readers on the development messages", "",
         "| reader | correct | harmful | unsure | other | strict five-kind | LLM calls (backup) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for f in sorted(d.glob("*.json")):
        r = json.loads(f.read_text())
        L.append(f"| {r['reader']} | {r['correct']} | {r['harmful']} | {r['unsure']} | {r['other']} | {r['strict']} | {r.get('llm_calls', '')} |")
    (d / "SCORES.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("keyword", "llm", "summary"))
    ap.add_argument("--set", default="dev", choices=("dev", "test"), help="score another message set with the same code (written to RESULTS/messages/<set>_scores)")
    a = ap.parse_args()
    out_dir = DEV if a.set == "dev" else OUT / f"{a.set}_scores"
    if a.cmd == "summary":
        return summary(out_dir)
    ms = messages(a.set)
    if a.cmd == "keyword":
        keyword(ms, a.set, out_dir)
    else:
        llm(ms, a.set, out_dir)
    return summary(out_dir)


if __name__ == "__main__":
    sys.exit(main())
