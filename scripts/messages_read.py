#!/usr/bin/env python
"""Message study: readings of the messages by a served language model, one request at a time.
Start a server first (scripts/start_llm_server.sh sets LLM_BASE_URL and LLM_MODEL).

    python scripts/messages_read.py dev  --model g2b     the 36 development messages
    python scripts/messages_read.py test --model g2b     the 72 test messages

Each call makes three runs, each with its own empty answer cache, with the prompt form of the model
(configs/message_reading.yaml). Writes RESULTS/messages/llm/<set>/<model>_r<run>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from controllers.llm_client import LLMClient  # noqa: E402
from controllers.reading_prompt import answers_of, messages as prompt_messages, schema  # noqa: E402
from scripts.messages_common import MODEL_NAME, MODELS, OUT, ZONES, messages, settings  # noqa: E402

LLM = OUT / "llm"


def client(cache: Path) -> LLMClient:
    if cache.exists():
        raise SystemExit(f"{cache} exists: every reading run needs an empty cache")
    cache.parent.mkdir(parents=True, exist_ok=True)
    return LLMClient(os.environ["LLM_BASE_URL"], os.environ["LLM_MODEL"], cache)


def read_all(cl: LLMClient, ms: list[dict], with_reason: bool, max_tokens: int, temperature: float) -> list[dict]:
    zones = list(ZONES)
    out = []
    for m in ms:
        raw, err, lat, tin, tout = None, "", None, None, None
        try:
            r = cl.chat(prompt_messages(m["text"], zones, with_reason), schema(zones, with_reason), max_tokens, temperature)
            raw, lat, tin, tout = r["text"], r["latency_s"], r["tokens_in"], r["tokens_out"]
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:200]
        out.append({"id": m["id"], "raw": raw, "answers": answers_of(raw), "latency_s": lat, "tokens_in": tin, "tokens_out": tout, "error": err})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=("dev", "test"))
    ap.add_argument("--model", required=True, choices=MODELS)
    a = ap.parse_args()
    st = settings()
    ms = messages(a.which)
    name, errors = MODEL_NAME[a.model], 0
    for run in (1, 2, 3):
        cache = LLM / "cache" / a.which / f"{name}_r{run}.sqlite"
        t0 = time.time()
        rows = read_all(client(cache), ms, bool(st["with_reason"][a.model]), int(st["max_tokens"]), float(st["temperature"]))
        errors += sum(1 for r in rows if r["error"])
        f = LLM / a.which / f"{name}_r{run}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"model": name, "with_reason": bool(st["with_reason"][a.model]), "run": run, "messages": len(ms),
                                 "seconds": time.time() - t0, "rows": rows}, indent=1))
        print(f"{a.which} {name} run {run}: {len(rows)} messages, {sum(1 for r in rows if r['error'])} errors, {time.time() - t0:.0f}s", flush=True)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
