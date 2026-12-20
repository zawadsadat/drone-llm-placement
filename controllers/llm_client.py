"""Minimal OpenAI-compatible chat client for a vLLM server, with an on-disk answer cache.

Every call is cached by the SHA-256 of (model, messages, schema, max_tokens, temperature) in a
sqlite file, together with the latency measured when the answer is generated, so a second run on
the same cache file replays the same decisions. Standard library only."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def fixed_latency(config: dict[str, Any], role: str) -> float | None:
    """Seconds charged per call of `role` (adviser | controller), or None when the wall-clock latency is charged.

    llm.charged_latency = measured: each call is charged the latency measured for it.
    llm.charged_latency = fixed: every call is charged llm.fixed_latency_s[role], the single-stream
    median of the model (configs/llm_latency.yaml), for time, hover energy and inference energy."""
    l = config.get("llm") or {}
    mode = str(l.get("charged_latency", "measured"))
    if mode == "measured":
        return None
    if mode != "fixed":
        raise ValueError("llm.charged_latency must be measured or fixed")
    v = l.get("fixed_latency_s")
    v = v.get(role) if isinstance(v, dict) else v
    if v is None:
        raise ValueError(f"llm.charged_latency is fixed but llm.fixed_latency_s has no value for {role!r}")
    return float(v)


class LLMClient:
    def __init__(self, base_url: str, model: str, cache_path: str | Path | None, timeout_s: float = 120.0) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout_s = timeout_s
        self.db: sqlite3.Connection | None = None
        if cache_path:
            path = Path(cache_path)
            if not path.is_absolute():
                path = REPO_ROOT / path
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(path), timeout=60.0)
            self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, model TEXT, response TEXT, "
                            "latency_s REAL, tokens_in INTEGER, tokens_out INTEGER, created REAL)")
            self.db.commit()

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "LLMClient":
        """LLM_BASE_URL / LLM_MODEL / LLM_CACHE_PATH override the config. Unless LLM_CACHE_PATH is
        given, the cache file lives in a per-model directory: <cache dir>/<model>/<file>."""
        l = cfg.get("llm", {})
        model = os.environ.get("LLM_MODEL", l.get("model", "model"))
        cache = os.environ.get("LLM_CACHE_PATH")
        if cache is None and l.get("cache_path"):
            base = Path(l["cache_path"])
            cache = str(base.parent / model.replace("/", "__") / base.name)
        return cls(os.environ.get("LLM_BASE_URL", l.get("base_url", "http://127.0.0.1:8000/v1")), model, cache)

    @staticmethod
    def key(model: str, messages: list[dict], schema: dict, max_tokens: int, temperature: float) -> str:
        blob = json.dumps({"model": model, "messages": messages, "schema": schema, "max_tokens": max_tokens,
                           "temperature": temperature}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages: list[dict], schema: dict, max_tokens: int = 120, temperature: float = 0.0) -> dict[str, Any]:
        """Returns {text, latency_s, tokens_in, tokens_out, cached}."""
        k = self.key(self.model, messages, schema, max_tokens, temperature)
        if self.db is not None:
            row = self.db.execute("SELECT response, latency_s, tokens_in, tokens_out FROM cache WHERE key=?", (k,)).fetchone()
            if row:
                return {"text": row[0], "latency_s": row[1], "tokens_in": row[2], "tokens_out": row[3], "cached": True}
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                   "response_format": {"type": "json_schema",
                                       "json_schema": {"name": "drone_action", "schema": schema, "strict": True}}}
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            resp = json.loads(r.read())
        latency = time.perf_counter() - t0
        text = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage") or {}
        out = {"text": text, "latency_s": latency, "tokens_in": usage.get("prompt_tokens"),
               "tokens_out": usage.get("completion_tokens"), "cached": False}
        if self.db is not None:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?)",
                            (k, self.model, text, latency, out["tokens_in"], out["tokens_out"], time.time()))
            self.db.commit()
        return out
