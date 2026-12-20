#!/usr/bin/env python
"""Message study: the report and its tables, from the stored readings and flight records.

    python scripts/messages_report.py                      RESULTS/messages/REPORT.md and RESULTS/messages/tables/

Tables: readings_summary.csv (every reader: correct, harmful, unsure, other, McNemar against the keyword parser),
readings.csv (every reader's reading of every message), missions.csv (both grids: metrics per system, cell and
seed set, with paired differences and both intervals), placement_contrasts.csv, verdicts.csv (the eight predictions
of PREDICTIONS.md).

Statistics: differences are paired by message and seed. Interval (i) is the Student t interval over missions.
Interval (ii) is a bootstrap clustered by message: 10,000 resamples of the messages with replacement, each drawn
message's seeds resampled with replacement; the interval is the 2.5th to 97.5th percentile, and the two-sided p is
2 x the smaller of the shares of resamples at or below and at or above zero. Readings are compared with the exact
two-sided McNemar test. The secondary predictions are judged with the Holm procedure at 5% on each seed set.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from controllers.message_reading import five_kind, score  # noqa: E402
from scripts.messages_common import MODEL_LABEL, MODELS, OUT, ZONES, messages, zone_of_cell  # noqa: E402
from scripts.messages_flights import MAIN_CELLS, MAIN_SYSTEMS, PLACE_CELLS, PLACE_SYSTEMS, cell_name, sysdir  # noqa: E402

RUNS = OUT / "runs"
BLOCK = "mission"                                            # the block of a flight record with the mission's fields
B, BOOT_SEED, EXTRA = 10_000, 20261208, tuple(range(1, 12))
EDGE = 0.0005
READERS = ("keyword", "llm:g2b", "llm:l3b", "llm:g8b", "backup:g2b", "backup:l3b", "backup:g8b")
LABEL = {"ignored": "Message ignored", "perfect": "Perfect reading (situation)", "message_key": "Message key", "keyword": "Keyword parser",
         "ask:30": "Keyword + ask (30 s)", "ask:10": "Keyword + ask (10 s)", "ask:90": "Keyword + ask (90 s)",
         "onboard:g2b": "Keyword + onboard Granite 2B", "onboard:g2b:x5": "Keyword + onboard Granite 2B, latency x5",
         "ground:g2b": "Keyword + ground Granite 2B", "ground:g8b": "Keyword + ground Granite 8B",
         **{f"llm:{k}": f"{v} alone" for k, v in MODEL_LABEL.items()}, **{f"backup:{k}": f"Keyword, {v} as backup" for k, v in MODEL_LABEL.items()}}
METRICS = (("primary", "timely recall (primary)"), ("unweighted", "unweighted timely recall"), ("eventual", "eventual recall"),
           ("target", "defects detected in the target zones and cells"), ("target_on_time", "the same, within the deadline"))


# ---------------------------------------------------------------- statistics
def t_interval(d: np.ndarray) -> tuple[float, float, float, int]:
    from scipy import stats
    x = d[np.isfinite(d)]
    n = x.size
    if n < 2:
        return (float(x.mean()) if n else float("nan")), float("nan"), float("nan"), n
    m, h = float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return m, m - h, m + h, n


class Boot:
    """Clustered bootstrap: messages with replacement, each drawn message's seeds with replacement."""

    def __init__(self, n_msgs: int, seed: int) -> None:
        self.rng, self.n_msgs, self.cache = np.random.default_rng(seed), n_msgs, {}

    def weights(self, n: int, subset: tuple[int, ...]) -> np.ndarray:
        key = (n, subset)
        if key not in self.cache:
            k, idx = len(subset), np.array(subset)
            W = np.zeros((B, self.n_msgs, n), dtype=np.float32)
            for lo in range(0, B, 1000):
                step = min(1000, B - lo)
                M = idx[self.rng.integers(0, k, size=(step, k))]
                Cn = self.rng.multinomial(n, np.full(n, 1.0 / n), size=(step, k)).astype(np.float32)
                np.add.at(W[lo:lo + step], (np.arange(step)[:, None].repeat(k, 1), M), Cn)
            self.cache[key] = W.reshape(B, self.n_msgs * n)
        return self.cache[key]

    def many(self, D: np.ndarray, subset: tuple[int, ...] | None = None) -> np.ndarray:
        """D: (K, messages, seeds) -> (K, 4): mean, 2.5th, 97.5th percentile, two-sided bootstrap p."""
        K, nm, n = D.shape
        subset = tuple(range(nm)) if subset is None else tuple(subset)
        out = np.full((K, 4), np.nan)
        if not subset:
            return out
        W = self.weights(n, subset)
        mask = np.zeros(nm, dtype=bool)
        mask[list(subset)] = True
        Dm = np.where(mask[None, :, None], D, np.nan).reshape(K, -1)
        V = np.isfinite(Dm)
        Z = np.where(V, Dm, 0.0).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            stat = (W @ Z.T) / (W @ V.T.astype(np.float32))
            out[:, 0] = Z.sum(1) / V.sum(1)
        for j in range(K):
            x = stat[:, j][np.isfinite(stat[:, j])]
            if x.size > B // 2:
                out[j, 1], out[j, 2] = np.percentile(x, [2.5, 97.5])
                out[j, 3] = min(1.0, 2.0 * min((int((x <= 0).sum()) + 1) / (x.size + 1), (int((x >= 0).sum()) + 1) / (x.size + 1)))
        return out


def holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    keep, ok = [False] * len(ps), True
    for rank, i in enumerate(order):
        ok = ok and ps[i] <= alpha / (len(ps) - rank)
        keep[i] = ok
    return keep


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n)


def near(lo: float, hi: float) -> bool:
    """An end of the interval lies within EDGE of zero. An interval that is exactly [0, 0] (every difference is zero) is decided."""
    if lo == 0 and hi == 0:
        return False
    return bool(np.isfinite(lo) and np.isfinite(hi) and min(abs(lo), abs(hi)) < EDGE)


def excl(lo: float, hi: float) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def verdict(xs: list[tuple[float, float]]) -> str:
    """Label of a paired difference. xs: interval (ii) per bootstrap seed, the main seed first."""
    lo, hi = xs[0]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    if lo == 0 and hi == 0:
        return "no difference detected"
    if near(lo, hi) or len({(a > 0, b < 0) for a, b in xs}) > 1:
        return "not decided"
    return "positive" if lo > 0 else ("negative" if hi < 0 else "no difference detected")


def cellfmt(m, i, ii, v: str = "", nd: int = 3) -> str:
    if not np.isfinite(m):
        return "n/a"
    mark = {"positive": " *", "negative": " *", "not decided": " ?"}.get(v, "")
    return f"{m:+.{nd}f} [{i[0]:+.{nd}f}, {i[1]:+.{nd}f}] [{ii[0]:+.{nd}f}, {ii[1]:+.{nd}f}]{mark}"


def table(head: list[str], body: list[list], right_from: int = 1) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i < right_from else "---:" for i in range(len(head))) + "|"]
    return out + ["| " + " | ".join(str(x) for x in r) + " |" for r in body] + [""]


# ---------------------------------------------------------------- loading of flights
FIELDS = ("primary", "unweighted", "eventual", "target", "target_on_time")


def read(a: tuple) -> tuple | None:
    ci, si, mi, ki, path = a
    try:
        r = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    h = r[BLOCK]
    tgt = tot = 0
    for p in h["parts"]:
        if "cell" in p:
            tgt += int(bool(p["cell_detected"]) and bool(p["cell_defect"]))
            tot += int(bool(p["cell_detected_on_time"]) and bool(p["cell_defect"]))
        elif "zone_detected" in p:
            tgt += int(p["zone_detected"])
            tot += int(p["zone_detected_on_time"])
    has_target = any(("cell" in p) or ("zone_detected" in p) for p in h["parts"])
    total = h["defects_total"]
    v = (r["metrics"]["timely_weighted_recall"] if total else float("nan"), h["unweighted_timely_recall"] if total else float("nan"),
         r["metrics"]["weighted_recall"] if total else float("nan"), tgt if has_target else float("nan"), tot if has_target else float("nan"))
    return ci, si, mi, ki, [float("nan") if x is None else float(x) for x in v], r["metrics"]["termination"] == "landed"


def load(which: str, cells: list[tuple[dict, tuple]], ms: list[dict], seeds: list[int], workers: int) -> dict:
    """cells: [(cell, systems)] -> arrays A[field][(cell index, system)] of shape (messages, seeds)."""
    tasks = []
    for ci, (cell, systems) in enumerate(cells):
        for s in systems:
            d = RUNS / which / cell_name(cell) / sysdir(s)
            tasks += [(ci, s, mi, ki, str(d / m["id"] / f"seed{seed}.json")) for mi, m in enumerate(ms) for ki, seed in enumerate(seeds)]
    A = {f: {} for f in FIELDS}
    landed, n = 0, 0
    with Pool(workers) as pool:
        for res in pool.imap_unordered(read, tasks, chunksize=256):
            if res is None:
                continue
            ci, s, mi, ki, vals, ld = res
            for f, x in zip(FIELDS, vals):
                A[f].setdefault((ci, s), np.full((len(ms), len(seeds)), np.nan))[mi, ki] = x
            landed += ld
            n += 1
    return {"A": A, "landed": landed, "n": n, "expected": len(tasks)}


# ---------------------------------------------------------------- main
def main() -> int:  # noqa: C901, PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="test", choices=("dev", "test"))
    ap.add_argument("--seedsets", default="0-29,200-229")
    ap.add_argument("--out", type=Path, default=None, help="where REPORT.md and tables go (default RESULTS/messages)")
    a = ap.parse_args()
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 4)
    out = a.out or OUT
    TAB = out / "tables"
    TAB.mkdir(parents=True, exist_ok=True)
    ms = messages(a.set)
    nm = len(ms)
    ss = [tuple(int(x) for x in s.split("-")) for s in a.seedsets.split(",")]
    SETS = {f"{lo}-{hi}": list(range(lo, hi + 1)) for lo, hi in ss}
    seeds = [s for v in SETS.values() for s in v]
    SL = {}
    k = 0
    for name, v in SETS.items():
        SL[name] = slice(k, k + len(v))
        k += len(v)
    if len(SETS) > 1:
        SL["pooled"] = slice(0, k)
    R = json.loads((OUT / "readings" / f"{a.set}.json").read_text())
    st = R["settings"]
    zones = list(ZONES)
    KINDS = list(dict.fromkeys(m["kinds"] for m in ms))
    kidx = {kd: tuple(i for i, m in enumerate(ms) if m["kinds"] == kd) for kd in KINDS}

    L = ["# Message study: operator messages, a language model as backup reader, and where it runs", "",
         "The predictions and their pass criteria are in `PREDICTIONS.md`.", ""]

    # ================================================================ 1. development scores
    L += ["## 1. Scores on the development messages", ""]
    dev_dir = OUT / "dev"
    rd_dev = {}
    for f in sorted(dev_dir.glob("*.json")):
        r = json.loads(f.read_text())
        rd_dev[r["reader"]] = r
    rows = [[r["reader"], r["correct"], r["harmful"], r["unsure"], r["other"], r["strict"], r.get("llm_calls", "")] for r in rd_dev.values()]
    L += table(["reader", "correct", "harmful", "unsure", "other", "strict five-kind", "LLM calls (backup)"], rows)
    L += [f"Settings (`configs/message_reading.yaml`): reason asked first per model {st['with_reason']}; latency charged per reading (s) {st['latency_s']}.", ""]

    # ================================================================ 2. readings
    cls = {r: {m["id"]: score(R[r][m["id"]], m["accepted"], m["message_key"], zone_of_cell) for m in ms} for r in READERS}
    key_cls = {m["id"]: score(m["message_key"], m["accepted"], m["message_key"], zone_of_cell) for m in ms}
    # Five-kind answers of each reader; a backup reader's answers are composed as its readings are.
    ans = {r: R["answers"][r] for r in READERS if r in R["answers"]}
    for k_ in MODELS:
        ans[f"backup:{k_}"] = {m["id"]: (R["answers"][f"llm:{k_}"][m["id"]] if R["trigger"][m["id"]] else R["answers"]["keyword"][m["id"]]) for m in ms}
    strict = {r: sum(1 for m in ms if five_kind(ans[r][m["id"]] or [None], zones) == m["situation_five"]) for r in READERS}
    calls = sum(1 for m in ms if R["trigger"][m["id"]])
    L += [f"## 2. Readings of the {a.set} messages", ""]
    body = []
    for r in READERS:
        c = Counter(cls[r].values())
        body.append([LABEL[r], c["correct"], c["harmful"], c["unsure"], c["other"], strict[r], calls if r.startswith("backup") else ""])
    L += [f"{nm} messages. Exclusive classes: correct, harmful, unsure, other. The message key itself is correct on {sum(1 for v in key_cls.values() if v == 'correct')} of {nm} "
          "(a check of the keys).", ""]
    L += table(["reader", "correct", "harmful", "unsure", "other", "strict five-kind (situation)", "LLM calls"], body)
    groups = [("all", tuple(range(nm)))] + [(f"kind: {kd}", kidx[kd]) for kd in KINDS] + \
             [("two-part messages", tuple(i for i, m in enumerate(ms) if " + " in m["kinds"])), ("message key differs from situation", tuple(i for i, m in enumerate(ms) if m["differs"]))]
    body = []
    for gname, gi in groups:
        row = [gname, len(gi)]
        for r in READERS:
            c = Counter(cls[r][ms[i]["id"]] for i in gi)
            row.append(f"{c['correct']}/{c['harmful']}/{c['unsure']}")
        body.append(row)
    L += ["Correct / harmful / unsure by group:", ""]
    L += table(["group", "messages"] + [LABEL[r] for r in READERS], body, 1)
    body, mcn = [], {}
    for r in READERS:
        if r == "keyword":
            continue
        b = sum(1 for m in ms if cls[r][m["id"]] == "correct" and cls["keyword"][m["id"]] != "correct")
        c = sum(1 for m in ms if cls[r][m["id"]] != "correct" and cls["keyword"][m["id"]] == "correct")
        mcn[r] = (b, c, mcnemar(b, c))
        body.append([LABEL[r], b, c, f"{mcn[r][2]:.4g}"])
    wrong = [m for m in ms if cls["keyword"][m["id"]] != "correct"]
    wu = sum(1 for m in wrong if "confirm" in R["keyword"][m["id"]])
    L += [f"The keyword parser reads {len(wrong)} of {nm} messages wrongly: {wu} of them with \"unsure\" (the reading contains `confirm`) and {len(wrong) - wu} without. "
          f"The backup trigger fires on {calls} of {nm} messages.", ""]
    L += ["McNemar tables against the keyword parser (b = correct for the system and not for the keyword parser; c = the reverse; exact two-sided p):", ""]
    L += table(["system", "b", "c", "p"], body)
    body = []
    for model in MODELS:
        runs = R["llm_runs"][model]
        if len(runs) < 3:
            continue
        all3 = sum(1 for m in ms if sorted(runs[0][m["id"]]) == sorted(runs[1][m["id"]]) == sorted(runs[2][m["id"]]))
        pair = sum(sorted(runs[x][m["id"]]) == sorted(runs[y][m["id"]]) for m in ms for x, y in ((0, 1), (0, 2), (1, 2))) / (3 * nm)
        cas = [{i: (runs[j][i] if R["trigger"][i] else R["keyword"][i]) for i in R["keyword"]} for j in range(3)]
        call = sum(1 for m in ms if sorted(cas[0][m["id"]]) == sorted(cas[1][m["id"]]) == sorted(cas[2][m["id"]]))
        body.append([MODEL_LABEL[model], f"{all3} of {nm}", f"{pair:.3f}", f"{call} of {nm}"])
    L += ["Agreement across the three readings (each with its own empty cache):", ""]
    L += table(["model", "alone: all three equal", "alone: pairwise", "as backup: all three equal"], body)
    dev_name = {"keyword": "keyword", **{f"llm:{k_}": f"llm_{k_}" for k_ in MODELS}, **{f"backup:{k_}": f"backup_{k_}" for k_ in MODELS}}
    body = []
    for r in READERS:
        d = rd_dev.get(dev_name[r])
        tc = Counter(cls[r].values())["correct"] / nm
        if d:
            body.append([LABEL[r], f"{d['correct'] / d['messages']:.1%}", f"{tc:.1%}", f"{tc - d['correct'] / d['messages']:+.1%}"])
    if body:
        L += [f"Share of messages read correctly, development against {a.set}:", ""]
        L += table(["reader", "development", a.set, "difference"], body)

    # ================================================================ load the flights
    cells = [(c, MAIN_SYSTEMS) for c in MAIN_CELLS] + [(c, PLACE_SYSTEMS) for c in PLACE_CELLS]
    F = load(a.set, cells, ms, seeds, workers)
    A = F["A"]
    boot = Boot(nm, BOOT_SEED)
    extra = [Boot(nm, s) for s in EXTRA]

    def D(metric: str, ci: int, s: str, b: str, sl: slice, cj: int | None = None) -> np.ndarray:
        return (A[metric][(ci, s)] - A[metric][(cj if cj is not None else ci, b)])[:, sl]

    def diffstats(Ds: list[np.ndarray], subset=None, check: bool = False) -> list[dict]:
        St = np.stack(Ds)
        bt = boot.many(St, subset)
        xs = [[(bt[j, 1], bt[j, 2])] for j in range(len(Ds))]
        ps = [[bt[j, 3]] for j in range(len(Ds))]
        if check:
            for bx in extra:
                e = bx.many(St, subset)
                for j in range(len(Ds)):
                    xs[j].append((e[j, 1], e[j, 2]))
                    ps[j].append(e[j, 3])
        res = []
        for j, d in enumerate(Ds):
            dd = d if subset is None else np.where(np.isin(np.arange(nm), subset)[:, None], d, np.nan)
            m, lo, hi, n = t_interval(dd)
            res.append({"mean": m, "i": (lo, hi), "ii": xs[j][0], "p": ps[j][0], "ps": ps[j], "xs": xs[j], "n": n, "verdict": verdict(xs[j])})
        return res

    L += ["## 3. Flights", "", f"Flights found: {F['n']:,} of {F['expected']:,}; landed: {F['landed']:,}.", "",
          "Intervals: `[i]` Student t over missions; `[ii]` bootstrap clustered by message (10,000 resamples). A star marks an interval (ii) that excludes zero; a question "
          "mark a difference that is not decided (an end within 0.0005 of zero, or a change of sign with the bootstrap seed among 12 seeds).", ""]
    export_rows = []

    def grid_section(title: str, gcells: list[int], systems: tuple, bases: tuple) -> None:
        nonlocal L
        L += [f"## {title}", ""]
        for ci in gcells:
            cell = cells[ci][0]
            for sset, sl in SL.items():
                L += [f"### {cell_name(cell)}; seeds {sset}", ""]
                body = []
                for s in systems:
                    body.append([LABEL[s]] + [f"{np.nanmean(A[mt][(ci, s)][:, sl]):.3f}" for mt, _ in METRICS])
                L += table(["system"] + [x for _, x in METRICS], body)
                for mt, mlab in METRICS[:3]:
                    body = []
                    pairs = [(s, b) for s in systems for b in bases if s != b]
                    stt = diffstats([D(mt, ci, s, b, sl) for s, b in pairs], check=(mt in ("primary", "unweighted") and sset != "pooled"))
                    res = dict(zip(pairs, stt))
                    for s in systems:
                        body.append([LABEL[s]] + ["" if s == b else cellfmt(res[(s, b)]["mean"], res[(s, b)]["i"], res[(s, b)]["ii"], res[(s, b)]["verdict"]) for b in bases])
                        if mt == "primary":
                            export_rows.append((cell, sset, s, ci, sl, {b: res.get((s, b)) for b in bases}))
                    L += [f"Differences, {mlab}: difference [i] [ii]", ""]
                    L += table(["system"] + [f"minus {LABEL[b]}" for b in bases], body)
                if sset == "pooled" or len(SL) == 1:
                    body = []
                    for kd in KINDS:
                        stt = diffstats([D("primary", ci, s, bases[-1], sl) for s in systems if s != bases[-1]], kidx[kd])
                        body.append([kd, len(kidx[kd])] + [f"{x['mean']:+.3f} [{x['ii'][0]:+.3f}, {x['ii'][1]:+.3f}]" for x in stt])
                    L += [f"By message kind, timely recall minus {LABEL[bases[-1]]}: difference [ii]", ""]
                    L += table(["kind", "messages"] + [LABEL[s] for s in systems if s != bases[-1]], body, 2)

    nmain = len(MAIN_CELLS)
    BASES = ("perfect", "ignored", "keyword")
    grid_section("4. Main grid (normal link, message typed at the base, the model reads on the drone)", list(range(nmain)), MAIN_SYSTEMS, BASES)
    grid_section("5. Placement grid (low battery, information on)", list(range(nmain, len(cells))), PLACE_SYSTEMS, BASES)

    # ================================================================ 6. predictions
    at6 = len(L)
    L += ["## 6. Verdicts", ""]
    ci_key = next(i for i, (c, _) in enumerate(cells) if c["grid"] == "main" and c["battery"] == "low" and c["information"] == "on")
    pci = {(c["link"], c["origin"]): i for i, (c, _) in enumerate(cells) if c["grid"] == "placement"}
    b, c, p = mcn["backup:g2b"]
    hk = Counter(cls["keyword"].values())["harmful"]
    hc = Counter(cls["backup:g2b"].values())["harmful"]
    h1 = b > c and p < 0.05 and hc <= hk + 2
    vrows = [["H1", "n/a", f"b = {b}, c = {c}, exact two-sided McNemar p = {p:.5f}; harmful: backup {hc}, keyword {hk}", "holds" if h1 else "fails"]]
    body = [["H1", vrows[0][2], "**holds**" if h1 else "**fails**"]]
    sec = {"H3": (ci_key, "backup:g2b", pci[("normal", "base")], "ask:30"), "H4": (pci[("poor", "site")], "onboard:g2b", pci[("poor", "site")], "ground:g2b"),
           "H5": (pci[("good", "base")], "ground:g8b", pci[("good", "base")], "onboard:g2b"), "H6": (pci[("poor", "site")], "onboard:g2b", pci[("poor", "site")], "ask:30")}
    per_set = {}
    for sset, sl in SL.items():
        if sset == "pooled":
            continue
        h2 = diffstats([D("primary", ci_key, "backup:g2b", "keyword", sl)], check=True)[0]
        stt = diffstats([D("primary", ci_key, "llm:g2b", "keyword", sl)] + [(A["primary"][(c1, s1)] - A["primary"][(c2, s2)])[:, sl] for c1, s1, c2, s2 in sec.values()], check=True)
        per_set[sset] = (h2, dict(zip(["H2b"] + list(sec), stt)))

    def show(k, x):
        return f"seeds {k}: {x['mean']:+.5f}, interval (ii) {x['ii'][0]:+.5f} to {x['ii'][1]:+.5f}"
    # H2: the lower end of interval (ii) decides, on each seed set
    h2_by_seed = [all(v[0]["xs"][j][0] > 0 for v in per_set.values()) for j in range(len(EXTRA) + 1)]
    h2_nd = len(set(h2_by_seed)) > 1 or any(abs(v[0]["xs"][0][0]) < EDGE for v in per_set.values())
    h2_v = "not decided" if h2_nd else ("holds" if h2_by_seed[0] else "fails")
    body.append(["H2", "; ".join(show(k, v[0]) for k, v in per_set.items()) + "; lower ends decide", f"**{h2_v}**"])
    vrows.append(["H2", "; ".join(per_set), body[-1][1], h2_v])
    # Secondary predictions: Holm at 5% over six p values on each seed set. "Not decided": the Holm decision of the prediction changes
    # among the 12 bootstrap seeds, or its deciding interval end lies within EDGE of zero (the lower end; the upper end for H5).
    b1, c1, p1 = mcn["llm:g2b"]
    names = ["H2b", "H1b", "H3", "H4", "H5", "H6"]
    for h in names:
        parts, by_seed, near_end, holm_flip = [], [True] * (len(EXTRA) + 1), False, False
        for sset, (_, stt) in per_set.items():
            rej = []
            for j in range(len(EXTRA) + 1):
                ps = [stt[n_]["ps"][j] if n_ != "H1b" else p1 for n_ in names]
                r = holm(ps)[names.index(h)]
                rej.append(r)
                if h == "H1b":
                    ok = b1 > c1 and r
                elif h == "H5":
                    ok = not (stt[h]["mean"] < 0 and r)
                else:
                    ok = stt[h]["mean"] > 0 and r
                by_seed[j] = by_seed[j] and ok
            holm_flip = holm_flip or len(set(rej)) > 1
            if h == "H1b":
                parts.append(f"seeds {sset}: b = {b1}, c = {c1}, exact McNemar p {p1:.5f}, Holm {'rejects' if rej[0] else 'does not reject'}")
                continue
            x = stt[h]
            end_ = x["ii"][1] if h == "H5" else x["ii"][0]
            near_end = near_end or abs(end_) < EDGE
            parts.append(show(sset, x) + f", bootstrap p {x['p']:.5f}, Holm {'rejects' if rej[0] else 'does not reject'}")
        v = "not decided" if (holm_flip or near_end) else ("holds" if by_seed[0] else "fails")
        body.append([h, "; ".join(parts) + ("; the upper end decides" if h == "H5" else "; the lower end decides" if h != "H1b" else ""), f"**{v}**"])
        vrows.append([h, "; ".join(per_set), body[-1][1], v])
    L += table(["prediction", "deciding numbers (five decimals)", "verdict"], body, 2)
    with (TAB / "verdicts.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prediction", "seed_sets", "deciding_numbers", "verdict"])
        w.writerows(vrows)

    # ================================================================ 7. messages each backup reader reads differently
    L += ["## 7. Messages each backup reader reads differently from the keyword parser", ""]
    body = []
    for model in MODELS:
        diff_i = tuple(i for i, m in enumerate(ms) if sorted(R[f"backup:{model}"][m["id"]]) != sorted(R["keyword"][m["id"]]))
        row = [LABEL[f"backup:{model}"], len(diff_i), ", ".join(ms[i]["id"] for i in diff_i) or "none"]
        for sset, sl in SL.items():
            if diff_i:
                x = diffstats([D("primary", ci_key, f"backup:{model}", "keyword", sl)], diff_i)[0]
                row.append(cellfmt(x["mean"], x["i"], x["ii"], x["verdict"]))
            else:
                row.append("n/a")
        body.append(row)
    L += ["Main grid, low battery and information on; timely recall, backup reader minus keyword parser on those messages alone:", ""]
    L += table(["system", "messages", "which"] + [f"seeds {k_}" for k_ in SL], body, 3)

    # ================================================================ 5a. placement contrasts
    # Computed last (the bootstrap weights of the full message set are cached by then) and inserted before the verdicts.
    pc_rows, P = [], []
    models = ("onboard:g2b", "onboard:g2b:x5", "ground:g2b", "ground:g8b")
    fams = [("onboard Granite 2B, latency x1 minus x5", [("onboard:g2b", "onboard:g2b:x5")], "same"),
            ("ground minus onboard Granite 2B", [("ground:g2b", "onboard:g2b")], "same"),
            ("ask (10 s) minus ask (90 s)", [("ask:10", "ask:90")], "same"),
            ("ask (10 s) minus ask (30 s), ask (30 s) minus ask (90 s)", [("ask:10", "ask:30"), ("ask:30", "ask:90")], "same"),
            ("ask (30 s) minus each model", [("ask:30", s_) for s_ in models], "same"),
            ("ask (10, 30 or 90 s) minus each model", [(q, s_) for q in ("ask:10", "ask:30", "ask:90") for s_ in models], "same"),
            ("origin base minus origin site, every system", [(s_, s_) for s_ in PLACE_SYSTEMS], "origin")]
    for fname, pairs, how in fams:
        xs = []
        for (link, origin), ci in sorted(pci.items()):
            if how == "origin" and origin != "base":
                continue
            for sset, sl in SL.items():
                if sset == "pooled":
                    continue
                cj = pci[(link, "site")] if how == "origin" else ci
                stt = diffstats([D("primary", ci, s1, s2, sl, cj) for s1, s2 in pairs])
                for (s1, s2), x in zip(pairs, stt):
                    cellname = f"link {link}" + ("" if how == "origin" else f", origin {origin}")
                    xs.append((cellname, sset, s1, s2, x))
                    pc_rows.append([fname, cellname, sset, LABEL[s1], LABEL[s2], f"{x['mean']:.5f}", f"{x['i'][0]:.5f}", f"{x['i'][1]:.5f}",
                                    f"{x['ii'][0]:.5f}", f"{x['ii'][1]:.5f}", f"{x['p']:.4g}", int(excl(*x["ii"]))])
        ms_ = [x["mean"] for *_, x in xs]
        big = max(xs, key=lambda t: abs(t[4]["mean"]))
        P.append([fname, len(xs), f"{min(ms_):+.4f} to {max(ms_):+.4f}", sum(1 for v in ms_ if v > 0), sum(1 for *_, x in xs if excl(*x["ii"])),
                  f"{big[4]['mean']:+.4f} [{big[4]['ii'][0]:+.4f}, {big[4]['ii'][1]:+.4f}] ({LABEL[big[2]]} minus {LABEL[big[3]]}, {big[0]}, seeds {big[1]})"])
    sec5a = ["## 5a. Placement contrasts", "",
             "Timely recall, placement grid, every link and origin cell, each seed set separately; interval (ii). "
             "The rows are summaries; every comparison is in `tables/placement_contrasts.csv`.", ""]
    sec5a += table(["contrast", "comparisons", "means", "means above zero", "intervals (ii) excluding zero", "largest in size, [ii]"], P, 1)
    L[at6:at6] = sec5a
    with (TAB / "placement_contrasts.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["contrast", "cell", "seeds", "system", "minus", "mean", "ci95_missions_low", "ci95_missions_high", "ci95_by_message_low", "ci95_by_message_high",
                    "p_by_message", "by_message_excludes_zero"])
        w.writerows(pc_rows)

    (out / "REPORT.md").write_text("\n".join(L) + "\n")

    # ================================================================ tables
    with (TAB / "readings.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["message", "kinds", "differs"] + list(READERS))
        for m in ms:
            w.writerow([m["id"], m["kinds"], m["differs"]] + [" + ".join(R[r][m["id"]]) + f" [{cls[r][m['id']]}]" for r in READERS])
    with (TAB / "readings_summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["reader", "messages", "correct", "harmful", "unsure", "other", "strict_five_kind", "correct_two_part", "two_part_messages", "correct_key_differs",
                    "key_differs_messages", "mcnemar_b_vs_keyword", "mcnemar_c_vs_keyword", "mcnemar_p_vs_keyword"])
        two = [m for m in ms if " + " in m["kinds"]]
        dif = [m for m in ms if m["differs"]]
        for r in READERS:
            c = Counter(cls[r].values())
            bb, cc, pp = mcn.get(r, ("", "", ""))
            w.writerow([LABEL[r], nm, c["correct"], c["harmful"], c["unsure"], c["other"], strict[r], sum(1 for m in two if cls[r][m["id"]] == "correct"), len(two),
                        sum(1 for m in dif if cls[r][m["id"]] == "correct"), len(dif), bb, cc, f"{pp:.5g}" if pp != "" else ""])
    with (TAB / "missions.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        head = ["grid", "battery", "information", "link", "origin", "seeds", "system", "missions"] + [f"{mt}_mean" for mt, _ in METRICS]
        for bname in ("perfect_reading", "message_ignored", "keyword"):
            head += [f"timely_minus_{bname}_{x}" for x in ("mean", "ci95_missions_low", "ci95_missions_high", "ci95_by_message_low", "ci95_by_message_high", "p_by_message", "verdict")]
        w.writerow(head)
        for cell, sset, s, ci, sl, res in export_rows:
            row = [cell["grid"], cell["battery"], cell["information"], cell["link"], cell["origin"], sset, LABEL[s], int(np.isfinite(A["primary"][(ci, s)][:, sl]).sum())]
            row += [f"{np.nanmean(A[mt][(ci, s)][:, sl]):.4f}" for mt, _ in METRICS]
            for b_ in BASES:
                x = res.get(b_)
                row += ([""] * 7) if x is None else [f"{x['mean']:.4f}", f"{x['i'][0]:.4f}", f"{x['i'][1]:.4f}", f"{x['ii'][0]:.4f}", f"{x['ii'][1]:.4f}", f"{x['p']:.4g}", x["verdict"]]
            w.writerow(row)
    (TAB / "summary.json").write_text(json.dumps({"flights": F["n"], "expected": F["expected"], "mcnemar": {k_: list(v) for k_, v in mcn.items()},
                                                  "verdicts": {r[0]: r[3] for r in vrows}}, indent=1, default=float))
    print("\n".join(L[:120]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
