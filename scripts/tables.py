#!/usr/bin/env python
"""Tables and figures of the classical and the LLM-in-the-loop experiments, computed from stored records.

    python scripts/tables.py list                 the names and what each one holds
    python scripts/tables.py relay_vs_planners    one table or figure
    python scripts/tables.py all                  every table and figure whose records exist

Records are read from RESULTS (scripts/common.py; the folder can be set with RESULTS_DIR):

    RESULTS/runs/<set>/<scenario>/<controller>/seed<N>.json          classical flights
    RESULTS/llm/runs/<set>/<scenario>/<variant>/seed<N>.json         flights with an LLM in the loop
    RESULTS/llm/latency/<model>.json                                 single-stream latency measurements
    data/scores/image_scores.csv, configs/tables/backend_threshold.yaml   detector tables (no flight needed)

Output goes to RESULTS/tables/. Every number is computed here; none is typed by hand.

Columns ending in `_mean` and `_ci95` are the mean and the half-width of the 95% Student t interval over the
seeds. Differences are paired by seed. Every paired difference X (columns X_mean and X_ci95) also has

    X_p                  two-sided paired t test over the seeds
    X_significant        yes if the 95% interval excludes zero (not corrected for multiple comparisons);
                         "not decided" if the interval end nearest to zero lies within 0.0005 of zero
    X_significant_holm   yes if significant at 5% after a Holm correction within its family: all paired
                         differences of the table, per seed set where the table has seed sets

The size of every family is written to RESULTS/tables/holm_families.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from controllers import LABELS as LABEL  # noqa: E402
from scripts.common import (C, E, LEVELS, LINKS, LLM_SCENARIOS, MODEL_LABEL, MODEL_NAME, RESULTS, SCORES, STRESS, T, TABLES_DIR, ci,  # noqa: E402
                            load_runs, seeds_of)

OUT = RESULTS / "tables"
RUNS = RESULTS / "runs"
LLM = RESULTS / "llm" / "runs"
STD, FRESH, ALL = seeds_of("0-29"), seeds_of("200-229"), seeds_of("0-29,200-229")
SEEDSETS = (("0-29", STD), ("200-229", FRESH), ("0-29 and 200-229", ALL))
NSET = ("0-29", "200-229", "0-29 and 200-229", "pooled")
CTRL = ("relay", "greedy", "receding_horizon", "oracle_visit", "oracle_skip")
WEIGHTED = ("greedy", "receding_horizon", "oracle_visit", "oracle_skip")       # controllers whose choices use the two cost weights
FOUR = ("relay", "greedy", "receding_horizon", "oracle_skip")
MODE = {"blocking": "waiting", "nonblocking": "non-waiting"}
DIFF_WORDS = ("minus", "change", "difference", "choice_part", "hover_part", "energy_only", "delayed_planner")       # a column X_mean with one of these words is a paired difference
EDGE = 0.0005                                             # a verdict whose deciding interval end is closer to zero than this is "not decided"
DEADLINES = (60, 120, 300)
FAMILIES: dict[str, dict] = {}


# ------------------------------------------------------------------ helpers
class V(str):
    """A printed number that keeps its unrounded value and the number of seeds behind it."""

    def __new__(cls, text: str, raw: float, n: int):
        o = super().__new__(cls, text)
        o.raw, o.n = raw, n
        return o


def mc(xs) -> tuple[str, str]:
    """Mean and 95% half-width, four decimals."""
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return "", ""
    m, h = ci(xs)
    return V(f"{m:.4f}", m, len(xs)), V("" if h != h else f"{h:.4f}", h, len(xs))


def vals(rows: dict, key: str) -> list[float]:
    """The values of one metric over the seeds of a run group; "a.b" reads a nested field."""
    out = []
    for _, m in sorted(rows.items()):
        v = m
        for part in key.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        if v is not None:
            out.append(float(v))
    return out


def pd_(a: dict, b: dict, key: str) -> list[float]:
    """Differences a - b of one metric, paired by seed."""
    return [float(a[s][key]) - float(b[s][key]) for s in sorted(set(a) & set(b))]


def p_of(m: float, h: float, n: int) -> float:
    """Two-sided paired-t p value from the mean and the 95% half-width."""
    from scipy import stats
    if h == 0:
        return 1.0 if m == 0 else 0.0
    return float(2 * stats.t.sf(abs(m / (h / stats.t.ppf(0.975, n - 1))), n - 1))


def holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    keep, ok = [False] * len(ps), True
    for rank, i in enumerate(order):
        ok = ok and ps[i] <= alpha / (len(ps) - rank)
        keep[i] = ok
    return keep


def sig(m: float, h: float) -> str:
    """Does the 95% interval exclude zero? "not decided" if the deciding end is within EDGE of zero."""
    if m == 0 and h == 0:
        return "no"
    if abs(abs(m) - h) < EDGE:
        return "not decided"
    return "yes" if abs(m) > h else "no"


def ahead(m: float, h: float) -> str:
    """Is the interval wholly above zero? "not decided" if its lower end is within EDGE of zero."""
    if abs(m - h) < EDGE:
        return "not decided"
    return "yes" if (m > 0 and m > h) else "no"


def sub(r: dict, seeds) -> dict:
    return {s: r[s] for s in seeds if s in r}


def G(st: str, sc: str, v: str) -> dict:
    return load_runs(RUNS / st / sc / v)


def setof(sc: str) -> str:
    return "link" if sc in LINKS else "stress"


def planner(sc: str) -> dict:
    return G(setof(sc), sc, "receding_horizon")


def full(group: Path) -> dict[int, dict]:
    """{seed: whole record} of one run group."""
    out = {}
    for f in Path(group).glob("seed*.json"):
        out[int(f.stem[4:])] = json.loads(f.read_text())
    return out


def group_config(group: Path) -> dict:
    """The resolved configuration stored with a run group (config.json), or {}."""
    f = Path(group) / "config.json"
    return json.loads(f.read_text()).get("config", {}) if f.is_file() else {}


def weights_label() -> str:
    """Label of the tuned cost weights, read from the configuration the planner's flights were flown with."""
    p = group_config(RUNS / "link" / "good" / "receding_horizon").get("planner")
    if not p:
        from sim.resources import load_config
        p = load_config(REPO / "configs" / "scenarios" / "good.yaml")["planner"]
    return f"tuned (k_t {float(p['cost_k_t']):g}, k_s {float(p['cost_k_s']):g})"


def variant_label(v: str) -> str:
    """"g2b_nonblocking_gated" -> "Granite 2B, non-waiting, gated"."""
    model, _, rest = v.partition("_")
    words = [{"blocking": "waiting", "nonblocking": "non-waiting"}.get(w, w) for w in rest.split("_")]
    return ", ".join([MODEL_LABEL.get(model, model)] + words)


def handling_variants() -> list[tuple[str, str, bool, str]]:
    """(model, mode, gated, variant folder) of every adviser configuration, in table order."""
    return [(m, mode, gated, f"{m}_{mode}{'_gated' if gated else ''}") for m in MODEL_LABEL for mode in ("blocking", "nonblocking")
            for gated in ((False, True) if m == "g2b" else (False,))]


def write(name: str, header: list[str], rows: list[list]) -> None:
    """Write RESULTS/tables/<name>.csv. Every paired difference X (a column X_mean whose name holds one of DIFF_WORDS)
    gets the columns X_p, X_significant and X_significant_holm."""
    header, rows = list(header), [list(r) for r in rows]
    diffs = [c[:-5] for c in header if c.endswith("_mean") and any(w in c for w in DIFF_WORDS)]
    fams = {}
    if diffs:
        col = {c: i for i, c in enumerate(header)}
        fam, res = defaultdict(list), {}
        for ri, r in enumerate(rows):
            ss = r[col["seed_set"]] if "seed_set" in col else (r[col["seeds"]] if "seeds" in col else "")
            key = name + (f" [seeds {ss}]" if isinstance(ss, str) and ss in NSET else "")
            for d in diffs:
                m, h = r[col[d + "_mean"]], r[col[d + "_ci95"]]
                if isinstance(m, V) and isinstance(h, V) and h.raw == h.raw:
                    fam[key].append((ri, d, p_of(m.raw, h.raw, m.n), m.raw, h.raw))
        for key, items in fam.items():
            keep = holm([x[2] for x in items])
            fams[key] = {"comparisons": len(items), "significant_uncorrected": sum(1 for x in items if x[2] < 0.05), "survive_holm": sum(keep)}
            for (ri, d, p, m, h), k in zip(items, keep):
                res[(ri, d)] = (f"{p:.4g}", sig(m, h), "yes" if k else "no")
        new_header, new_rows = [], [[] for _ in rows]
        for ci_, c in enumerate(header):
            new_header.append(c)
            for ri, r in enumerate(rows):
                new_rows[ri].append(r[ci_])
            if c.endswith("_ci95") and c[:-5] in diffs:
                new_header += [c[:-5] + "_p", c[:-5] + "_significant", c[:-5] + "_significant_holm"]
                for ri in range(len(rows)):
                    new_rows[ri] += list(res.get((ri, c[:-5]), ("", "", "")))
        header, rows = new_header, new_rows
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    FAMILIES.update(fams)
    _write_families(name, fams)
    print(f"{name}.csv: {len(rows)} rows -> {OUT / (name + '.csv')}")


def _write_families(name: str, fams: dict) -> None:
    """holm_families.csv: one row per family; the rows of the table just written take the place of that table's rows."""
    f = OUT / "holm_families.csv"
    head = ["family", "paired_differences", "significant_uncorrected", "expected_by_chance", "significant_after_holm"]
    old = []
    if f.is_file():
        with f.open() as fh:
            old = [r for r in csv.reader(fh)][1:]
    keep = [r for r in old if r and r[0] != name and not r[0].startswith(name + " [")]
    new = [[k, v["comparisons"], v["significant_uncorrected"], f"{0.05 * v['comparisons']:.1f}", v["survive_holm"]] for k, v in sorted(fams.items())]
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(sorted(keep + new, key=lambda r: str(r[0])))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ------------------------------------------------------------------ 0. detectors, from the per-image score file
def _scores() -> tuple[list[dict], float]:
    """Rows of the score file and the backend threshold."""
    import yaml
    with SCORES.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    thr = float(yaml.safe_load((TABLES_DIR / "backend_threshold.yaml").read_text())["threshold"])
    return rows, thr


def auroc(scores: list[float], labels: list[int]) -> float:
    """Area under the ROC curve: the share of (positive, clean) pairs ranked correctly, ties counted as half."""
    from scipy.stats import rankdata
    r = rankdata(scores)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    return (sum(x for x, y in zip(r, labels) if y) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def detector_metrics() -> None:
    rows_, thr = _scores()
    ev = RESULTS / "detectors" / "eval.json"                 # optional: detection mAP of the evaluation run on the test split
    maps = json.loads(ev.read_text()).get("models", {}) if ev.is_file() else {}
    rows = []
    for det, col in (("backend", "backend_score_original"), ("onboard", "onboard_score")):
        for sp in ("val", "test"):
            x = [r for r in rows_ if r["split"] == sp]
            y, s = [int(r["label"]) for r in x], [float(r[col]) for r in x]
            row = [det, sp, len(x), sum(y), f"{auroc(s, y):.4f}"]
            if det == "backend":
                tp, fp = sum(1 for a, b in zip(s, y) if b and a >= thr), sum(1 for a, b in zip(s, y) if not b and a >= thr)
                n_pos, n_neg = sum(y), len(y) - sum(y)
                row += [f"{thr:.6f}", tp, fp, f"{tp / max(1, n_pos):.4f}", f"{tp / max(1, tp + fp):.4f}", f"{fp / max(1, n_neg):.4f}"]
            else:
                row += ["", "", "", "", "", ""]
            d = (maps.get(det) or {}).get("detection") or {}
            row += [f"{d['mAP50']:.4f}", f"{d['mAP50_95']:.4f}"] if (sp == "test" and "mAP50" in d) else ["", ""]
            rows.append(row)
    write("detector_metrics", ["detector", "split", "images", "positive", "auroc", "threshold", "detected_positive", "false_alarms", "recall", "precision", "false_positive_rate",
                               "map50", "map50_95"], rows)


def compression_ladder() -> None:
    import yaml
    rows_, thr = _scores()
    used = (yaml.safe_load((REPO / "configs" / "default.yaml").read_text()).get("compression") or {}).get("size_ratio") or {}
    rows = []
    for sp in ("val", "test"):
        x = [r for r in rows_ if r["split"] == sp]
        pos = [r for r in x if int(r["label"]) == 1]
        for lv in LEVELS:
            hit = sum(1 for r in pos if float(r[f"backend_score_{lv}"]) >= thr)
            size = [float(r[f"size_mb_{lv}"]) for r in x]
            ratio = [float(r[f"size_mb_{lv}"]) / float(r["size_mb_original"]) for r in x]
            rows.append([sp, lv, hit, len(pos), f"{hit / max(1, len(pos)):.4f}", f"{sum(size) / len(size):.4f}", f"{sum(ratio) / len(ratio):.5f}", "1.0" if lv == "original" else used.get(lv, "")])
    write("compression_ladder", ["split", "level", "detected", "positive", "backend_recall", "mean_size_mb", "mean_size_ratio", "size_ratio_used_by_simulator"], rows)


# ------------------------------------------------------------------ 1. classical controllers
def link_levels() -> None:
    rows = []
    for sc in LINKS:
        r = G("link", sc, "relay")
        cfg = group_config(RUNS / "link" / sc / "relay")
        bs = ((cfg.get("env") or {}).get("bandwidth", {}).get("path_loss") or {}).get("base_stations") or []
        dist = ""
        if bs:
            c = 0.5 * float(cfg["env"].get("cell_size_m", 10.0))
            dist = f"{((bs[0]['pos_m'][0] - c) ** 2 + (bs[0]['pos_m'][1] - c) ** 2) ** 0.5:.0f}"
        rows.append([sc, dist, bs[0]["tx_power_dbm"] if bs else "", *mc(vals(r, "link.mean_mbps")), *mc(vals(r, "link.median_mbps")), *mc(vals(r, "link.dead_share")), len(r)])
    write("link_levels", ["link", "base_station_distance_m", "tx_power_dbm", "mean_rate_mbps_mean", "mean_rate_mbps_ci95", "median_rate_mbps_mean", "median_rate_mbps_ci95",
                          "dead_cell_share_mean", "dead_cell_share_ci95", "seeds"], rows)


def classical_sweep() -> None:
    tuned, rows = weights_label(), []
    for sc in LINKS + STRESS:
        st = setof(sc)
        for c in CTRL:
            r, u = G(st, sc, c), G(f"{st}_k11", sc, c)
            for name, seeds in SEEDSETS:
                if r:
                    a = sub(r, seeds)
                    rows.append([sc, LABEL[c], tuned if c in WEIGHTED else "not used", name, len(a), *mc(vals(a, T)), *mc(vals(a, E)), *mc(vals(a, C)), "", "", f"{st}/{sc}/{c}"])
                if u:
                    b = sub(u, seeds)
                    rows.append([sc, LABEL[c], "(1, 1)", name, len(b), *mc(vals(b, T)), *mc(vals(b, E)), *mc(vals(b, C)), *mc(pd_(b, sub(r, seeds), T)), f"{st}_k11/{sc}/{c}"])
    write("classical_sweep", ["scenario", "controller", "cost_weights", "seed_set", "seeds", "timely_recall_mean", "timely_recall_ci95", "eventual_recall_mean", "eventual_recall_ci95",
                              "coverage_mean", "coverage_ci95", "untuned_minus_tuned_timely_mean", "untuned_minus_tuned_timely_ci95", "run_group"], rows)


def relay_vs_planners() -> None:
    tuned, rows = weights_label(), []
    for sc in LINKS + STRESS:
        st = setof(sc)
        rl = G(st, sc, "relay")
        for wl, sfx in ((tuned, ""), ("(1, 1)", "_k11")):
            gr = G(st + sfx, sc, "greedy")
            for c in ("greedy", "receding_horizon", "oracle_visit", "oracle_skip"):
                p = G(st + sfx, sc, c)
                for name, seeds in SEEDSETS:
                    a, r_, g_ = sub(p, seeds), sub(rl, seeds), sub(gr, seeds)
                    rows.append([sc, LABEL[c], wl, name, *mc(vals(r_, T)), *mc(vals(a, T)), *mc(pd_(a, r_, T)), *mc(pd_(a, r_, E)), *mc(vals(g_, T)),
                                 *(mc(pd_(a, g_, T)) if c != "greedy" else ("", "")), f"{st}{sfx}/{sc}/{c}"])
    write("relay_vs_planners", ["scenario", "controller", "cost_weights", "seed_set", "relay_timely_mean", "relay_timely_ci95", "controller_timely_mean", "controller_timely_ci95",
                                "controller_minus_relay_timely_mean", "controller_minus_relay_timely_ci95", "controller_minus_relay_eventual_mean", "controller_minus_relay_eventual_ci95",
                                "greedy_timely_mean", "greedy_timely_ci95", "controller_minus_greedy_timely_mean", "controller_minus_greedy_timely_ci95", "run_group"], rows)


def building_sensitivity() -> None:
    tuned, rows = weights_label(), []
    pools = sorted({p.name[8:] for p in (RUNS / "leaveout" / "good").glob("without_*")})
    for sc in LINKS[:3]:
        for wl, sfx in ((tuned, ""), ("(1, 1)", "_k11")):
            base = {c: G("link" + (sfx if c != "relay" else ""), sc, c) for c in FOUR}
            for name, seeds in SEEDSETS[::2]:
                order0 = " > ".join(LABEL[c] for c in sorted(FOUR, key=lambda c: -ci(vals(sub(base[c], seeds), T))[0]))
                for pool in ["all"] + pools:
                    Rr = base if pool == "all" else {c: G("leaveout" + (sfx if c != "relay" else ""), sc, f"without_{pool}/{c}") for c in FOUR}
                    if not all(Rr.values()):
                        continue
                    Rs = {c: sub(Rr[c], seeds) for c in FOUR}
                    order = " > ".join(LABEL[c] for c in sorted(FOUR, key=lambda c: -ci(vals(Rs[c], T))[0]))
                    for c in FOUR:
                        if c == "relay" and sfx:
                            continue
                        rows.append([sc, "all test buildings" if pool == "all" else "without " + pool.replace("_", " and "), LABEL[c], wl if c != "relay" else "not used", name,
                                     *mc(vals(Rs[c], T)), *mc(vals(Rs[c], E)), *(mc(pd_(Rs[c], sub(base[c], seeds), T)) if pool != "all" else ("", "")),
                                     *(mc(pd_(Rs[c], Rs["relay"], T)) if c != "relay" else ("", "")), *(mc(pd_(Rs[c], Rs["greedy"], T)) if c not in ("relay", "greedy") else ("", "")),
                                     order, "yes" if order != order0 else "no", f"link{sfx}/{sc}/{c}" if pool == "all" else f"leaveout{sfx}/{sc}/without_{pool}/{c}"])
    write("building_sensitivity", ["link", "image_pool", "controller", "cost_weights", "seed_set", "timely_mean", "timely_ci95", "eventual_mean", "eventual_ci95",
                                   "change_vs_all_buildings_mean", "change_vs_all_buildings_ci95", "minus_relay_mean", "minus_relay_ci95", "minus_greedy_mean", "minus_greedy_ci95",
                                   "order_by_timely_recall", "order_changed", "run_group"], rows)


def _distance() -> tuple[list, dict]:
    """Rows of the distance sweep and, per (deadline, controller), {distance: (mean, half-width)} of timely recall with tuned weights over all seeds."""
    tuned, rows, series = weights_label(), [], defaultdict(dict)
    root = RUNS / "distance" / "good"
    names = sorted({str(p.relative_to(root)) for p in root.glob("dl*/d*/*") if p.is_dir()})
    dists = sorted({int(n.split("/")[1][1:]) for n in names})
    for dl in DEADLINES:
        for d in dists:
            for wl, sfx in ((tuned, ""), ("(1, 1)", "_k11")):
                rl, gr = G("distance", "good", f"dl{dl}/d{d}/relay"), G("distance" + sfx, "good", f"dl{dl}/d{d}/greedy")
                for c in FOUR:
                    if c == "relay" and sfx:
                        continue
                    r = G("distance" + (sfx if c != "relay" else ""), "good", f"dl{dl}/d{d}/{c}")
                    if not r:
                        continue
                    for name, seeds in SEEDSETS[::2]:
                        a = sub(r, seeds)
                        rows.append([dl, d, LABEL[c], wl if c != "relay" else "not used", name, len(a), *mc(vals(a, "link.mean_mbps")), *mc(vals(a, "link.dead_share")), *mc(vals(a, T)),
                                     *mc(vals(a, E)), *mc(vals(a, C)), *(mc(pd_(a, sub(rl, seeds), T)) if c != "relay" else ("", "")),
                                     *(mc(pd_(a, sub(gr, seeds), T)) if c not in ("relay", "greedy") else ("", "")), f"distance{sfx if c != 'relay' else ''}/good/dl{dl}/d{d}/{c}"])
                    if not sfx:
                        series[(dl, c)][d] = ci(vals(r, T))
    return rows, series


def distance_sweep() -> None:
    rows, _ = _distance()
    write("distance_sweep", ["deadline_s", "distance_m", "controller", "cost_weights", "seed_set", "seeds", "mean_rate_mbps_mean", "mean_rate_mbps_ci95", "dead_cell_share_mean",
                             "dead_cell_share_ci95", "timely_mean", "timely_ci95", "eventual_mean", "eventual_ci95", "coverage_mean", "coverage_ci95", "minus_relay_mean", "minus_relay_ci95",
                             "minus_greedy_mean", "minus_greedy_ci95", "run_group"], rows)


def fig_distance_sweep() -> None:
    """Timely recall against base-station distance, tuned weights; error bars are 95% intervals over the seeds."""
    _, series = _distance()
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for c, st in (("relay", "o-"), ("greedy", "s-"), ("receding_horizon", "^-"), ("oracle_skip", "d-")):
        xs = sorted(series[(120, c)])
        ax.errorbar(xs, [series[(120, c)][x][0] for x in xs], yerr=[series[(120, c)][x][1] for x in xs], fmt=st, capsize=2, label=f"{LABEL[c]}, 120 s")
    for dl, st in ((60, "^:"), (300, "^--")):
        xs = sorted(series[(dl, "receding_horizon")])
        ax.plot(xs, [series[(dl, "receding_horizon")][x][0] for x in xs], st, color="gray", label=f"{LABEL['receding_horizon']}, {dl} s")
    ax.set_xlabel("base-station distance (m)"); ax.set_ylabel("timely recall"); ax.set_ylim(0, 1.02); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(OUT / "fig_distance_sweep.pdf"); plt.close(fig)
    print(f"fig_distance_sweep.pdf -> {OUT / 'fig_distance_sweep.pdf'}")


# ------------------------------------------------------------------ 2. image-decision delay sweep and single-stream latency
def _delay_values(sc: str, mode: str) -> list[float]:
    """Delays of the sweep found in the records of one scenario and mode (folders <mode>_L<seconds>)."""
    out = []
    for p in (LLM / "latency" / sc).glob(f"{mode}_L*"):
        try:
            out.append(float(p.name[len(mode) + 2:]))
        except ValueError:
            continue
    return sorted(out)


def _delay() -> tuple[list, dict]:
    rows, series = [], defaultdict(dict)
    for sc in LLM_SCENARIOS:
        for mode in ("blocking", "nonblocking"):
            xs = _delay_values(sc, mode)
            if not xs:
                continue
            zero = sub(load_runs(LLM / "latency" / sc / f"{mode}_L0"), STD)
            for x in xs:
                r = sub(load_runs(LLM / "latency" / sc / f"{mode}_L{x:g}"), STD)
                if r:
                    rows.append([sc, MODE[mode], f"{x:g}", len(r), *mc(vals(r, T)), *mc(vals(r, E)), *mc(vals(r, C)), *mc(pd_(r, zero, T)), f"latency/{sc}/{mode}_L{x:g}"])
                    series[(sc, mode)][x] = ci(pd_(r, zero, T)) if x else (0.0, 0.0)
    return rows, series


def latency_breakeven() -> None:
    rows, _ = _delay()
    write("latency_breakeven", ["link", "mode", "latency_s", "seeds", "timely_mean", "timely_ci95", "eventual_mean", "eventual_ci95", "coverage_mean", "coverage_ci95",
                                "timely_minus_zero_latency_mean", "timely_minus_zero_latency_ci95", "run_group"], rows)


def fig_latency_breakeven() -> None:
    """Loss in timely recall against the decision delay per image; error bars are 95% intervals, paired by seed; dotted line at -0.02."""
    _, series = _delay()
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (sc, mode), st in ((("normal", "blocking"), "o-"), (("normal", "nonblocking"), "o--"), (("poor", "blocking"), "s-"), (("poor", "nonblocking"), "s--")):
        xs = [x for x in sorted(series[(sc, mode)]) if x > 0]
        if xs:
            ax.errorbar(xs, [series[(sc, mode)][x][0] for x in xs], yerr=[series[(sc, mode)][x][1] for x in xs], fmt=st, capsize=2, label=f"{sc} link, {MODE[mode]}")
    ax.axhline(-0.02, color="gray", lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_xlabel("decision latency per image (s)")
    ax.set_ylabel("timely recall minus zero latency"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(OUT / "fig_latency_breakeven.pdf"); plt.close(fig)
    print(f"fig_latency_breakeven.pdf -> {OUT / 'fig_latency_breakeven.pdf'}")


def llm_latency() -> None:
    import numpy as np
    import yaml
    f = REPO / "configs" / "llm_latency.yaml"
    charged = yaml.safe_load(f.read_text()) if f.is_file() else {}
    rows = []
    for short, model in MODEL_NAME.items():
        f = RESULTS / "llm" / "latency" / f"{model}.json"
        if not f.is_file():
            continue
        j = json.loads(f.read_text())
        for role, r in j["roles"].items():
            x = np.array([c["latency_s"] for c in r["calls"] if c.get("latency_s") is not None])
            c = (charged.get(short) or {}).get(role)
            rows.append([MODEL_LABEL[short], role, len(x), f"{np.median(x):.4f}", f"{x.mean():.4f}", f"{np.percentile(x, 5):.4f}", f"{np.percentile(x, 95):.4f}", "" if c is None else c])
    write("llm_latency_single_stream", ["model", "role", "calls", "median_s", "mean_s", "p05_s", "p95_s", "latency_charged_in_flights_s"], rows)


# ------------------------------------------------------------------ 3. LLM in the loop
def handling_results() -> None:
    P = {sc: sub(planner(sc), STD) for sc in LLM_SCENARIOS}
    rows = []
    for sc in LLM_SCENARIOS:
        for m, mode, gated, v in handling_variants():
            r = sub(load_runs(LLM / "handling" / sc / v), STD)
            if not r:
                continue
            rows.append([sc, MODEL_LABEL[m], MODE[mode], "yes" if gated else "no", len(r), *mc(vals(r, T)), *mc(vals(r, E)),
                         *mc(pd_(r, P[sc], T)), *mc(pd_(r, P[sc], E)), *mc(pd_(r, P[sc], C)), *mc(vals(r, "llm_calls")), *mc(vals(r, "llm_mean_latency_s")),
                         *mc(vals(r, "llm_inference_wh")), *mc(vals(r, "llm_hover_wh")), f"handling/{sc}/{v}"])
    write("handling_results", ["scenario", "model", "mode", "gated", "seeds", "timely_mean", "timely_ci95", "eventual_mean", "eventual_ci95",
                               "timely_minus_planner_mean", "timely_minus_planner_ci95", "eventual_minus_planner_mean", "eventual_minus_planner_ci95",
                               "coverage_minus_planner_mean", "coverage_minus_planner_ci95", "calls_per_mission_mean", "calls_per_mission_ci95", "latency_s_mean", "latency_s_ci95",
                               "inference_wh_mean", "inference_wh_ci95", "hover_wh_mean", "hover_wh_ci95", "run_group"], rows)


def handling_hover_choice_split() -> None:
    P = {sc: sub(planner(sc), STD) for sc in LLM_SCENARIOS}
    rows = []
    for sc in LLM_SCENARIOS:
        for m, mode, gated, v in handling_variants():
            r = sub(load_runs(LLM / "handling" / sc / v), STD)
            if not r:
                continue
            if mode == "blocking":
                k = sub(load_runs(LLM / "control" / sc / f"{v}_ctrl"), STD)
                rows.append([sc, MODEL_LABEL[m], MODE[mode], "yes" if gated else "no", *mc(pd_(r, P[sc], T)), *mc(pd_(k, P[sc], T)), *mc(pd_(r, k, T)), "", "", "", "", "", "",
                             f"control/{sc}/{v}_ctrl"])
            else:
                ke, kd = sub(load_runs(LLM / "control" / sc / f"{v}_ctrl_energy"), STD), sub(load_runs(LLM / "control" / sc / f"{v}_ctrl_delay"), STD)
                rows.append([sc, MODEL_LABEL[m], MODE[mode], "yes" if gated else "no", *mc(pd_(r, P[sc], T)), "", "", "", "", *mc(pd_(ke, P[sc], T)), *mc(pd_(kd, P[sc], T)), *mc(pd_(r, kd, T)),
                             f"control/{sc}/{v}_ctrl_energy, {v}_ctrl_delay"])
    write("handling_hover_choice_split", ["scenario", "model", "mode", "gated", "llm_minus_planner_mean", "llm_minus_planner_ci95", "hover_part_control_minus_planner_mean",
                                          "hover_part_control_minus_planner_ci95", "choice_part_llm_minus_control_mean", "choice_part_llm_minus_control_ci95",
                                          "energy_only_control_minus_planner_mean", "energy_only_control_minus_planner_ci95", "delayed_planner_control_minus_planner_mean",
                                          "delayed_planner_control_minus_planner_ci95", "llm_minus_delayed_planner_control_mean", "llm_minus_delayed_planner_control_ci95", "run_group"], rows)


def winners() -> list[dict]:
    """Every LLM configuration (adviser or full controller) whose paired 95% interval of timely recall against the
    planner on seeds 0-29 lies wholly above zero. These are the configurations flown again on seeds 200-229."""
    out = []
    for sc in LLM_SCENARIOS:
        groups = [("handling", v) for _, _, _, v in handling_variants()]
        groups += [("controller", p.name) for p in sorted((LLM / "controller" / sc).glob("*")) if p.is_dir()]
        for st, v in groups:
            d = pd_(sub(load_runs(LLM / st / sc / v), STD), sub(planner(sc), STD), T)
            if len(d) < len(STD):
                continue
            m, h = ci(d)
            if m > 0 and m > h:
                out.append({"set": st, "scenario": sc, "variant": v})
    return out


def handling_confirmation() -> None:
    rows = []
    for w in winners():
        sc, v = w["scenario"], w["variant"]
        r = load_runs(LLM / w["set"] / sc / v)
        others = [("planner", planner(sc))]
        if w["set"] == "handling":
            ctrls = [f"{v}_ctrl"] if "nonblocking" not in v else [f"{v}_ctrl_energy", f"{v}_ctrl_delay"]
            others += [({"ctrl": "waiting control", "ctrl_energy": "energy-only control", "ctrl_delay": "delayed-planner control"}[c[len(v) + 1:]], load_runs(LLM / "control" / sc / c)) for c in ctrls]
        for oname, o in others:
            conf = None
            for name, seeds in (("0-29", STD), ("200-229", FRESH), ("pooled", ALL)):
                d = pd_(sub(r, seeds), sub(o, seeds), T)
                if len(d) > 1:
                    m, h = ci(d)
                    if name == "200-229":
                        conf = ahead(m, h)
                    rows.append([sc, variant_label(v), oname, name, len(d), *mc(d), ahead(m, h), conf if name == "200-229" else "", f"{w['set']}/{sc}/{v}"])
    write("handling_confirmation", ["link", "configuration", "against", "seeds", "n", "difference_mean", "difference_ci95", "interval_excludes_zero_positive", "confirmed_on_fresh_seeds",
                                    "run_group"], rows)


def handling_repeatability() -> None:
    rows = []
    for sc in LLM_SCENARIOS:
        a, b = full(LLM / "handling" / sc / "g2b_nonblocking_gated"), full(LLM / "repeat" / sc / "g2b_nonblocking_gated")
        ks = [s for s in STD if s in a and s in b]
        if not ks:
            continue
        d = [float(b[s]["metrics"][T]) - float(a[s]["metrics"][T]) for s in ks]
        same_all = n_dec = n_diff = 0
        for s in ks:
            x = [(q.get("step"), q.get("choice")) for q in a[s].get("decisions") or []]
            y = [(q.get("step"), q.get("choice")) for q in b[s].get("decisions") or []]
            same_all += x == y
            n_dec += max(len(x), len(y))
            n_diff += sum(1 for i in range(max(len(x), len(y))) if i >= len(x) or i >= len(y) or x[i] != y[i])
        rows.append([sc, len(ks), sum(1 for x in d if abs(x) < 1e-12), same_all, n_dec, n_diff, *mc(d), *mc([float(a[s]["metrics"][T]) for s in ks]), *mc([float(b[s]["metrics"][T]) for s in ks])])
    write("handling_repeatability", ["link", "missions", "missions_with_the_same_timely_recall", "missions_with_every_decision_the_same", "decisions", "decisions_that_differ",
                                     "change_in_timely_mean", "change_in_timely_ci95", "first_flight_timely_mean", "first_flight_timely_ci95", "second_flight_timely_mean", "second_flight_timely_ci95"], rows)


def handling_knee_rule() -> None:
    rows = []
    for sc in LLM_SCENARIOS:
        rule = load_runs(LLM / "knee" / sc / "g2b_knee_rule")
        if not rule:
            continue
        for v in ("g2b_nonblocking_gated", "g2b_blocking_gated"):
            mrec = full(LLM / "handling" / sc / v)
            model = {s: r["metrics"] for s, r in mrec.items()}
            for name, seeds in SEEDSETS:
                if not all(s in rule and s in model for s in seeds):
                    continue                      # this configuration has no flight on some seed of the set
                a, b, p = sub(rule, seeds), sub(model, seeds), sub(planner(sc), seeds)
                dec_all = [q for s in seeds for q in (mrec[s].get("decisions") or [])]
                share = sum(1 for q in dec_all if q.get("choice") != "store:knee") / max(1, len(dec_all))
                rows.append([sc, variant_label(v), name, len(a), *mc(pd_(a, b, T)), *mc(pd_(a, p, T)), *mc(pd_(b, p, T)), f"{share:.4f}", len(dec_all), f"knee/{sc}/g2b_knee_rule, handling/{sc}/{v}"])
    write("handling_knee_rule", ["link", "gated_model", "seeds", "n", "fixed_rule_minus_gated_model_mean", "fixed_rule_minus_gated_model_ci95", "fixed_rule_minus_planner_mean",
                                 "fixed_rule_minus_planner_ci95", "gated_model_minus_planner_mean", "gated_model_minus_planner_ci95", "share_of_gated_choices_other_than_store_knee",
                                 "gated_decisions", "run_group"], rows)


def full_controller() -> None:
    rows = []
    for sc in LLM_SCENARIOS:
        refs = {c: sub(G(setof(sc), sc, c), STD) for c in ("receding_horizon", "greedy", "relay")}
        for m, tag, v in (("g2b", "free (no charge)", "g2b_free"), ("g2b", "charged", "g2b_charged"), ("g8b", "free (no charge)", "g8b_free")):
            r = sub(load_runs(LLM / "controller" / sc / v), STD)
            if not r:
                continue
            term = Counter(x["termination"] for x in r.values())
            rows.append([sc, MODEL_LABEL[m], tag, len(r), *mc(vals(r, T)), *mc(vals(r, E)), *mc(vals(r, C)), *mc(pd_(r, refs["receding_horizon"], T)), *mc(pd_(r, refs["greedy"], T)),
                         *mc(pd_(r, refs["relay"], T)), *mc(vals(r, "llm_calls")), term.get("landed", 0), sum(1 for x in r.values() if x.get("overrides")),
                         sum(int(x.get("voluntary_return") or 0) for x in r.values()), f"controller/{sc}/{v}"])
    write("full_controller", ["scenario", "model", "calls_charged", "seeds", "timely_mean", "timely_ci95", "eventual_mean", "eventual_ci95", "coverage_mean", "coverage_ci95",
                              "minus_planner_mean", "minus_planner_ci95", "minus_greedy_mean", "minus_greedy_ci95", "minus_relay_mean", "minus_relay_ci95", "calls_per_mission_mean",
                              "calls_per_mission_ci95", "landed", "ended_by_forced_return", "returned_by_own_choice", "run_group"], rows)
def handling_robustness() -> None:
    """The waiting Granite 2B adviser in three settings: tuned weights with all test buildings, tuned weights without
    building B14, and the untuned weights (1, 1). Hover part = waiting control minus planner; choice part = adviser
    minus waiting control; both add up to adviser minus planner. Seeds 0-29."""
    v = "g2b_blocking"
    rows = []
    for label, st in (("tuned weights, all buildings", None), ("tuned weights, without building B14", "without_B14"), ("untuned weights (1, 1)", "k11")):
        for sc in LLM_SCENARIOS:
            if st is None:
                p, k, r = planner(sc), load_runs(LLM / "control" / sc / f"{v}_ctrl"), load_runs(LLM / "handling" / sc / v)
                group = f"handling/{sc}/{v}, control/{sc}/{v}_ctrl"
            else:
                p, k, r = (load_runs(LLM / st / sc / x) for x in ("planner", f"{v}_ctrl", v))
                group = f"{st}/{sc}"
            p, k, r = sub(p, STD), sub(k, STD), sub(r, STD)
            if not (p and k and r):
                continue
            rows.append([label, sc, len(pd_(r, p, T)), *mc(vals(p, T)), *mc(pd_(k, p, T)), *mc(pd_(r, p, T)), *mc(pd_(r, k, T)), group])
    write("handling_robustness", ["setting", "scenario", "seeds", "planner_timely_mean", "planner_timely_ci95", "hover_part_control_minus_planner_mean",
                                  "hover_part_control_minus_planner_ci95", "llm_minus_planner_mean", "llm_minus_planner_ci95",
                                  "choice_part_llm_minus_control_mean", "choice_part_llm_minus_control_ci95", "run_group"], rows)


# ------------------------------------------------------------------ command line
TABLES = {
    "detector_metrics": (detector_metrics, "Image-level detector metrics on validation and test, from the per-image score file"),
    "compression_ladder": (compression_ladder, "Backend recall and file size per compression level, from the per-image score file"),
    "link_levels": (link_levels, "Link levels: base-station distance and the realised rate maps"),
    "classical_sweep": (classical_sweep, "Timely and eventual recall and coverage per scenario and controller; tuned and (1, 1) weights; seeds 0-29, 200-229 and both"),
    "relay_vs_planners": (relay_vs_planners, "Greedy, Planner and both oracles against Relay and against Greedy, paired by seed; tuned and (1, 1) weights"),
    "building_sensitivity": (building_sensitivity, "Building leave-out: test buildings left out in turn; tuned and (1, 1) weights"),
    "distance_sweep": (distance_sweep, "Distance sweep at deadlines of 60, 120 and 300 s; tuned and (1, 1) weights"),
    "fig_distance_sweep": (fig_distance_sweep, "Figure: timely recall against base-station distance"),
    "latency_breakeven": (latency_breakeven, "Image-decision delay sweep: the planner's own choices with a decision delay per image"),
    "fig_latency_breakeven": (fig_latency_breakeven, "Figure: loss in timely recall against the decision delay"),
    "llm_latency_single_stream": (llm_latency, "Single-stream latency per model and kind of prompt (adviser, controller)"),
    "handling_results": (handling_results, "Per-image adviser: recall against the planner, seeds 0-29"),
    "handling_hover_choice_split": (handling_hover_choice_split, "Adviser loss split with the waiting, energy-only and delayed-planner controls"),
    "handling_confirmation": (handling_confirmation, "Every LLM configuration ahead of the planner on seeds 0-29, flown again on seeds 200-229"),
    "handling_repeatability": (handling_repeatability, "The gated non-waiting adviser flown a second time with an empty answer cache"),
    "handling_knee_rule": (handling_knee_rule, "The fixed knee rule against the gated adviser and the planner"),
    "handling_robustness": (handling_robustness, "The waiting Granite 2B adviser with all buildings, without building B14 and with the untuned weights (1, 1)"),
    "full_controller": (full_controller, "Full LLM controller against the Planner, Greedy and Relay"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=["all", "list"] + list(TABLES), help="a table or figure, `all`, or `list`")
    a = ap.parse_args()
    if a.name == "list":
        for k, (_, what) in TABLES.items():
            print(f"{k:30s} {what}")
        return 0
    names = list(TABLES) if a.name == "all" else [a.name]
    problems = []
    for k in names:
        try:
            TABLES[k][0]()
        except Exception as e:  # noqa: BLE001 - with `all`, write what the records allow and list the rest
            if a.name != "all":
                raise
            import traceback
            traceback.print_exc()
            problems.append(f"{k}: {type(e).__name__}: {e}")
    if problems:
        print("not written:", *problems, sep="\n  ")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
