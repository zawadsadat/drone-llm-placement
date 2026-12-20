"""Geometric path-loss link model.

Every number here is an ASSUMPTION to be calibrated against field measurements; none is
measured.

For a cell centre x and a base station b:

    d(x, b)      = max(ref_distance_m, |x - pos_b|)                         2-D distance, metres
    PL(d)        = ref_loss_db + 10 * exponent * log10(d / ref_distance_m)  log-distance path loss
    SNR_b(x)     = tx_power_dbm_b + antenna_gain_db - PL(d) - X_b(x) - noise_floor_dbm     [dB]
    X_b          ~ zero-mean Gaussian field over the cells, std shadowing_sigma_db, covariance
                   sigma^2 * exp(-|x - x'| / shadowing_decorr_m), independent per base station,
                   seeded per episode
    SNR(x)       = max over base stations (-inf with none)
    rate(x)      = 0 if SNR(x) < snr_min_db
                   else min(max_mbps, efficiency * bandwidth_hz * log2(1 + 10^(SNR/10)) / 1e6)

The environment multiplies rate(x) by its usual per-step log-normal noise; rate(x) itself
(with shadowing, without that noise) is what controllers see as obs.bandwidth_prior_map.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULTS: dict[str, Any] = {
    "base_stations": [{"pos_m": [5.0, 5.0], "tx_power_dbm": 23.0}],
    "antenna_gain_db": 0.0,
    "ref_loss_db": 40.0,
    "ref_distance_m": 1.0,
    "exponent": 3.0,
    "shadowing_sigma_db": 6.0,
    "shadowing_decorr_m": 20.0,
    "noise_floor_dbm": -100.0,
    "bandwidth_hz": 1.0e6,
    "efficiency": 0.75,
    "max_mbps": 6.0,
    "snr_min_db": -5.0,
}


def params(cfg: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULTS)
    out.update(cfg or {})
    return out


def cell_centres(n: int, cell_size_m: float) -> np.ndarray:
    """(n, n, 2) array of cell-centre coordinates [x, y] in metres; cell (row r, col c) is at
    x = (c + 0.5) * cell_size, y = (r + 0.5) * cell_size."""
    idx = (np.arange(n) + 0.5) * float(cell_size_m)
    xs, ys = np.meshgrid(idx, idx)            # xs varies with column, ys with row
    return np.stack([xs, ys], axis=-1)


def shadowing_field(n: int, cell_size_m: float, sigma_db: float, decorr_m: float, rng: np.random.Generator) -> np.ndarray:
    """Spatially correlated zero-mean Gaussian field in dB (exponential correlation)."""
    if sigma_db <= 0:
        rng.standard_normal(n * n)            # keep the stream position independent of sigma
        return np.zeros((n, n))
    pts = cell_centres(n, cell_size_m).reshape(-1, 2)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    cov = (sigma_db ** 2) * np.exp(-d / max(float(decorr_m), 1e-9))
    chol = np.linalg.cholesky(cov + 1e-9 * np.eye(n * n))
    return (chol @ rng.standard_normal(n * n)).reshape(n, n)


def shadowing_fields(n: int, cell_size_m: float, p: dict[str, Any], seed: int, count: int) -> list[np.ndarray]:
    return [shadowing_field(n, cell_size_m, float(p["shadowing_sigma_db"]), float(p["shadowing_decorr_m"]),
                            np.random.default_rng([int(seed), 6, k])) for k in range(count)]


def snr_db_map(n: int, cell_size_m: float, p: dict[str, Any], shadows: list[np.ndarray]) -> np.ndarray:
    """Best-station SNR in dB per cell; -inf everywhere when there is no base station."""
    pts = cell_centres(n, cell_size_m)
    best = np.full((n, n), -np.inf)
    d0 = float(p["ref_distance_m"])
    for k, bs in enumerate(p["base_stations"] or []):
        pos = np.asarray(bs["pos_m"], dtype=float)
        d = np.maximum(d0, np.linalg.norm(pts - pos, axis=-1))
        pl = float(p["ref_loss_db"]) + 10.0 * float(p["exponent"]) * np.log10(d / d0)
        snr = (float(bs.get("tx_power_dbm", 23.0)) + float(p["antenna_gain_db"]) - pl - shadows[k]
               - float(p["noise_floor_dbm"]))
        best = np.maximum(best, snr)
    return best


def rate_mbps(snr_db: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    snr_db = np.asarray(snr_db, dtype=float)
    with np.errstate(over="ignore"):
        lin = np.power(10.0, np.where(np.isfinite(snr_db), snr_db, -300.0) / 10.0)
    rate = np.minimum(float(p["max_mbps"]), float(p["efficiency"]) * float(p["bandwidth_hz"]) * np.log2(1.0 + lin) / 1e6)
    return np.where(snr_db >= float(p["snr_min_db"]), rate, 0.0)


def path_loss_rate_map(n: int, cell_size_m: float, cfg: dict[str, Any] | None, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(rate map in Mbps, SNR map in dB) for one episode seed."""
    p = params(cfg)
    stations = p["base_stations"] or []
    shadows = shadowing_fields(n, cell_size_m, p, seed, len(stations))
    snr = snr_db_map(n, cell_size_m, p, shadows)
    return rate_mbps(snr, p), snr
