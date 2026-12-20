"""Score -> P(defect) calibration of the onboard detector.

configs/tables/onboard_calibration.yaml is fitted on the validation split by
scripts/calibrate_onboard.py (Platt scaling) and prior-shifted to the simulator's defect
rate; this module fits and evaluates it.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = REPO_ROOT / "configs" / "tables" / "onboard_calibration.yaml"


def fit_platt(scores: np.ndarray, labels: np.ndarray, l2: float = 1e-6) -> tuple[float, float]:
    """Fit p = sigmoid(a*s + b) by minimising log loss with Platt's smoothed targets
    (y+ = (N+ + 1)/(N+ + 2), y- = 1/(N- + 2)), which keeps `a` finite on separable data."""
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    t = np.where(y > 0.5, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
    X = np.stack([s, np.ones_like(s)], 1)
    theta = np.array([1.0, 0.0])
    for _ in range(100):                               # damped Newton on mean log-loss + L2
        z = X @ theta
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (p - t) / len(s) + 2 * l2 * theta
        w = p * (1.0 - p)
        hess = (X * w[:, None]).T @ X / len(s) + 2 * l2 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        theta = theta - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(theta[0]), float(theta[1])


def prior_shift(p: float, pi_fit: float, pi_target: float) -> float:
    """Re-weight a posterior fitted under class prior pi_fit to a deployment prior pi_target."""
    w_pos, w_neg = pi_target / pi_fit, (1.0 - pi_target) / (1.0 - pi_fit)
    num = p * w_pos
    return float(num / (num + (1.0 - p) * w_neg))


class OnboardCalibration:
    """Platt calibration (a, b) with a prior shift from pi_fit to pi_target."""

    def __init__(self, *, platt: dict, meta: dict | None = None) -> None:
        self.platt = platt
        self.a, self.b = float(platt["a"]), float(platt["b"])
        self.pi_fit = float(platt.get("pi_fit", 0.5))
        self.pi_target = float(platt.get("pi_target", self.pi_fit))
        if self.a < 0:
            raise ValueError("Platt slope must be non-negative for a monotone calibration")
        self.meta = meta or {}

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> "OnboardCalibration":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(platt=d["platt"], meta={k: v for k, v in d.items() if k != "platt"})

    def p_defect(self, score: float) -> float:
        """Calibrated P(defect | max onboard confidence = score) under the target prior."""
        p = 1.0 / (1.0 + math.exp(-(self.a * float(score) + self.b)))
        return prior_shift(p, self.pi_fit, self.pi_target)
