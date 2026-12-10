"""Calibrated correctness estimates and reliability metrics.

Target: P(top-1 moment is in the correct video AND tIoU >= tau | x). Fit on held-out videos that
are disjoint from the evaluated split; never on test queries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Calibrator:
    """Standardised logistic regression, optionally followed by isotonic regression."""
    isotonic: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Calibrator":
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.lr.fit(X, y)
        self.iso = None
        if self.isotonic:
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self.iso.fit(self.lr.predict_proba(X)[:, 1], y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = self.lr.predict_proba(X)[:, 1]
        return self.iso.predict(p) if self.iso is not None else p


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-mass bins (robust when most p are small)."""
    order = np.argsort(p)
    total = 0.0
    for idx in np.array_split(order, n_bins):
        if len(idx):
            total += len(idx) / len(p) * abs(p[idx].mean() - y[idx].mean())
    return float(total)


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Answer the most confident queries first. Returns (coverage, risk, AURC); risk = error rate
    among answered queries."""
    order = np.argsort(-conf, kind="stable")
    err = 1.0 - correct[order].astype(np.float64)
    n = np.arange(1, len(err) + 1)
    risk = np.cumsum(err) / n
    return n / len(err), risk, float(risk.mean())


def threshold_for_risk(conf: np.ndarray, correct: np.ndarray, max_risk: float) -> tuple[float, float]:
    """Lowest confidence threshold whose answered set has error <= max_risk on the fitting data.
    Returns (threshold, coverage); (inf, 0.0) if the target is unreachable."""
    order = np.argsort(-conf, kind="stable")
    cov, risk, _ = risk_coverage(conf, correct)
    ok = np.where(risk <= max_risk)[0]
    if not len(ok):
        return float("inf"), 0.0
    i = ok[-1]
    return float(conf[order][i]), float(cov[i])


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")
