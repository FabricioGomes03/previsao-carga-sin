"""Métricas de previsão pontual e intervalar."""

from __future__ import annotations

import numpy as np


def _mask(*arrs):
    m = np.ones_like(np.asarray(arrs[0], dtype=float), dtype=bool)
    for a in arrs:
        m &= ~np.isnan(np.asarray(a, dtype=float))
    return m


def mae(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = _mask(y, yhat)
    return float(np.mean(np.abs(y[m] - yhat[m])))


def rmse(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = _mask(y, yhat)
    return float(np.sqrt(np.mean((y[m] - yhat[m]) ** 2)))


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = _mask(y, yhat) & (y != 0)
    return float(np.mean(np.abs((y[m] - yhat[m]) / y[m])) * 100)


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    m = _mask(y, lo, hi)
    return float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])))


def mean_width(lo, hi) -> float:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = _mask(lo, hi)
    return float(np.mean(hi[m] - lo[m]))


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler / interval score (Gneiting & Raftery, 2007). Menor é melhor."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    m = _mask(y, lo, hi)
    y, lo, hi = y[m], lo[m], hi[m]
    score = (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return float(np.mean(score))
