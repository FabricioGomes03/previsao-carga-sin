import numpy as np
import pandas as pd
import pytest

from carga_sin import conformal, metrics


def _synthetic(n_days=400, seed=0, shift_at=None):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n_days * 24, freq="h")
    scale = np.ones(len(ts))
    if shift_at is not None:  # mudança de regime: ruído triplica
        scale[shift_at * 24 :] = 3.0
    y = 100 + rng.normal(0, 1, len(ts)) * scale
    df = pd.DataFrame({"subsystem": "SE", "ts": ts, "y": y, "yhat": 100.0})
    df["date"] = df["ts"].dt.normalize()
    df["q_lo"], df["q_hi"] = 99.0, 101.0  # quantis propositalmente estreitos
    return df


def test_conformal_quantile_finite_sample():
    scores = np.arange(1, 11, dtype=float)  # n = 10
    # ceil(11 * 0.9) / 10 = 1.0 -> maior escore
    assert conformal.conformal_quantile(scores, 0.1) == 10
    assert conformal.conformal_quantile(scores[:5], 0.1) == np.inf


@pytest.mark.parametrize("method", ["rolling_conformal", "adaptive_conformal", "cqr"])
def test_marginal_coverage_iid(method):
    df = _synthetic()
    res = getattr(conformal, method)(df, alpha=0.1, window_days=60)
    m = res["lo"].notna()
    cov = metrics.coverage(df.loc[m, "y"], res.loc[m, "lo"], res.loc[m, "hi"])
    assert 0.87 <= cov <= 0.93


def test_aci_recovers_after_shift():
    df = _synthetic(n_days=400, shift_at=200)
    after = df["ts"] >= "2024-09-01"
    covs = {}
    for name, fn in [("rolling", conformal.rolling_conformal), ("aci", conformal.adaptive_conformal)]:
        res = fn(df, alpha=0.1, window_days=60, **({"gamma": 0.05} if name == "aci" else {}))
        covs[name] = metrics.coverage(df.loc[after, "y"], res.loc[after, "lo"], res.loc[after, "hi"])
    assert covs["aci"] >= covs["rolling"] - 0.01


def test_no_lookahead():
    """Alterar o futuro não pode mudar o intervalo do passado."""
    df = _synthetic(n_days=120)
    base = conformal.rolling_conformal(df, 0.1, 30)
    df2 = df.copy()
    df2.loc[df2["ts"] >= "2024-04-01", "y"] += 1000
    alt = conformal.rolling_conformal(df2, 0.1, 30)
    past = df["ts"] < "2024-04-01"
    pd.testing.assert_frame_equal(base[past], alt[past])
