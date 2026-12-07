"""Backtest com origem móvel (rolling origin) e re-treino mensal.

Para cada mês M do período de teste:
  1. treina com todos os dados anteriores a M (janela expansiva);
  2. prevê cada dia de M usando apenas lags >= 24h (cenário D+1).

Alvo: a razão ``y / same_hour_mean_7d``. Modelos de árvore não extrapolam
tendência; prever a razão em relação ao nível recente torna o modelo robusto ao
crescimento da carga ao longo dos anos. A previsão é reconvertida para MW.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from carga_sin.features import feature_columns

log = logging.getLogger(__name__)

BASE_COL = "same_hour_mean_7d"


@dataclass
class BacktestConfig:
    test_start: str = "2024-01-01"
    test_end: str | None = None
    train_start: str = "2016-01-01"
    alpha: float = 0.10
    params: dict = field(
        default_factory=lambda: {
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 50,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbose": -1,
            "n_jobs": -1,
            "seed": 42,
        }
    )
    n_estimators: int = 600


def _fit(X, y, params, n_estimators, objective="regression", alpha=None):
    p = {**params, "objective": objective}
    if alpha is not None:
        p["alpha"] = alpha
    return lgb.train(p, lgb.Dataset(X, y, categorical_feature=["subsystem"]), n_estimators)


def run_backtest(df: pd.DataFrame, cfg: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retorna (previsões por hora, importância das features média por re-treino)."""
    df = df.rename(columns={"load_mw": "y"})
    df = df[df["ts"] >= cfg.train_start].copy()
    end = pd.Timestamp(cfg.test_end) if cfg.test_end else df.loc[df["y"].notna(), "ts"].max()
    months = pd.date_range(pd.Timestamp(cfg.test_start), end, freq="MS")

    cols_w = feature_columns(df, use_weather=True)
    cols_nw = feature_columns(df, use_weather=False)
    lo_q, hi_q = cfg.alpha / 2, 1 - cfg.alpha / 2

    preds, importances = [], []
    for m in months:
        m_end = m + pd.offsets.MonthBegin(1)
        train = df[(df["ts"] < m) & df["y"].notna() & df[BASE_COL].notna()]
        test = df[(df["ts"] >= m) & (df["ts"] < m_end) & (df["ts"] <= end)].copy()
        if test.empty:
            continue
        target = train["y"] / train[BASE_COL]
        log.info("Mês %s | treino=%d linhas | teste=%d linhas", m.date(), len(train), len(test))

        point = _fit(train[cols_w], target, cfg.params, cfg.n_estimators)
        point_nw = _fit(train[cols_nw], target, cfg.params, cfg.n_estimators)
        q_lo = _fit(train[cols_w], target, cfg.params, cfg.n_estimators, "quantile", lo_q)
        q_hi = _fit(train[cols_w], target, cfg.params, cfg.n_estimators, "quantile", hi_q)

        # intervalo "ingênuo": quantil dos resíduos absolutos *dentro da amostra de treino*
        recent = train[train["ts"] >= m - pd.DateOffset(years=1)]
        in_sample = recent[BASE_COL] * point.predict(recent[cols_w])
        q_naive = np.nanquantile(np.abs(recent["y"] - in_sample), 1 - cfg.alpha)

        base = test[BASE_COL].to_numpy()
        test["yhat"] = base * point.predict(test[cols_w])
        test["yhat_noweather"] = base * point_nw.predict(test[cols_nw])
        ql = base * q_lo.predict(test[cols_w])
        qh = base * q_hi.predict(test[cols_w])
        test["q_lo"], test["q_hi"] = np.minimum(ql, qh), np.maximum(ql, qh)
        test["naive_lo"] = test["yhat"] - q_naive
        test["naive_hi"] = test["yhat"] + q_naive
        test["naive_d1"] = test["lag_24"]
        test["naive_w1"] = test["lag_168"]
        preds.append(
            test[
                [
                    "subsystem",
                    "ts",
                    "date",
                    "y",
                    "yhat",
                    "yhat_noweather",
                    "naive_d1",
                    "naive_w1",
                    "q_lo",
                    "q_hi",
                    "naive_lo",
                    "naive_hi",
                ]
            ]
        )
        importances.append(pd.Series(point.feature_importance("gain"), index=cols_w, name=str(m.date())))

    out = pd.concat(preds, ignore_index=True).sort_values(["subsystem", "ts"])
    imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
    return out.reset_index(drop=True), imp.rename("gain").to_frame()
