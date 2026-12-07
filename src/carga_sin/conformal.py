"""Intervalos de previsão com conformal prediction em regime *online*.

Todos os métodos usam apenas resíduos de dias **anteriores** ao dia previsto
(calibração rolante), então não há vazamento de informação do futuro.

Métodos implementados
---------------------
- ``rolling_conformal``: split conformal com escore |y - ŷ| em janela móvel de W dias.
- ``adaptive_conformal`` (ACI, Gibbs & Candès, 2021): ajusta o nível alfa a cada dia
  conforme os erros de cobertura recentes; robusto a mudança de distribuição.
- ``cqr`` (Conformalized Quantile Regression, Romano et al., 2019): calibra os
  quantis de um modelo de regressão quantílica.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Quantil com correção de amostra finita: ceil((n+1)(1-alpha))/n."""
    scores = scores[~np.isnan(scores)]
    n = len(scores)
    if n == 0:
        return np.nan
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return np.inf
    return float(np.quantile(scores, level, method="higher"))


def _daily_blocks(df: pd.DataFrame):
    """Itera por (subsistema, índices de cada dia), em ordem temporal."""
    for sub, g in df.groupby("subsystem", observed=True):
        g = g.sort_values("ts")
        days = g["date"].to_numpy()
        uniq, starts = np.unique(days, return_index=True)
        ends = np.append(starts[1:], len(g))
        yield sub, g.index.to_numpy(), list(zip(uniq, starts, ends, strict=True))


def rolling_conformal(
    df: pd.DataFrame, alpha: float = 0.1, window_days: int = 60, pred_col: str = "yhat"
) -> pd.DataFrame:
    """Intervalo simétrico ŷ ± q, com q calibrado nos últimos `window_days` dias."""
    lo = pd.Series(np.nan, index=df.index)
    hi = pd.Series(np.nan, index=df.index)
    for _, idx, blocks in _daily_blocks(df):
        resid = np.abs(df.loc[idx, "y"].to_numpy() - df.loc[idx, pred_col].to_numpy())
        yhat = df.loc[idx, pred_col].to_numpy()
        for i, (_, s, e) in enumerate(blocks):
            if i < window_days:
                continue
            cs = blocks[i - window_days][1]
            q = conformal_quantile(resid[cs:s], alpha)
            lo.loc[idx[s:e]] = yhat[s:e] - q
            hi.loc[idx[s:e]] = yhat[s:e] + q
    return pd.DataFrame({"lo": lo, "hi": hi})


def adaptive_conformal(
    df: pd.DataFrame,
    alpha: float = 0.1,
    window_days: int = 60,
    gamma: float = 0.02,
    pred_col: str = "yhat",
) -> pd.DataFrame:
    """ACI: alpha_{t+1} = alpha_t + gamma * (alpha - err_t), com err_t = taxa de erro do dia t."""
    lo = pd.Series(np.nan, index=df.index)
    hi = pd.Series(np.nan, index=df.index)
    for _, idx, blocks in _daily_blocks(df):
        y = df.loc[idx, "y"].to_numpy()
        yhat = df.loc[idx, pred_col].to_numpy()
        resid = np.abs(y - yhat)
        alpha_t = alpha
        for i, (_, s, e) in enumerate(blocks):
            if i < window_days:
                continue
            cs = blocks[i - window_days][1]
            a = float(np.clip(alpha_t, 1e-4, 0.999))
            q = conformal_quantile(resid[cs:s], a)
            lo.loc[idx[s:e]] = yhat[s:e] - q
            hi.loc[idx[s:e]] = yhat[s:e] + q
            # atualização só depois de observar o dia (online)
            obs = ~np.isnan(y[s:e])
            if obs.any():
                err = float(np.mean(resid[s:e][obs] > q))
                alpha_t = alpha_t + gamma * (alpha - err)
    return pd.DataFrame({"lo": lo, "hi": hi})


def cqr(
    df: pd.DataFrame,
    alpha: float = 0.1,
    window_days: int = 60,
    lo_col: str = "q_lo",
    hi_col: str = "q_hi",
) -> pd.DataFrame:
    """CQR: [q_lo - Q, q_hi + Q], Q = quantil conformal de max(q_lo - y, y - q_hi)."""
    lo = pd.Series(np.nan, index=df.index)
    hi = pd.Series(np.nan, index=df.index)
    for _, idx, blocks in _daily_blocks(df):
        y = df.loc[idx, "y"].to_numpy()
        ql = df.loc[idx, lo_col].to_numpy()
        qh = df.loc[idx, hi_col].to_numpy()
        scores = np.maximum(ql - y, y - qh)
        for i, (_, s, e) in enumerate(blocks):
            if i < window_days:
                continue
            cs = blocks[i - window_days][1]
            q = conformal_quantile(scores[cs:s], alpha)
            lo.loc[idx[s:e]] = ql[s:e] - q
            hi.loc[idx[s:e]] = qh[s:e] + q
    return pd.DataFrame({"lo": lo, "hi": hi})
