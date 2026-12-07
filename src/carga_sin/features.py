"""Engenharia de features para previsão do dia seguinte (D+1, 24 horas).

Cenário de previsão: às 00h do dia D+1 prevemos as 24 horas de D+1 usando
apenas carga observada até 23h de D. Por isso **toda feature de carga usa lag >= 24h**
(ver `MIN_LAG` e o teste `test_no_leakage`).

Temperatura: usamos a temperatura *realizada* como proxy de uma previsão
meteorológica perfeita. Em produção ela viria de um modelo NWP; o efeito dessa
escolha é medido na ablação "sem clima" do relatório.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

MIN_LAG = 24
LOAD_LAGS = [24, 48, 72, 96, 120, 144, 168, 336, 504]

CALENDAR_FEATURES = [
    "hour",
    "dow",
    "month",
    "doy_sin",
    "doy_cos",
    "is_holiday",
    "is_bridge",
    "pre_holiday",
    "post_holiday",
    "is_weekend",
    "trend",
]
WEATHER_FEATURES = ["temp", "rh", "temp_ma24", "temp_max_day", "cdd", "temp_delta24"]


def _br_holidays(years: range) -> set:
    return set(holidays.Brazil(years=years).keys())


def calendar_features(ts: pd.Series) -> pd.DataFrame:
    years = range(ts.dt.year.min() - 1, ts.dt.year.max() + 2)
    hol = _br_holidays(years)
    date = ts.dt.normalize()
    d = date.dt.date
    is_hol = d.isin(hol)
    prev_day = (date - pd.Timedelta(days=1)).dt.date
    next_day = (date + pd.Timedelta(days=1)).dt.date
    dow = ts.dt.day_of_week
    # "ponte": segunda antes de feriado na terça ou sexta depois de feriado na quinta
    bridge = ((dow == 0) & next_day.isin(hol)) | ((dow == 4) & prev_day.isin(hol))
    doy = ts.dt.day_of_year
    return pd.DataFrame(
        {
            "hour": ts.dt.hour,
            "dow": dow,
            "month": ts.dt.month,
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "is_holiday": is_hol.astype(int),
            "is_bridge": bridge.astype(int),
            "pre_holiday": next_day.isin(hol).astype(int),
            "post_holiday": prev_day.isin(hol).astype(int),
            "is_weekend": (dow >= 5).astype(int),
            "trend": (ts - pd.Timestamp("2000-01-01")).dt.days / 365.25,
        },
        index=ts.index,
    )


def build_features(load: pd.DataFrame, weather: pd.DataFrame | None) -> pd.DataFrame:
    """Gera a tabela de modelagem (uma linha por subsistema x hora)."""
    frames = []
    for sub, g in load.sort_values("ts").groupby("subsystem"):
        g = g.set_index("ts").asfreq("h")
        g["subsystem"] = sub
        y = g["load_mw"]
        feats = pd.DataFrame(index=g.index)
        for lag in LOAD_LAGS:
            feats[f"lag_{lag}"] = y.shift(lag)
        base = y.shift(MIN_LAG)
        feats["roll_mean_24"] = base.rolling(24, min_periods=20).mean()
        feats["roll_mean_168"] = base.rolling(168, min_periods=150).mean()
        feats["roll_std_168"] = base.rolling(168, min_periods=150).std()
        # média da mesma hora nos últimos 7 dias
        feats["same_hour_mean_7d"] = feats[[f"lag_{k}" for k in range(24, 169, 24)]].mean(axis=1)
        feats["ratio_lag24_lag168"] = feats["lag_24"] / feats["lag_168"]
        g = pd.concat([g, feats], axis=1)
        frames.append(g.reset_index(names="ts"))
    df = pd.concat(frames, ignore_index=True)
    df = pd.concat([df, calendar_features(df["ts"])], axis=1)

    if weather is not None:
        w = weather.sort_values("ts").copy()
        parts = []
        for sub, gw in w.groupby("subsystem"):
            gw = gw.set_index("ts").asfreq("h")
            gw["subsystem"] = sub
            gw["temp_ma24"] = gw["temp"].rolling(24, min_periods=12).mean()
            gw["temp_max_day"] = gw["temp"].groupby(gw.index.normalize()).transform("max")
            gw["cdd"] = (gw["temp"] - 22).clip(lower=0)
            gw["temp_delta24"] = gw["temp"] - gw["temp"].shift(24)
            parts.append(gw.reset_index(names="ts"))
        w = pd.concat(parts, ignore_index=True)
        df = df.merge(w[["subsystem", "ts", *WEATHER_FEATURES]], on=["subsystem", "ts"], how="left")

    df["subsystem"] = pd.Categorical(df["subsystem"], categories=["SE", "S", "NE", "N"])
    df["date"] = df["ts"].dt.normalize()
    return df


def feature_columns(df: pd.DataFrame, use_weather: bool = True) -> list[str]:
    cols = (
        ["subsystem"]
        + [f"lag_{lag}" for lag in LOAD_LAGS]
        + [
            "roll_mean_24",
            "roll_mean_168",
            "roll_std_168",
            "same_hour_mean_7d",
            "ratio_lag24_lag168",
        ]
        + CALENDAR_FEATURES
    )
    if use_weather:
        cols += [c for c in WEATHER_FEATURES if c in df.columns]
    return cols
