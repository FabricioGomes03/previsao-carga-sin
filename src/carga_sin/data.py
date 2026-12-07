"""Download e limpeza dos dados de carga horária do ONS e de temperatura do Open-Meteo."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from carga_sin import _http  # noqa: F401  (usa certificados do sistema operacional)

log = logging.getLogger(__name__)

ONS_URL = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_{year}.parquet"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

SUBSYSTEMS = ["SE", "S", "NE", "N"]

# Cidades representativas de cada subsistema, com peso aproximado pela população
# da região metropolitana. A temperatura do subsistema é a média ponderada.
CITIES: dict[str, list[tuple[str, float, float, float]]] = {
    "SE": [
        ("Sao Paulo", -23.55, -46.63, 0.45),
        ("Rio de Janeiro", -22.91, -43.17, 0.25),
        ("Belo Horizonte", -19.92, -43.94, 0.15),
        ("Brasilia", -15.79, -47.88, 0.08),
        ("Goiania", -16.68, -49.25, 0.07),
    ],
    "S": [
        ("Porto Alegre", -30.03, -51.23, 0.40),
        ("Curitiba", -25.43, -49.27, 0.35),
        ("Florianopolis", -27.60, -48.55, 0.25),
    ],
    "NE": [
        ("Salvador", -12.97, -38.50, 0.30),
        ("Recife", -8.05, -34.88, 0.30),
        ("Fortaleza", -3.73, -38.52, 0.30),
        ("Sao Luis", -2.53, -44.30, 0.10),
    ],
    "N": [
        ("Belem", -1.46, -48.50, 0.50),
        ("Manaus", -3.12, -60.02, 0.30),
        ("Palmas", -10.18, -48.33, 0.20),
    ],
}


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "carga-sin-forecast (portfolio project)"
    return s


def download_load(years: list[int], raw_dir: Path) -> pd.DataFrame:
    """Baixa (com cache local) a curva de carga horária do ONS para os anos pedidos."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    with _session() as s:
        for year in years:
            path = raw_dir / f"CURVA_CARGA_{year}.parquet"
            current_year = pd.Timestamp.now().year
            if not path.exists() or year >= current_year:
                log.info("Baixando carga ONS %s", year)
                r = s.get(ONS_URL.format(year=year), timeout=120)
                r.raise_for_status()
                path.write_bytes(r.content)
            frames.append(pd.read_parquet(path))
    return clean_load(pd.concat(frames, ignore_index=True))


def clean_load(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza o dado bruto do ONS em formato longo: subsystem, ts, load_mw.

    - converte o valor (string no arquivo original) para float;
    - remove duplicatas de timestamp;
    - reindexa para grade horária completa e interpola buracos curtos (<= 3h);
    - marca como NaN valores não físicos (<= 0).
    """
    out = pd.DataFrame(
        {
            "subsystem": df["id_subsistema"].astype(str).str.strip(),
            "ts": pd.to_datetime(df["din_instante"]),
            "load_mw": pd.to_numeric(df["val_cargaenergiahomwmed"], errors="coerce"),
        }
    )
    out = out[out["subsystem"].isin(SUBSYSTEMS)]
    out.loc[out["load_mw"] <= 0, "load_mw"] = np.nan
    out = out.groupby(["subsystem", "ts"], as_index=False)["load_mw"].mean()

    pieces = []
    for sub, g in out.groupby("subsystem"):
        idx = pd.date_range(g["ts"].min(), g["ts"].max(), freq="h")
        g = g.set_index("ts").reindex(idx)
        g["load_mw"] = g["load_mw"].interpolate(limit=3, limit_area="inside")
        g["subsystem"] = sub
        pieces.append(g.rename_axis("ts").reset_index())
    return pd.concat(pieces, ignore_index=True)[["subsystem", "ts", "load_mw"]]


def download_weather(start: str, end: str, raw_dir: Path) -> pd.DataFrame:
    """Temperatura horária (°C) ponderada por subsistema, via Open-Meteo (gratuito, sem chave).

    Os horários são pedidos em GMT e convertidos para UTC-3 fixo (horário de Brasília
    padrão), que é a convenção da série do ONS.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"weather_{start}_{end}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    rows = []
    with _session() as s:
        for sub, cities in CITIES.items():
            acc = None
            for name, lat, lon, w in cities:
                log.info("Baixando temperatura de %s (%s)", name, sub)
                r = s.get(
                    OPEN_METEO_URL,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": start,
                        "end_date": end,
                        "hourly": "temperature_2m,relative_humidity_2m",
                        "timezone": "GMT",
                    },
                    timeout=300,
                )
                r.raise_for_status()
                h = r.json()["hourly"]
                city = pd.DataFrame(
                    {
                        "ts": pd.to_datetime(h["time"]) - pd.Timedelta(hours=3),
                        "temp": np.asarray(h["temperature_2m"], dtype=float) * w,
                        "rh": np.asarray(h["relative_humidity_2m"], dtype=float) * w,
                    }
                ).set_index("ts")
                acc = city if acc is None else acc.add(city, fill_value=np.nan)
            acc = acc.reset_index()
            acc["subsystem"] = sub
            rows.append(acc)
    weather = pd.concat(rows, ignore_index=True)[["subsystem", "ts", "temp", "rh"]]
    weather.to_parquet(path)
    return weather
