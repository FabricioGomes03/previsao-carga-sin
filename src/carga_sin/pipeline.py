"""Pipeline ponta a ponta: download -> features -> backtest -> relatório.

Uso:
    uv run python -m carga_sin.pipeline            # pipeline completo
    uv run python -m carga_sin.pipeline --quick    # teste rápido (6 meses de teste)
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from carga_sin.backtest import BacktestConfig, run_backtest
from carga_sin.data import download_load, download_weather
from carga_sin.features import build_features
from carga_sin.report import build_report

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--first-year", type=int, default=2015)
    ap.add_argument("--test-start", default="2024-01-01")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--quick", action="store_true", help="backtest curto, para testar o pipeline")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    raw, proc, reports = ROOT / "data/raw", ROOT / "data/processed", ROOT / "reports"
    proc.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    years = list(range(args.first_year, pd.Timestamp.now().year + 1))
    load = download_load(years, raw)
    last = load.dropna(subset=["load_mw"])["ts"].max()
    # o Open-Meteo histórico tem alguns dias de defasagem; cortamos a série no menor fim
    weather = download_weather(f"{args.first_year}-01-01", f"{(last - pd.Timedelta(days=6)):%Y-%m-%d}", raw)
    w_last = weather.dropna(subset=["temp"])["ts"].max()
    load = load[load["ts"] <= w_last.normalize() - pd.Timedelta(hours=1)]

    df = build_features(load, weather)
    df.to_parquet(proc / "features.parquet")

    cfg = BacktestConfig(test_start=args.test_start, alpha=args.alpha)
    if args.quick:
        cfg.test_start = f"{(last - pd.DateOffset(months=6)):%Y-%m-01}"
        cfg.n_estimators = 200
    pred, imp = run_backtest(df, cfg)
    imp.to_csv(reports / "feature_importance.csv")
    print(build_report(pred, imp, reports, args.alpha))
    logging.info("Concluído em %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
