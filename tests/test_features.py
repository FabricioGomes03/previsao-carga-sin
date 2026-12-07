import numpy as np
import pandas as pd

from carga_sin import metrics
from carga_sin.data import clean_load
from carga_sin.features import MIN_LAG, build_features, feature_columns


def _load(n_days=40):
    ts = pd.date_range("2025-01-01", periods=n_days * 24, freq="h")
    y = 1000 + 100 * np.sin(np.arange(len(ts)) * 2 * np.pi / 24)
    return pd.DataFrame({"subsystem": "SE", "ts": ts, "load_mw": y})


def test_no_leakage():
    """Mudar a carga das últimas 23h não pode alterar nenhuma feature dessas horas."""
    load = _load()
    f1 = build_features(load, None)
    load2 = load.copy()
    load2.loc[load2.index[-(MIN_LAG - 1) :], "load_mw"] *= 10
    f2 = build_features(load2, None)
    cols = [c for c in feature_columns(f1, use_weather=False) if c != "subsystem"]
    tail = f1.index[-(MIN_LAG - 1) :]
    pd.testing.assert_frame_equal(f1.loc[tail, cols], f2.loc[tail, cols])


def test_holiday_flags():
    load = _load()
    f = build_features(load, None)
    new_year = f[f["ts"] == "2025-01-01 10:00"]
    assert new_year["is_holiday"].item() == 1
    assert f[f["ts"] == "2025-01-02 10:00"]["post_holiday"].item() == 1


def test_clean_load_parses_strings_and_fills_short_gaps():
    raw = pd.DataFrame(
        {
            "id_subsistema": ["SE"] * 4,
            "nom_subsistema": ["SUDESTE"] * 4,
            "din_instante": pd.to_datetime(
                ["2025-01-01 00:00", "2025-01-01 01:00", "2025-01-01 03:00", "2025-01-01 04:00"]
            ),
            "val_cargaenergiahomwmed": ["10.0", "20.0", "40.0", "-1"],
        }
    )
    out = clean_load(raw)
    assert len(out) == 5  # hora 02 reindexada
    assert out.loc[out["ts"] == "2025-01-01 02:00", "load_mw"].item() == 30.0
    assert np.isnan(out.loc[out["ts"] == "2025-01-01 04:00", "load_mw"].item())


def test_interval_score_penalizes_misses():
    y = np.array([10.0])
    assert metrics.interval_score(y, [9], [11], 0.1) == 2
    assert metrics.interval_score(y, [11], [12], 0.1) == 1 + 20
