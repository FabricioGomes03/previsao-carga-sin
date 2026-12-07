"""Gera tabelas (Markdown) e figuras (PNG) a partir das previsões do backtest."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from carga_sin import conformal, metrics

# Paleta categórica validada (ordem fixa) e tintas de texto
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SUB_NAMES = {"SE": "Sudeste/CO", "S": "Sul", "NE": "Nordeste", "N": "Norte"}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)

POINT_MODELS = {
    "naive_d1": "Ingênuo D-1",
    "naive_w1": "Ingênuo semanal (D-7)",
    "yhat_noweather": "LightGBM sem clima",
    "yhat": "LightGBM com clima",
}
INTERVALS = {
    "naive": "Quantil do resíduo de treino",
    "qr": "Regressão quantílica (LightGBM)",
    "rolling": "Conformal (janela móvel)",
    "aci": "Conformal adaptativo (ACI)",
    "cqr": "CQR (quantílica conformalizada)",
}


def add_intervals(pred: pd.DataFrame, alpha: float, window_days: int = 60) -> pd.DataFrame:
    pred = pred.copy()
    pred["qr_lo"], pred["qr_hi"] = pred["q_lo"], pred["q_hi"]
    for name, res in {
        "rolling": conformal.rolling_conformal(pred, alpha, window_days),
        "aci": conformal.adaptive_conformal(pred, alpha, window_days),
        "cqr": conformal.cqr(pred, alpha, window_days),
    }.items():
        pred[f"{name}_lo"], pred[f"{name}_hi"] = res["lo"], res["hi"]
    return pred


def point_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, name in POINT_MODELS.items():
        for sub, g in [("SIN (todos)", pred), *pred.groupby("subsystem", observed=True)]:
            rows.append(
                {
                    "Modelo": name,
                    "Subsistema": SUB_NAMES.get(sub, sub),
                    "MAPE (%)": metrics.mape(g["y"], g[col]),
                    "MAE (MWmed)": metrics.mae(g["y"], g[col]),
                    "RMSE (MWmed)": metrics.rmse(g["y"], g[col]),
                }
            )
    return pd.DataFrame(rows)


def interval_table(pred: pd.DataFrame, alpha: float) -> pd.DataFrame:
    ev = pred.dropna(subset=["rolling_lo"])  # mesmo período para todos os métodos
    rows = []
    for key, name in INTERVALS.items():
        lo, hi = ev[f"{key}_lo"], ev[f"{key}_hi"]
        rows.append(
            {
                "Método": name,
                f"Cobertura (alvo {1 - alpha:.0%})": metrics.coverage(ev["y"], lo, hi),
                "Pior cobertura mensal": ev.assign(c=(ev["y"] >= lo) & (ev["y"] <= hi))
                .groupby([ev["subsystem"], ev["ts"].dt.to_period("M")], observed=True)["c"]
                .mean()
                .min(),
                "Largura média (MWmed)": metrics.mean_width(lo, hi),
                "Interval score": metrics.interval_score(ev["y"], lo, hi, alpha),
            }
        )
    return pd.DataFrame(rows)


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_forecast_week(pred: pd.DataFrame, path: Path, sub: str = "SE", method: str = "aci"):
    g = pred[pred["subsystem"] == sub].dropna(subset=[f"{method}_lo"])
    last = g["ts"].max().normalize()
    w = g[g["ts"] >= last - pd.Timedelta(days=13)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(
        w["ts"],
        w[f"{method}_lo"],
        w[f"{method}_hi"],
        color=SERIES[0],
        alpha=0.18,
        linewidth=0,
        label=f"Intervalo 90% ({INTERVALS[method]})",
    )
    ax.plot(w["ts"], w["y"], color=TEXT, linewidth=1.6, label="Carga observada")
    ax.plot(w["ts"], w["yhat"], color=SERIES[0], linewidth=2, label="Previsão D+1")
    ax.set_title(f"Previsão D+1 da carga — {SUB_NAMES[sub]}, últimas duas semanas")
    ax.set_ylabel("MWmed")
    ax.legend(loc="upper left", ncols=3, fontsize=9)
    _save(fig, path)


def fig_mape_by_subsystem(table: pd.DataFrame, path: Path):
    t = table[table["Subsistema"] != "SIN (todos)"]
    subs = list(SUB_NAMES.values())
    models = list(POINT_MODELS.values())
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.8 / len(models)
    for i, mname in enumerate(models):
        vals = t[t["Modelo"] == mname].set_index("Subsistema").loc[subs, "MAPE (%)"]
        x = [j + i * width for j in range(len(subs))]
        bars = ax.bar(x, vals, width=width - 0.02, color=SERIES[i], label=mname)
        if mname == models[-1]:
            ax.bar_label(bars, fmt="%.1f", fontsize=8, color=TEXT, padding=2)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(subs))], subs)
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Erro percentual médio por subsistema (menor é melhor)")
    ax.legend(ncols=2, fontsize=9)
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def fig_rolling_coverage(pred: pd.DataFrame, path: Path, alpha: float):
    ev = pred.dropna(subset=["rolling_lo"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, key in enumerate(["naive", "qr", "rolling", "aci"]):
        hit = ((ev["y"] >= ev[f"{key}_lo"]) & (ev["y"] <= ev[f"{key}_hi"])).astype(float)
        daily = hit.groupby(ev["date"]).mean().rolling(30, min_periods=20).mean()
        ax.plot(daily.index, daily.values, color=SERIES[i], linewidth=1.8, label=INTERVALS[key])
    ax.axhline(1 - alpha, color=TEXT2, linestyle="--", linewidth=1)
    ax.text(ev["date"].min(), 1 - alpha + 0.005, f"alvo {1 - alpha:.0%}", color=TEXT2, fontsize=8)
    ax.set_ylabel("Cobertura (média móvel 30 dias)")
    ax.set_title("Cobertura dos intervalos ao longo do tempo (todos os subsistemas)")
    ax.legend(ncols=2, fontsize=9, loc="lower left")
    _save(fig, path)


def fig_error_by_hour(pred: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (sub, g) in enumerate(pred.groupby("subsystem", observed=True)):
        ape = (g["y"] - g["yhat"]).abs() / g["y"] * 100
        by_h = ape.groupby(g["ts"].dt.hour).mean()
        ax.plot(by_h.index, by_h.values, color=SERIES[i], marker="o", markersize=4, label=SUB_NAMES[sub])
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("MAPE (%)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_title("Erro do LightGBM com clima por hora do dia")
    ax.legend(ncols=4, fontsize=9)
    _save(fig, path)


def fig_importance(imp: pd.DataFrame, path: Path, top: int = 15):
    s = imp["gain"].head(top)[::-1]
    s = s / s.sum() * 100
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(s.index, s.values, color=SERIES[0], height=0.6)
    ax.set_xlabel("Participação no ganho total (%) — top 15")
    ax.set_title("Importância das features (LightGBM, média dos re-treinos)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def build_report(pred: pd.DataFrame, imp: pd.DataFrame, out_dir: Path, alpha: float) -> str:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pred = add_intervals(pred, alpha)
    pt = point_table(pred)
    it = interval_table(pred, alpha)

    fig_forecast_week(pred, fig_dir / "previsao_semana_se.png")
    fig_mape_by_subsystem(pt, fig_dir / "mape_subsistema.png")
    fig_rolling_coverage(pred, fig_dir / "cobertura_movel.png", alpha)
    fig_error_by_hour(pred, fig_dir / "erro_por_hora.png")
    fig_importance(imp, fig_dir / "importancia_features.png")

    sin = pt[pt["Subsistema"] == "SIN (todos)"].drop(columns="Subsistema")
    period = f"{pred['ts'].min():%d/%m/%Y} a {pred['ts'].max():%d/%m/%Y}"
    md = [
        "# Resultados do backtest",
        "",
        f"Período de teste: **{period}** (re-treino mensal, previsão D+1 hora a hora).",
        "",
        "## Previsão pontual — todos os subsistemas",
        "",
        sin.to_markdown(index=False, floatfmt=".2f"),
        "",
        "## Previsão pontual — por subsistema",
        "",
        pt[pt["Subsistema"] != "SIN (todos)"].to_markdown(index=False, floatfmt=".2f"),
        "",
        f"## Intervalos de previsão (nível nominal {1 - alpha:.0%})",
        "",
        "Avaliado após 60 dias de aquecimento da calibração rolante.",
        "",
        it.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    text = "\n".join(md)
    (out_dir / "results.md").write_text(text, encoding="utf-8")
    pred.to_parquet(out_dir / "predictions.parquet")
    return text
