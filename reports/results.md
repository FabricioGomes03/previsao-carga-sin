# Resultados do backtest

Período de teste: **01/01/2024 a 27/11/2026** (re-treino mensal, previsão D+1 hora a hora).

## Previsão pontual — todos os subsistemas

| Modelo                |   MAPE (%) |   MAE (MWmed) |   RMSE (MWmed) |
|:----------------------|-----------:|--------------:|---------------:|
| Ingênuo D-1           |       6.01 |       1200.10 |        2175.78 |
| Ingênuo semanal (D-7) |       4.93 |       1042.46 |        1786.95 |
| LightGBM sem clima    |       2.92 |        593.01 |         970.65 |
| LightGBM com clima    |       2.42 |        457.77 |         725.17 |

## Previsão pontual — por subsistema

| Modelo                | Subsistema   |   MAPE (%) |   MAE (MWmed) |   RMSE (MWmed) |
|:----------------------|:-------------|-----------:|--------------:|---------------:|
| Ingênuo D-1           | Sudeste/CO   |       5.94 |       2593.87 |        3787.81 |
| Ingênuo D-1           | Sul          |       9.53 |       1272.70 |        1861.92 |
| Ingênuo D-1           | Nordeste     |       4.91 |        633.44 |         965.03 |
| Ingênuo D-1           | Norte        |       3.66 |        300.37 |         436.61 |
| Ingênuo semanal (D-7) | Sudeste/CO   |       5.42 |       2392.95 |        3192.65 |
| Ingênuo semanal (D-7) | Sul          |       7.41 |       1019.18 |        1400.18 |
| Ingênuo semanal (D-7) | Nordeste     |       3.77 |        500.36 |         705.46 |
| Ingênuo semanal (D-7) | Norte        |       3.12 |        257.34 |         348.63 |
| LightGBM sem clima    | Sudeste/CO   |       2.90 |       1289.01 |        1701.67 |
| LightGBM sem clima    | Sul          |       4.28 |        594.48 |         801.58 |
| LightGBM sem clima    | Nordeste     |       2.37 |        313.70 |         420.46 |
| LightGBM sem clima    | Norte        |       2.12 |        174.83 |         231.60 |
| LightGBM com clima    | Sudeste/CO   |       2.01 |        887.72 |        1209.25 |
| LightGBM com clima    | Sul          |       3.46 |        477.68 |         652.98 |
| LightGBM com clima    | Nordeste     |       2.31 |        306.96 |         412.39 |
| LightGBM com clima    | Norte        |       1.92 |        158.72 |         211.51 |

## Intervalos de previsão (nível nominal 90%)

Avaliado após 60 dias de aquecimento da calibração rolante.

| Método                          |   Cobertura (alvo 90%) |   Pior cobertura mensal |   Largura média (MWmed) |   Interval score |
|:--------------------------------|-----------------------:|------------------------:|------------------------:|-----------------:|
| Quantil do resíduo de treino    |                  0.795 |                   0.318 |                1368.063 |         3858.345 |
| Regressão quantílica (LightGBM) |                  0.820 |                   0.569 |                1602.930 |         2876.227 |
| Conformal (janela móvel)        |                  0.895 |                   0.637 |                1910.530 |         2740.103 |
| Conformal adaptativo (ACI)      |                  0.899 |                   0.774 |                1953.466 |         2738.258 |
| CQR (quantílica conformalizada) |                  0.898 |                   0.778 |                2020.469 |         2689.261 |
