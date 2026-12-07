# ⚡ Previsão D+1 da carga de energia do SIN com intervalos via Conformal Prediction

> **EN summary:** Day-ahead hourly electricity load forecasting for Brazil's four grid subsystems (ONS open data),
> evaluated with a ~3-year rolling-origin backtest. A global LightGBM model with weather features reaches
> **2.4% MAPE** against 4.9% for the best seasonal-naive baseline. For prediction intervals, **online conformal
> methods (rolling split, ACI and CQR) reach ~90% coverage at a 90% target**, while in-sample residual
> quantiles and raw quantile regression under-cover (80–82%).

Previsão hora a hora da carga de energia elétrica do **dia seguinte** para os quatro subsistemas do Sistema
Interligado Nacional (Sudeste/Centro-Oeste, Sul, Nordeste e Norte), com **intervalos de previsão que têm a
cobertura que prometem**. Tudo usa dados públicos e é reproduzido com um único comando.

![Previsão D+1 com intervalo conformal](reports/figures/previsao_semana_se.png)

## Resultados principais

Backtest com origem móvel de **jan/2024 a nov/2026**: re-treino mensal e cerca de 100 mil previsões
horárias fora da amostra.

| Modelo | MAPE | MAE (MWmed) | RMSE (MWmed) |
|:--|--:|--:|--:|
| Ingênuo D-1 (mesma hora de ontem) | 6,01% | 1.200 | 2.176 |
| Ingênuo semanal (mesma hora, semana passada) | 4,93% | 1.042 | 1.787 |
| LightGBM sem clima | 2,92% | 593 | 971 |
| **LightGBM com clima** | **2,42%** | **458** | **725** |

**Intervalos de 90%.** Um intervalo de 90% só é útil se contiver o valor real em cerca de 90% das vezes:

| Método | Cobertura | Pior mês | Interval score ↓ |
|:--|--:|--:|--:|
| Quantil do resíduo de treino (abordagem comum) | 79,5% ❌ | 31,8% | 3.858 |
| Regressão quantílica (LightGBM) | 82,0% ❌ | 56,9% | 2.876 |
| Conformal com janela móvel | 89,5% ✅ | 63,7% | 2.740 |
| Conformal adaptativo (ACI) | 89,9% ✅ | 77,4% | 2.738 |
| **CQR: regressão quantílica conformalizada** | **89,8% ✅** | **77,8%** | **2.689** |

![Cobertura ao longo do tempo](reports/figures/cobertura_movel.png)

**Leitura:**
- **Os erros dentro da amostra subestimam a incerteza real.** O intervalo feito com os resíduos do treino
  fica bem abaixo da cobertura prometida e chega a 32% no pior mês.
- **A regressão quantílica sozinha também não basta.** Ela fica abaixo da cobertura nominal porque a
  distribuição muda ao longo do tempo.
- **Os métodos conformal *online*** recalibram com os resíduos mais recentes e acertam a cobertura média.
  O **ACI** e o **CQR** ainda reduzem muito a pior cobertura mensal, porque reagem mais rápido a mudanças
  de regime. O CQR tem o melhor interval score, que equilibra largura do intervalo e erros de cobertura.

Os resultados completos, por subsistema, estão em [reports/results.md](reports/results.md).

| | |
|:--:|:--:|
| ![MAPE por subsistema](reports/figures/mape_subsistema.png) | ![Erro por hora](reports/figures/erro_por_hora.png) |

## Como funciona

```
ONS (carga horária) ─┐
                      ├─► features (lags ≥ 24h, calendário, feriados, temperatura)
Open-Meteo (clima) ──┘          │
                                ▼
                 LightGBM global (4 subsistemas)
                 alvo = carga / média da mesma hora nos últimos 7 dias
                                │
          ┌─────────────────────┼──────────────────────┐
          ▼                     ▼                      ▼
   previsão pontual    regressão quantílica     resíduos de dias anteriores
                                │                      │
                                └──────► Conformal online (rolling, ACI, CQR)
```

**Decisões de modelagem:**
- **Cenário realista de D+1.** À meia-noite, o modelo prevê as 24 horas do dia seguinte. Toda feature de
  carga usa lag ≥ 24h, e um teste automatizado garante que não há vazamento de informação
  ([tests/test_features.py](tests/test_features.py)).
- **O alvo é relativo ao nível recente.** Árvores não extrapolam tendência, então o modelo prevê a razão
  entre a carga e a média da mesma hora nos últimos 7 dias. Isso mantém o modelo estável com o
  crescimento da carga ao longo dos anos.
- **Um modelo global** para os quatro subsistemas, com o subsistema como variável categórica. Os
  subsistemas compartilham padrões de calendário e de clima.
- **Feriados nacionais, pontes e vésperas**, usando a biblioteca `holidays`.
- **Temperatura e umidade** ponderadas pelas principais capitais de cada subsistema.
- **Conformal sem olhar o futuro.** Cada intervalo usa apenas resíduos de dias anteriores, e um teste
  verifica que mudar o futuro não altera o passado.

## Como reproduzir

Requer [uv](https://docs.astral.sh/uv/). Todos os dados são públicos e baixados automaticamente.

```bash
uv sync
uv run python -m carga_sin.pipeline --quick   # teste rápido (~2 min, 6 meses de backtest)
uv run python -m carga_sin.pipeline           # backtest completo (~30 min)
uv run pytest                                 # testes
```

## Estrutura

```
src/carga_sin/
  data.py        download e limpeza (ONS + Open-Meteo)
  features.py    engenharia de features sem vazamento
  backtest.py    origem móvel, re-treino mensal, LightGBM pontual + quantílico
  conformal.py   rolling conformal, ACI (Gibbs & Candès, 2021), CQR (Romano et al., 2019)
  metrics.py     MAPE, MAE, RMSE, cobertura, interval score (Winkler)
  report.py      tabelas e figuras
  pipeline.py    orquestração (CLI)
tests/           vazamento, cobertura conformal em dados sintéticos, limpeza de dados
```

## Limitações e próximos passos

- **A temperatura usada é a realizada**, como se fosse uma previsão meteorológica perfeita. Em produção
  entraria a previsão numérica do tempo, e o ganho de "com clima" seria menor. A ablação "sem clima"
  mostra o limite inferior.
- **Os pesos das cidades** por subsistema são aproximados pela população, e não por carga real.
- **Próximos passos:** intervalos condicionais por hora do dia (Mondrian conformal), previsão
  hierárquica (SIN = soma dos subsistemas) e modelos globais neurais (N-HiTS, TFT) como comparação.

## Dados e referências

- **Carga:** [ONS — Dados Abertos, Curva de Carga Horária](https://dados.ons.org.br/dataset/curva-carga)
- **Clima:** [Open-Meteo Historical Weather API](https://open-meteo.com/) (CC BY 4.0)
- Gibbs, I. & Candès, E. (2021). *Adaptive Conformal Inference Under Distribution Shift.* NeurIPS.
- Romano, Y., Patterson, E. & Candès, E. (2019). *Conformalized Quantile Regression.* NeurIPS.
- Gneiting, T. & Raftery, A. (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA.

Licença: MIT.
