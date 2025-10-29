# Relatório CV vs LB — Baseline + Blend

## Métricas CV (5-fold, GroupKFold por imagem)

- **Tabular**: R² ponderado 0.5982 (`artifacts/metrics_tab.json`)
- **CNN**: R² ponderado 0.2571 (`artifacts/metrics_cnn.json`)
- **Blend (0.17 visão / 0.83 tabular)**: R² ponderado 0.6122 (`artifacts/metrics_blend.json`)

## Submissões geradas

- `submissions/sub_local_baseline.csv` — apenas CNN
- `submissions/sub_blend.csv` — combinação tabular + CNN (recomendada)

## Status LB

Ainda não enviada. Após submissão manual no Kaggle, registrar aqui o score público e comparar com as métricas CV acima.
