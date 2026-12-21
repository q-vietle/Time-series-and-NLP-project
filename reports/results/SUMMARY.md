# Recomputed forecasting results

Orders are selected independently in every training window. Metrics are
unweighted means of scored folds. MASE uses the training weekly-naive scale.

| Vaccine | Selected model | MASE | Naive MASE | 95% coverage | Scored days |
|---|---|---|---|---|---|
| pfizer | trend_arma | 0.844 | 1.468 | 0.893 | 26 |
| moderna | trend_arma | 1.157 | 1.697 | 0.809 | 27 |
| astrazeneca | unavailable | — | — | — | 0 |

These scores were used to select the model and are not an independent final test.
The CSVs and JSONs in each vaccine directory contain fold details, diagnostics
and the complete configuration. Annotation was not rerun.
