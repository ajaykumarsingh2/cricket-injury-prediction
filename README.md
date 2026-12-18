# Predicting Injury Risk in Cricket Bowlers from Match Workload

A leakage-controlled machine-learning study of whether match-level workload history can predict injury-labelled matches for cricket bowlers. Completed as an MSc Computing (AI) practicum at Dublin City University.

**Authors:** Ajay Kumar Singh and Prashant Kumar Sengar (see [CONTRIBUTIONS.md](CONTRIBUTIONS.md))
**Paper:** [docs/Practicum_Final_Paper.pdf](docs/Practicum_Final_Paper.pdf)

## Summary

- **Data:** 10,704 match records, 61 bowlers, 1997-2025, 238 injury-labelled matches (2.22%). Public Kaggle dataset (see [data/README.md](data/README.md)).
- **Features:** acute/chronic workload, coupled and decoupled ACWR, EWMA ratio, rolling overs, rest days, prior injury history. Built only from *earlier* matches so the target match never leaks into its own features.
- **Models:** logistic regression, random forest, XGBoost, LightGBM, CatBoost, a 5-match LSTM, plus episode-level Kaplan-Meier / Cox survival analysis, SHAP, and a cost-sensitive threshold experiment.
- **Validation:** (1) chronological split: train < 2022, threshold selection on 2022-23, final test on 2024-25; (2) 5-fold `StratifiedGroupKFold` by player to test generalisation to unseen players.

## Main results

**Future holdout (2024-25, test prevalence 6.2%)**. Thresholds chosen on validation data.

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Random forest (selected on validation PR-AUC) | 0.572 | 0.087 |
| XGBoost | 0.563 | 0.099 |
| Logistic regression | 0.570 | 0.079 |
| CatBoost | 0.553 | 0.084 |
| LightGBM | 0.551 | 0.095 |
| LSTM (5-match sequences) | 0.590 | 0.093 |

**Unseen-player validation (5-fold grouped CV, overall prevalence 2.2%)**

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| CatBoost | 0.684 | 0.049 |
| XGBoost | 0.683 | 0.046 |
| Logistic regression | 0.678 | 0.049 |
| Random forest | 0.675 | 0.045 |
| LightGBM | 0.648 | 0.045 |

**Survival analysis (exploratory):** hazard ratio 1.49 for pacers (95% CI 1.04-2.14) and 1.23 per standard deviation of coupled ACWR (95% CI 1.05-1.43). These are associations, not causal effects.

**Takeaway:** match-level workload carries only a *limited* predictive signal. PR-AUC stays low, a threshold tuned on validation data did not reduce cost on the future test period, and no model is deployment-ready. The main contribution is the evaluation design and honest reporting of weak and negative results.

## Limitations

- The injury label is the dataset's own binary indicator; its definition, timing and clinical verification are undocumented.
- Match overs omit training load, bowling intensity, biomechanics, recovery, and weather/pitch factors.
- Only 238 positive events from 61 players: wide uncertainty, so differences between models should not be over-interpreted.
- In the unseen-player CV, thresholds (and hence precision/recall/F1) were chosen on the pooled out-of-fold predictions, so they are optimistic; ROC-AUC and PR-AUC are not affected.
- In the survival analysis, covariates are taken from the last match of each injury-free spell, so hazard ratios should be read as exploratory associations.

## Note on the final paper

The paper also reports player-cluster bootstrap intervals, Platt calibration and a feature ablation. The notebooks in this repository (01-06) reproduce the main tables, LSTM, survival, SHAP and cost analysis above; the code for those three additional analyses is not included here yet.

## Repository structure

```
.
├── CONTRIBUTIONS.md
├── README.md
├── requirements.txt
├── data/                 # place the Kaggle CSV here (not included, see data/README.md)
├── src/notebooks/        # run in order 01 -> 06
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_lstm_model.ipynb
│   ├── 05_survival_analysis.ipynb
│   └── 06_model_interpretation.ipynb
├── results/              # saved metrics and predictions
└── docs/
    ├── Practicum_Final_Paper.pdf
    └── figures/
```

## How to run

```bash
git clone https://github.com/<your-username>/cricket-injury-prediction.git
cd cricket-injury-prediction
pip install -r requirements.txt
# download the dataset first (see data/README.md), then:
jupyter notebook src/notebooks/
```
All notebooks use fixed random seeds and project-relative paths; open them from inside the repository.

## Responsible use

This is a research exercise on a secondary dataset. It must not be used for diagnosis, employment decisions, player selection, or restricting participation. Player names appear in the public source data but are excluded from modelling, and results are reported in aggregate.

## Generative AI disclosure

Use of generative AI tools in this project is disclosed in the paper (see its disclosure section).
