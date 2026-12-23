# Model registry

| version | file | training data file | model type | key hyperparameters | test ROC AUC | test F1 | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% stratified train split, random_state=42) | Logistic regression (StandardScaler + LogisticRegression) | C=1.0, penalty=l2, solver=lbfgs, max_iter=2000 | 0.7922 | 0.3429 (threshold 0.5) | 2026-12-15 |
| v2 (in use) | models/model_v2.pkl | data/processed/orders_model.csv (80% stratified train split, random_state=42) | Random forest, tuned with GridSearchCV (scoring=average_precision) | n_estimators=300, max_depth=4, max_features=0.5, min_samples_leaf=20 | 0.7893 | 0.3168 (threshold 0.5); 0.4176 at RISK_THRESHOLD 0.2 | 2026-12-15 |

Metrics are copied from `docs/modelling_report.md` (also stored in `models/train_summary.json`). Other artefacts: `models/segmenter.pkl` (scaler + K-Means, K=3).
