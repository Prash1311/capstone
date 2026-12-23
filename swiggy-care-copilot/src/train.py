"""Part B: split, baselines, ensembles, CV, tuning, threshold cost, regularization,
importance, fairness and model versioning.

Usage:  python -m src.train
Prints every table and writes them to docs/_train_tables.md (pasted into docs/modelling_report.md).
Saves models/model_v1.pkl (best untuned baseline) and models/model_v2.pkl (tuned champion).
"""
import json
import warnings
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.segments import FINAL_K, MODEL_TABLE

RS = 42
warnings.filterwarnings("ignore", category=FutureWarning)
TARGET = "refund_requested"
DROP = ["order_id", "customer_id", TARGET, "distance_band", "segment", "is_high_value_order"]
COST_FP, COST_FN = 15, 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
TUNE_SCORING = "average_precision"
OUT = []


def say(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    OUT.append(text)


def table(df, index=False, title=None):
    if title:
        say(f"\n### {title}\n")
    say(df.to_markdown(index=index))


def model_matrix(df):
    """Feature matrix for modelling: numeric features + one-hot segment (fixed K levels)."""
    X = df.drop(columns=[c for c in DROP if c in df.columns]).copy()
    for s in range(FINAL_K):
        X[f"segment_{s}"] = (df["segment"] == s).astype(int)
    return X.astype(float)


def clean_params(d):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def metrics(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, prob)}


def cm_table(y, pred):
    cm = confusion_matrix(y, pred)
    return pd.DataFrame(cm, index=["actual 0 (no refund)", "actual 1 (refund)"],
                        columns=["pred 0", "pred 1"])


def main():
    df = pd.read_csv(MODEL_TABLE)
    X, y = model_matrix(df), df[TARGET]
    Xtr, Xte, ytr, yte, dtr, dte = train_test_split(X, y, df, test_size=0.2, random_state=RS, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    say(f"Features used ({X.shape[1]}): {', '.join(X.columns)}")

    # ---------------- split
    split = pd.DataFrame({"part": ["train", "test"], "rows": [len(ytr), len(yte)],
                          "class 0": [int((ytr == 0).sum()), int((yte == 0).sum())],
                          "class 1": [int((ytr == 1).sum()), int((yte == 1).sum())],
                          "refund rate %": [round(ytr.mean() * 100, 3), round(yte.mean() * 100, 3)]})
    table(split, title="Split class counts")

    # ---------------- baseline
    dummy = DummyClassifier(strategy="constant", constant=0).fit(Xtr, ytr)
    say(f"\nAlways-no-refund accuracy on test: {accuracy_score(yte, dummy.predict(Xte)):.4f}")

    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=RS))])
    rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1)
    xgb = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, eval_metric="logloss",
                        random_state=RS, n_jobs=2)
    models = {"Logistic regression": lr, "Random forest": rf, "XGBoost": xgb}
    rows, cvrows, probs = [], [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        probs[name] = p
        rows.append({"model": name, **{k: round(v, 4) for k, v in metrics(yte, p).items()}})
        sc = cross_val_score(m, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=1)
        train_auc = roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])
        cvrows.append({"model": name, "train ROC AUC": round(train_auc, 4), "CV mean ROC AUC": round(sc.mean(), 4),
                       "CV std": round(sc.std(), 4), "train - CV gap": round(train_auc - sc.mean(), 4)})
    table(cm_table(yte, (probs["Logistic regression"] >= 0.5).astype(int)), index=True,
          title="Logistic regression confusion matrix (test, threshold 0.5)")
    table(pd.DataFrame(rows), title="Untuned models: test metrics (threshold 0.5)")
    table(pd.DataFrame(cvrows), title="5-fold stratified CV on the training part (ROC AUC)")
    say(f"\nRandom forest OOB score (accuracy): {rf.oob_score_:.4f}")
    best_untuned = max(cvrows, key=lambda r: r["CV mean ROC AUC"])["model"]
    say(f"Best untuned baseline by CV ROC AUC: {best_untuned}")

    # ---------------- tuning
    grid = {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5]}
    gs = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1), grid,
                      scoring=TUNE_SCORING, cv=cv, n_jobs=1).fit(Xtr, ytr)
    dist = {"n_estimators": randint(100, 600), "max_depth": randint(2, 8),
            "learning_rate": uniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 10)}
    n_iter = 25
    rs_ = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", random_state=RS, n_jobs=2), dist,
                             n_iter=n_iter, scoring=TUNE_SCORING, cv=cv, random_state=RS, n_jobs=1).fit(Xtr, ytr)
    n_grid = int(np.prod([len(v) for v in grid.values()]))
    tuned = {"Tuned random forest (GridSearchCV)": gs, "Tuned XGBoost (RandomizedSearchCV)": rs_}
    trows = []
    for name, s in tuned.items():
        p = s.best_estimator_.predict_proba(Xte)[:, 1]
        probs[name] = p
        trows.append({"model": name, "combinations": n_grid if "forest" in name else n_iter,
                      "fits (x5 folds)": (n_grid if "forest" in name else n_iter) * 5,
                      f"CV {TUNE_SCORING}": round(s.best_score_, 4),
                      **{f"test {k}": round(v, 4) for k, v in metrics(yte, p).items()}})
    table(pd.DataFrame(trows), title="Tuning summary")
    say(f"\nRF best_params_: {clean_params(gs.best_params_)}")
    say(f"XGB best_params_: {clean_params(rs_.best_params_)}")
    champ_name = max(tuned, key=lambda n: tuned[n].best_score_)
    champ = tuned[champ_name].best_estimator_
    say(f"Champion (highest CV {TUNE_SCORING}, chosen without looking at test metrics): {champ_name}")

    # ---------------- threshold with cost
    p = probs[champ_name]
    thr_rows = []
    for t in THRESHOLDS:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        thr_rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                         "precision": round(precision_score(yte, pred, zero_division=0), 4),
                         "recall": round(recall_score(yte, pred), 4), "F1": round(f1_score(yte, pred), 4),
                         "cost INR": int(fp * COST_FP + fn * COST_FN)})
    thr_df = pd.DataFrame(thr_rows)
    table(thr_df, title=f"Champion threshold table (test set; FP = INR {COST_FP}, FN = INR {COST_FN})")
    best_thr = float(thr_df.loc[thr_df["cost INR"].idxmin(), "threshold"])
    say(f"Cheapest threshold: {best_thr}")

    # ---------------- L1 vs L2
    sc = StandardScaler().fit(Xtr)
    Xs = sc.transform(Xtr)
    l2 = LogisticRegression(penalty="l2", C=0.1, solver="liblinear", max_iter=5000, random_state=RS).fit(Xs, ytr)
    l1 = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=5000, random_state=RS).fit(Xs, ytr)
    coef = pd.DataFrame({"feature": X.columns, "L2 coef": l2.coef_[0].round(4), "L1 coef": l1.coef_[0].round(4)})
    say(f"\nL2 zero coefficients: {int((l2.coef_ == 0).sum())} of {X.shape[1]}; "
        f"L1 zero coefficients: {int((l1.coef_ == 0).sum())} of {X.shape[1]} (solver liblinear, C=0.1)")
    say(f"Test ROC AUC: L2 {roc_auc_score(yte, l2.predict_proba(sc.transform(Xte))[:, 1]):.4f}, "
        f"L1 {roc_auc_score(yte, l1.predict_proba(sc.transform(Xte))[:, 1]):.4f}")
    say("Features removed by L1: " + ", ".join(coef.loc[coef["L1 coef"] == 0, "feature"]))
    table(coef, title="L1 vs L2 coefficients")

    # ---------------- importance
    imp = pd.DataFrame({"feature": X.columns, "impurity importance": rf.feature_importances_})
    top = imp.sort_values("impurity importance", ascending=False).head(10).reset_index(drop=True)
    top["impurity importance"] = top["impurity importance"].round(4)
    table(top, title="Random forest (untuned, OOB) top-10 impurity importance")
    perm = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=RS, n_jobs=1)
    pi = pd.DataFrame({"feature": X.columns, "perm mean": perm.importances_mean, "perm std": perm.importances_std})
    pi = top[["feature"]].merge(pi, on="feature")
    pi["perm mean"], pi["perm std"] = pi["perm mean"].round(4), pi["perm std"].round(4)
    table(pi, title="Permutation importance on test (scoring=roc_auc, 10 repeats) for the same ten features")

    # ---------------- fairness
    pred = (p >= best_thr).astype(int)
    fr = []
    for g in ["Metro", "Tier-2"]:
        m = (dte[f"city_tier_{g}"] == 1).to_numpy()
        fr.append({"group": g, "test orders": int(m.sum()), "positives": int(yte[m].sum()),
                   "predicted risky %": round(pred[m].mean() * 100, 2),
                   "recall": round(recall_score(yte[m], pred[m]), 4),
                   "precision": round(precision_score(yte[m], pred[m], zero_division=0), 4)})
    fr_df = pd.DataFrame(fr)
    gaps = {c: round(float(abs(fr_df[c].iloc[0] - fr_df[c].iloc[1])), 4) for c in ["predicted risky %", "recall", "precision"]}
    table(fr_df, title=f"Fairness by city_tier (champion at threshold {best_thr})")
    say(f"Absolute gaps: {gaps}")

    # ---------------- versioning
    v1 = models[best_untuned]
    joblib.dump(v1, os.path.join("models", "model_v1.pkl"))
    joblib.dump(champ, os.path.join("models", "model_v2.pkl"))
    m1 = metrics(yte, probs[best_untuned])
    m2 = metrics(yte, p, 0.5)
    m2t = metrics(yte, p, best_thr)
    info = {"v1": {"name": best_untuned, "params": "defaults (see train.py)", **m1},
            "v2": {"name": champ_name, "params": clean_params(tuned[champ_name].best_params_), **m2,
                   "f1_at_threshold": m2t["f1"], "threshold": best_thr},
            "date": str(date.today())}
    with open(os.path.join("models", "train_summary.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    with open(os.path.join("docs", "_train_tables.md"), "w") as f:
        f.write("\n".join(OUT) + "\n")
    return info


if __name__ == "__main__":
    main()
