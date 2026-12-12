"""Train, audit, compare and score an offline churn model."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
CANDIDATE_NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
                     "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
                     "usage_change_pct", "usage_3m_avg_gb"]


def feature_frames(frame):
    work = frame.copy()
    work["tickets_90d"] = work.tickets_90d.fillna(0)
    work["high_priority_tickets"] = work.high_priority_tickets.fillna(0)
    X = pd.get_dummies(work[CANDIDATE_NUMERIC + ["line", "contract"]],
                       columns=["line", "contract"], drop_first=True).astype(float)
    y = work.churned.astype(int)
    return X, y


def make_pipeline(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()), ("model", model)])


def make_logistic(class_weight=None):
    return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight=class_weight)


def save_split_and_leakage(frame, X, y, Xtrain, Xtest, ytrain, ytest):
    baseline = {"train_rows": len(Xtrain), "test_rows": len(Xtest), "train_churners": int(ytrain.sum()),
                "test_churners": int(ytest.sum()), "lazy_accuracy": float((ytest == 0).mean()), "lazy_recall": 0.0}

    scan_data = frame.copy()
    scan_data["tickets_90d"] = scan_data.tickets_90d.fillna(0)
    scan_data["high_priority_tickets"] = scan_data.high_priority_tickets.fillna(0)
    scan_data["cancellation_reason"] = scan_data.cancellation_reason.fillna("").ne("").astype(int)
    scan_data["avg_resolution_hours"] = scan_data.avg_resolution_hours.fillna(scan_data.avg_resolution_hours.median())
    y_all = scan_data.churned.astype(int)
    leaks = ["retention_offer_declined", "cancellation_reason"]
    candidates = CANDIDATE_NUMERIC + leaks
    rows = []
    for feature in candidates:
        auc = roc_auc_score(y_all, scan_data[feature])
        auc = max(auc, 1 - auc)
        rows.append({"feature": feature, "single_feature_auc": auc, "flagged": bool(auc >= .90)})
    pd.DataFrame(rows).to_csv(OUT / "leakage_scan.csv", index=False)

    rows = []
    for variant in ["clean", "with_leaks"]:
        if variant == "clean":
            x_source = X
        else:
            x_source = X.join(scan_data[leaks].astype(float))
        xtr, xte = x_source.iloc[Xtrain.index], x_source.iloc[Xtest.index]
        model = make_pipeline(make_logistic())
        model.fit(xtr, ytrain)
        auc = roc_auc_score(ytest, model.predict_proba(xte)[:, 1])
        coef = np.abs(model.named_steps["model"].coef_[0])
        rows.append({"variant": variant, "test_auc": auc,
                     "largest_abs_coefficient": coef.max(),
                     "median_abs_other_coefficients": np.median(np.delete(coef, coef.argmax()))})
    pd.DataFrame(rows).to_csv(OUT / "leakage_model_comparison.csv", index=False)
    json.dump(baseline, open(OUT / "split_and_baseline.json", "w"), indent=2)


def compare_models(Xtrain, ytrain):
    models = [("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]
    models += [("knn_k%d" % k, KNeighborsClassifier(n_neighbors=k)) for k in [3, 5, 7, 9, 11]]
    models += [("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1))]
    models += [("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)),
               ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)),
               ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=RANDOM_STATE))]
    models += [("rf_%d" % n, RandomForestClassifier(n_estimators=n, random_state=RANDOM_STATE)) for n in [10, 20, 50, 100]]
    models += [("gb_lr%s" % rate, GradientBoostingClassifier(learning_rate=rate, max_depth=3,
                                                             n_estimators=100, random_state=RANDOM_STATE))
               for rate in [.1, .5]]
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in models:
        pipe = make_pipeline(model)
        result = cross_validate(pipe, Xtrain, ytrain, cv=cv,
                                scoring={"f1": "f1", "auc": "roc_auc", "accuracy": "accuracy"},
                                return_train_score=True, n_jobs=1)
        auc_mean, auc_std = result["test_auc"].mean(), result["test_auc"].std(ddof=1)
        rows.append({"model": name, "cv_f1_mean": result["test_f1"].mean(),
                     "cv_f1_std": result["test_f1"].std(ddof=1), "cv_auc_mean": auc_mean,
                     "cv_auc_std": auc_std, "cv_auc_low": auc_mean - 2 * auc_std,
                     "cv_auc_high": auc_mean + 2 * auc_std,
                     "cv_accuracy_mean": result["test_accuracy"].mean(),
                     "train_accuracy_mean": result["train_accuracy"].mean(),
                     "fit_seconds_mean": result["fit_time"].mean()})
    pd.DataFrame(rows).to_csv(OUT / "model_comparison.csv", index=False)


def compare_imbalance(Xtrain, Xtest, ytrain, ytest):
    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    xt = prep.fit_transform(Xtrain)
    xv = prep.transform(Xtest)
    rows = []
    for name, weight, use_smote in [("none", None, False), ("class_weight_balanced", "balanced", False), ("smote", None, True)]:
        train_x, train_y = xt, ytrain.to_numpy()
        if use_smote:
            train_x, train_y = SMOTE(random_state=RANDOM_STATE).fit_resample(train_x, train_y)
        if use_smote:
            baseline = json.load(open(OUT / "split_and_baseline.json"))
            baseline["smote_train_rows"] = int(len(train_y))
            baseline["smote_train_churners"] = int(train_y.sum())
            json.dump(baseline, open(OUT / "split_and_baseline.json", "w"), indent=2)
        model = make_logistic(weight).fit(train_x, train_y)
        prob = model.predict_proba(xv)[:, 1]
        pred = (prob >= .5).astype(int)
        rows.append({"strategy": name, "accuracy": accuracy_score(ytest, pred),
                     "precision": precision_score(ytest, pred, zero_division=0),
                     "recall": recall_score(ytest, pred), "f1": f1_score(ytest, pred),
                     "roc_auc": roc_auc_score(ytest, prob)})
    pd.DataFrame(rows).to_csv(OUT / "imbalance_comparison.csv", index=False)


def fit_and_score(X, y, Xtrain, Xtest, ytrain, ytest, features):
    pipe = make_pipeline(make_logistic()).fit(Xtrain, ytrain)
    probabilities = pipe.predict_proba(Xtest)[:, 1]
    rows = []
    thresholds = np.round(np.arange(.10, .701, .05), 2)
    for threshold in thresholds:
        pred = probabilities >= threshold
        tp = int(((pred == 1) & (ytest.to_numpy() == 1)).sum())
        fp = int(((pred == 1) & (ytest.to_numpy() == 0)).sum())
        fn = int(((pred == 0) & (ytest.to_numpy() == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * p * r / (p + r) if p + r else 0
        net = tp * .35 * 4800 - (tp + fp) * 500
        rows.append({"threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
                     "precision": p, "recall": r, "f1": f1, "net_value_inr": net})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "threshold_table.csv", index=False)
    best_net = table.loc[table.net_value_inr.idxmax()]
    best_f1 = table.loc[table.f1.idxmax()]
    with open(OUT / "chosen_threshold.json", "w") as f:
        json.dump({"threshold": float(best_net.threshold), "net_value_inr": float(best_net.net_value_inr),
                   "f1_optimal_threshold": float(best_f1.threshold),
                   "net_value_at_f1_optimal_inr": float(best_f1.net_value_inr)}, f, indent=2)
    doubled = table.copy()
    doubled["net_value_inr"] = doubled.tp * .35 * 4800 - (doubled.tp + doubled.fp) * 1000
    doubled.to_csv(OUT / "threshold_cost_sensitivity.csv", index=False)

    coef = pipe.named_steps["model"].coef_[0]
    pd.DataFrame({"feature": features, "coefficient": coef}).to_csv(OUT / "lr_coefficients.csv", index=False)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(make_pipeline(make_logistic()), X, y, cv=cv, method="predict_proba")[:, 1]
    threshold = float(best_net.threshold)
    bands = np.where(oof >= threshold, "High", np.where(oof >= threshold / 2, "Medium", "Low"))
    scores = pd.DataFrame({"subscriber_id": pd.read_csv("outputs/subscriber_features.csv").subscriber_id,
                           "churn_probability": np.round(oof, 4), "risk_band": bands})
    scores.to_csv(OUT / "churn_scores.csv", index=False)
    summary = {"oof_roc_auc": float(roc_auc_score(y, oof)), "threshold": threshold,
               "rows_per_band": scores.risk_band.value_counts().reindex(["High", "Medium", "Low"], fill_value=0).to_dict(),
               "churn_rate_per_band": {band: float(y[bands == band].mean()) for band in ["High", "Medium", "Low"]}}
    json.dump(summary, open(OUT / "churn_scores_summary.json", "w"), indent=2)


def main():
    frame = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=True)
    X, y = feature_frames(frame)
    Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=.2, random_state=RANDOM_STATE, stratify=y)
    save_split_and_leakage(frame, X, y, Xtrain, Xtest, ytrain, ytest)
    compare_models(Xtrain, ytrain)
    compare_imbalance(Xtrain, Xtest, ytrain, ytest)
    fit_and_score(X, y, Xtrain, Xtest, ytrain, ytest, list(X.columns))
    print("Fitted churn models for %s subscribers" % len(X))


if __name__ == "__main__":
    main()
