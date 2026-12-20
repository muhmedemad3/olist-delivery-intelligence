"""Train and save every candidate model that the app lets the user choose, plus the evidence the app displays.

Run once from the repository root (needs data/raw):

    python -m src.train_candidates

Writes
  models/candidates/<task>__<name>.joblib   one raw-features -> prediction Pipeline per candidate
  models/comparison.json                    CV / test metrics, timing and size of every candidate, clustering comparison
  app/assets/eval_predictions.parquet       out-of-sample (test) predictions of every candidate, for the threshold explorer
  app/assets/cluster_view.parquet           2-D PCA sample of the training orders with their K-Means segment
  app/assets/eda_sample.parquet             random sample of modelling orders for the dataset-exploration page

The hyper-parameters are the ones chosen in notebook 02 (selection on training data only).
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, calinski_harabasz_score, confusion_matrix,
                             davies_bouldin_score, f1_score, mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .features import TARGET_CLF, TARGET_REG
from .modeling import (CLUSTER_FEATURES, FEATURES, RANDOM_STATE, best_f1_threshold, fold_evaluate, make_pipeline,
                       make_segment_pipeline, prepare_raw_splits)

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "models" / "candidates"


def log_target(model):
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


REG_MODELS = {
    "Linear Regression": lambda: log_target(LinearRegression()),
    "Decision Tree": lambda: log_target(DecisionTreeRegressor(max_depth=8, min_samples_leaf=50, random_state=RANDOM_STATE)),
    "AdaBoost": lambda: log_target(AdaBoostRegressor(
        DecisionTreeRegressor(max_depth=6, min_samples_leaf=50, random_state=RANDOM_STATE),
        n_estimators=40, learning_rate=0.1, random_state=RANDOM_STATE)),
}
CLF_MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=100, class_weight="balanced",
                                                    random_state=RANDOM_STATE),
    "AdaBoost": lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=1, min_samples_leaf=100, random_state=RANDOM_STATE),
                                           n_estimators=60, learning_rate=1.0, random_state=RANDOM_STATE),
}


def slug(name):
    return name.lower().replace(" ", "_")


def timing_and_size(pipe, X, path):
    t = time.perf_counter(); pipe.predict(X); ms = (time.perf_counter() - t) * 1000
    return {"inference_ms_per_1000": ms / len(X) * 1000, "model_size_kb": path.stat().st_size / 1024}


def reg_scores(y, p):
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": mse ** 0.5, "R2": r2_score(y, p)}


def clf_scores(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": thr, "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "Specificity": tn / (tn + fp), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, proba), "PR-AUC": average_precision_score(y, proba),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def main():
    CAND.mkdir(parents=True, exist_ok=True)
    train, test, cutoff = prepare_raw_splits(ROOT / "data" / "raw")
    train = train.sort_values("order_purchase_timestamp").reset_index(drop=True)     # forward-chaining CV needs time order
    test = test.sort_values("order_purchase_timestamp").reset_index(drop=True)
    Xtr, Xte = train[FEATURES], test[FEATURES]
    yr_tr, yr_te, yc_tr, yc_te = train[TARGET_REG], test[TARGET_REG], train[TARGET_CLF], test[TARGET_CLF]
    folds = list(TimeSeriesSplit(n_splits=5, gap=2000).split(Xtr))
    recent = test.order_purchase_timestamp >= "2018-07-01"
    comp = {"regression": {}, "classification": {}, "random_state": RANDOM_STATE, "cv": "5-fold forward-chaining (TimeSeriesSplit, gap 2000)"}
    ev = pd.DataFrame({"order_id": test.order_id.values, "purchase_ts": test.order_purchase_timestamp.values,
                       "y_days": yr_te.values, "y_late": yc_te.values, "recent": recent.values})

    for name, mk in REG_MODELS.items():
        print("regression", name, flush=True)
        fe = fold_evaluate(make_pipeline(mk()), Xtr, yr_tr, folds, "reg")
        cv = [mean_absolute_error(yr_tr.iloc[f["va"]], f["pred"]) for f in fe]
        t = time.perf_counter(); pipe = make_pipeline(mk()).fit(Xtr, yr_tr); fit_s = time.perf_counter() - t
        path = CAND / f"regression__{slug(name)}.joblib"; joblib.dump(pipe, path)
        p = pipe.predict(Xte); ev[f"reg::{name}"] = p
        comp["regression"][name] = {"cv_MAE": float(np.mean(cv)), "cv_MAE_std": float(np.std(cv)), "fit_seconds": fit_s,
                                    "test": reg_scores(yr_te, p), **timing_and_size(pipe, Xte, path)}
    comp["regression"]["_selected"] = min((k for k in REG_MODELS), key=lambda k: comp["regression"][k]["cv_MAE"])

    for name, mk in CLF_MODELS.items():
        print("classification", name, flush=True)
        pipe0 = make_pipeline(mk())
        fe = fold_evaluate(pipe0, Xtr, yc_tr, folds, "clf")
        idx = np.concatenate([f["va"] for f in fe]); oof = np.concatenate([f["pred"] for f in fe])
        thr = best_f1_threshold(yc_tr.iloc[idx], oof)
        cv_pr = [average_precision_score(yc_tr.iloc[f["va"]], f["pred"]) for f in fe]
        t = time.perf_counter(); pipe = make_pipeline(mk()).fit(Xtr, yc_tr); fit_s = time.perf_counter() - t
        path = CAND / f"classification__{slug(name)}.joblib"; joblib.dump(pipe, path)
        proba = pipe.predict_proba(Xte)[:, 1]; ev[f"clf::{name}"] = proba
        q = np.quantile(proba[recent.values], np.linspace(0, 1, 101)).round(5).tolist()
        comp["classification"][name] = {"cv_PR_AUC": float(np.mean(cv_pr)), "cv_PR_AUC_std": float(np.std(cv_pr)), "fit_seconds": fit_s,
                                        "threshold_rule": "max F1 on out-of-fold training predictions", "test": clf_scores(yc_te, proba, thr),
                                        "risk_quantiles": q, **timing_and_size(pipe, Xte, path)}
    comp["classification"]["_selected"] = max((k for k in CLF_MODELS), key=lambda k: comp["classification"][k]["cv_PR_AUC"])

    # ---- clustering ------------------------------------------------------------------------------------------
    print("clustering", flush=True)
    seg = joblib.load(ROOT / "models" / "segmentation_pipeline.joblib")
    k = seg.named_steps["kmeans"].n_clusters
    Ztr = seg[:-1].transform(Xtr)
    rng = np.random.RandomState(RANDOM_STATE)
    sub = rng.choice(len(Ztr), 6000, replace=False); Zh = Ztr[sub]
    models = {"K-Means++": KMeans(k, init="k-means++", n_init=5, random_state=RANDOM_STATE).fit(Zh),
              "K-Means (random init)": KMeans(k, init="random", n_init=5, random_state=RANDOM_STATE).fit(Zh)}
    labels = {n: m.labels_ for n, m in models.items()}
    for link in ("ward", "average", "complete", "single"):
        labels[f"Hierarchical ({link})"] = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(Zh)
    comp["clustering"] = {"k": int(k), "sample": "6,000 training orders (same sample and features for every method)", "methods": {}}
    for n, lab in labels.items():
        sizes = np.bincount(lab, minlength=k) / len(lab)
        comp["clustering"]["methods"][n] = {
            "silhouette": float(silhouette_score(Zh, lab)), "davies_bouldin": float(davies_bouldin_score(Zh, lab)),
            "calinski_harabasz": float(calinski_harabasz_score(Zh, lab)), "largest_cluster_share": float(sizes.max()),
            "assigns_new_records": n.startswith("K-Means")}
    comp["clustering"]["deployed"] = "K-Means++"
    comp["clustering"]["features"] = CLUSTER_FEATURES
    pca = PCA(2, random_state=RANDOM_STATE).fit(Ztr)
    P = pca.transform(Ztr[sub])
    pd.DataFrame({"pc1": P[:, 0], "pc2": P[:, 1], "cluster": seg.predict(Xtr.iloc[sub])}).to_parquet(ROOT / "app" / "assets" / "cluster_view.parquet")
    comp["clustering"]["pca_explained"] = float(pca.explained_variance_ratio_.sum())

    # ---- sample for the exploration page -------------------------------------------------------------------
    cols = ["order_purchase_timestamp", "n_items", "price_sum", "freight_sum", "weight_total_g", "dist_mean_km", "estimated_days",
            "main_category", "customer_state", "seller_state", "main_payment_type", "max_installments", TARGET_REG, TARGET_CLF]
    allm = pd.concat([train, test])
    eda = allm.sample(20000, random_state=RANDOM_STATE)
    eda["segment"] = seg.predict(eda[FEATURES])
    eda[cols + ["segment"]].to_parquet(ROOT / "app" / "assets" / "eda_sample.parquet")

    ev.to_parquet(ROOT / "app" / "assets" / "eval_predictions.parquet")
    (ROOT / "models" / "comparison.json").write_text(json.dumps(comp, indent=1))

    # consistency with the deployed models
    for task, nm in (("regression", comp["regression"]["_selected"]), ("classification", comp["classification"]["_selected"])):
        dep = joblib.load(ROOT / "models" / f"{task}_pipeline.joblib")
        cand = joblib.load(CAND / f"{task}__{slug(nm)}.joblib")
        a, b = (dep.predict(Xte), cand.predict(Xte)) if task == "regression" else (dep.predict_proba(Xte)[:, 1], cand.predict_proba(Xte)[:, 1])
        print(task, "selected:", nm, "| identical to deployed model:", bool(np.allclose(a, b)))
    print("done")


if __name__ == "__main__":
    main()
