"""Shared modeling code: data preparation, sklearn Pipelines and evaluation helpers.

The Pipelines built here accept RAW order-level features (the same columns the Streamlit form
will collect) and contain every learned preprocessing step, so one `joblib.dump` is enough
to deploy a model.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder, RobustScaler,
                                   StandardScaler)

from .cleaning import TrainCleaner, select_modeling_base, time_split
from .data_loading import load_tables
from .features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_CLF, TARGET_REG,
                       add_features, add_targets)
from .integration import build_order_table

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RANDOM_STATE = 42


# ---------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------
def prepare_raw_splits(raw_dir):
    """Rebuild the UNCLEANED train / test split exactly as in notebook 01 (same rules, same cutoff).

    Cleaning (imputation, winsorising) is deliberately left to the Pipeline so that it is
    learned inside every cross-validation fold and shipped with the saved model.
    """
    tables = load_tables(Path(raw_dir))
    df = build_order_table(tables)
    base, _ = select_modeling_base(df)
    base = add_features(add_targets(base))
    train, test, cutoff = time_split(base, test_size=0.2)
    return train.reset_index(drop=True), test.reset_index(drop=True), cutoff


# ---------------------------------------------------------------------------------------
# preprocessing
# ---------------------------------------------------------------------------------------
class CleanerStep(BaseEstimator, TransformerMixin):
    """sklearn wrapper around TrainCleaner (median imputation + winsorising learned on fit data)."""

    def __init__(self, lower_q=0.005, upper_q=0.995):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        self.cleaner_ = TrainCleaner(lower_q=self.lower_q, upper_q=self.upper_q).fit(X)
        return self

    def transform(self, X):
        return self.cleaner_.transform(X)


def make_preprocessor(scaler="standard", clean=True, min_frequency=100, numeric=None, categorical=None,
                      q=(0.005, 0.995), pca=None):
    """Cleaner -> (scaler on numeric, one-hot on categorical) [-> PCA].

    scaler: 'standard' | 'minmax' | 'robust' | None.  numeric / categorical: feature subsets (default: all).
    q: winsorising quantiles of the cleaner, (0, 1) = no clipping.  pca: number of components or None.
    """
    numeric = list(NUMERIC_FEATURES if numeric is None else numeric)
    categorical = list(CATEGORICAL_FEATURES if categorical is None else categorical)
    scalers = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler(), None: "passthrough"}
    ct = ColumnTransformer(
        [
            ("num", scalers[scaler], numeric),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                  sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    steps = ([("clean", CleanerStep(q[0], q[1]))] if clean else []) + [("prep", ct)]
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=RANDOM_STATE)))
    return Pipeline(steps)


def make_pipeline(model, scaler="standard", clean=True):
    return Pipeline([("pre", make_preprocessor(scaler, clean)), ("model", model)])


# ---------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------
def reg_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


def clf_metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "PR-AUC": average_precision_score(y_true, proba),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "threshold": threshold,
    }


def best_f1_threshold(y_true, proba):
    """Threshold that maximises F1 on the given (validation / out-of-fold) predictions."""
    grid = np.linspace(0.02, 0.9, 89)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def topk_metrics(y_true, proba, share=0.10):
    """Operational view: flag the ``share`` riskiest orders; how many late orders do we catch?"""
    y_true = np.asarray(y_true)
    k = max(1, int(round(len(y_true) * share)))
    idx = np.argsort(-np.asarray(proba))[:k]
    caught = y_true[idx].sum()
    precision = caught / k
    return {"flagged": k, "precision@k": precision, "recall@k": caught / max(1, y_true.sum()),
            "lift": precision / y_true.mean()}


# ---------------------------------------------------------------------------------------
# clustering
# ---------------------------------------------------------------------------------------
# Order-level descriptors known at purchase time. The outcome (delivery days / late) is NOT used
# to form clusters; it is only used afterwards to describe them.
CLUSTER_FEATURES = ["dist_mean_km", "weight_total_g", "price_sum", "freight_ratio",
                    "estimated_days", "n_items"]


def make_segment_pipeline(n_clusters, init="k-means++", n_init=5, random_state=RANDOM_STATE):
    """Cleaner -> log1p -> standardise -> K-Means (everything learned on train only)."""
    sel = ColumnTransformer(
        [("num", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("scale", StandardScaler())]), CLUSTER_FEATURES)],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("clean", CleanerStep()),
        ("select", sel),
        ("kmeans", KMeans(n_clusters=n_clusters, init=init, n_init=n_init, random_state=random_state)),
    ])


# ---------------------------------------------------------------------------------------
# forward-chaining cross-validation helper
# ---------------------------------------------------------------------------------------
def fold_evaluate(pipe, X, y, folds, kind="reg", n_jobs=2):
    """Fit a clone of ``pipe`` on every (train, validation) fold.

    Returns a list of dicts: validation index, validation prediction, train prediction.
    ``kind='reg'`` -> predict(); ``kind='clf'`` -> predict_proba()[:, 1].
    """
    from joblib import Parallel, delayed
    from sklearn.base import clone

    def one(tr, va):
        p = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        f = p.predict if kind == "reg" else (lambda d: p.predict_proba(d)[:, 1])
        return {"va": va, "tr": tr, "pred": f(X.iloc[va]), "train_pred": f(X.iloc[tr])}

    return Parallel(n_jobs=n_jobs)(delayed(one)(tr, va) for tr, va in folds)
