"""Small framework for the preprocessing experiments (E01-E05).

An experiment variant is a ``spec`` dict:
  numeric / categorical : feature subsets            scaler : 'standard' | 'minmax' | 'robust' | None
  q : winsorising quantiles (0, 1 = off)             pca : number of PCA components
  add : fn(df) -> df with extra columns              row_filter : fn(train_df) -> train_df (train rows only)
  y : regression target handling 'log' | 'raw' | 'clip99' | 'drop99'
Every variant is scored with forward-chaining CV on the training set and once on the test set.
The validation / test targets are never modified: metrics are always computed on the original target.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline

from .features import TARGET_CLF, TARGET_REG
from .modeling import make_preprocessor


def _pipe(model, spec):
    pre = make_preprocessor(scaler=spec.get("scaler", "standard"), numeric=spec.get("numeric"),
                            categorical=spec.get("categorical"), q=spec.get("q", (0.005, 0.995)),
                            pca=spec.get("pca"))
    return Pipeline([("pre", pre), ("model", clone(model))])


def fit_predict(kind, model, spec, tr, ev):
    """Fit on ``tr`` according to ``spec`` and return predictions for ``ev``."""
    if "add" in spec:
        tr, ev = spec["add"](tr), spec["add"](ev)
    if "row_filter" in spec:
        tr = spec["row_filter"](tr)
    pipe = _pipe(model, spec)
    if kind == "clf":
        pipe.fit(tr, tr[TARGET_CLF])
        return pipe.predict_proba(ev)[:, 1]
    y, mode = tr[TARGET_REG], spec.get("y", "log")
    inv = lambda v: v
    if mode == "log":
        y, inv = np.log1p(y), np.expm1
    elif mode == "clip99":
        y = y.clip(upper=y.quantile(0.99))
    elif mode == "drop99":
        keep = y <= y.quantile(0.99)
        tr, y = tr[keep], np.log1p(y[keep]); inv = np.expm1
    pipe.fit(tr, y)
    return inv(pipe.predict(ev))


def _score(kind, ev, pred):
    if kind == "reg":
        return mean_absolute_error(ev[TARGET_REG], pred)
    return average_precision_score(ev[TARGET_CLF], pred)


def evaluate(kind, model, spec, train, test, folds, n_jobs=2):
    cv = Parallel(n_jobs=n_jobs)(
        delayed(lambda a, b: _score(kind, train.iloc[b], fit_predict(kind, model, spec, train.iloc[a], train.iloc[b])))(a, b)
        for a, b in folds)
    pred = fit_predict(kind, model, spec, train, test)
    out = {"CV": float(np.mean(cv)), "test": float(_score(kind, test, pred))}
    if kind == "clf":
        out["test ROC-AUC"] = float(roc_auc_score(test[TARGET_CLF], pred))
    return out


def run_grid(kind, models, variants, train, test, folds):
    """Rows = variants, columns = (model, metric). Lower is better for 'reg' (MAE), higher for 'clf' (PR-AUC)."""
    rows = {}
    for vname, spec in variants.items():
        row = {}
        for mname, model in models.items():
            r = evaluate(kind, model, spec, train, test, folds)
            row[(mname, "CV")] = r["CV"]
            row[(mname, "test")] = r["test"]
            if kind == "clf":
                row[(mname, "test ROC-AUC")] = r["test ROC-AUC"]
        rows[vname] = row
    df = pd.DataFrame(rows).T
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df
