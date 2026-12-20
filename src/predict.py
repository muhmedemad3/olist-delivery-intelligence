"""Prediction logic of the app (no Streamlit imports, so it can be tested).

Workflow:  new data -> validation -> feature derivation -> saved Pipeline (cleaning + scaling + encoding + model) -> results.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import CATEGORICAL_FEATURES, add_features
from .integration import haversine_km
from .modeling import FEATURES

ROOT = Path(__file__).resolve().parents[1]
RISK_BANDS = [(90, "High"), (70, "Elevated"), (0, "Low")]      # percentile among recent (Jul-Aug 2018) orders

# What a user can type / upload (one row = one order). The 24 model inputs are derived from these.
REQUIRED_COLUMNS = ["purchase_ts", "promised_date", "customer_state", "seller_state", "main_category", "main_payment_type"]
OPTIONAL_NUMERIC = ["n_items", "price_sum", "freight_sum", "weight_total_g", "volume_total_cm3", "max_installments", "distance_km"]
INPUT_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_NUMERIC
COLUMN_HELP = {
    "purchase_ts": "date and time of the purchase, e.g. 2018-08-06 10:00",
    "promised_date": "delivery date promised at checkout, e.g. 2018-08-22",
    "customer_state": "2-letter Brazilian state of the customer, e.g. RJ",
    "seller_state": "2-letter Brazilian state of the seller, e.g. SP",
    "main_category": "product category (English name), e.g. bed_bath_table",
    "main_payment_type": "credit_card, boleto, debit_card or voucher",
    "n_items": "number of items (default 1)",
    "price_sum": "items price in R$ (may be empty)",
    "freight_sum": "freight in R$ (may be empty)",
    "weight_total_g": "total weight in grams (may be empty)",
    "volume_total_cm3": "total package volume in cm3 (may be empty)",
    "max_installments": "number of installments (default 1)",
    "distance_km": "seller-customer distance in km (may be empty: estimated from the state centres)",
}
# values far outside these ranges are kept but flagged (the model winsorises them with limits learned on training data)
PLAUSIBLE = {"n_items": (1, 30), "price_sum": (0.5, 20000), "freight_sum": (0, 1500), "weight_total_g": (1, 100000),
             "volume_total_cm3": (1, 300000), "max_installments": (1, 24), "distance_km": (0, 5000)}
TRAIN_PERIOD = (pd.Timestamp("2016-09-01"), pd.Timestamp("2018-09-30"))


# ---------------------------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------------------------
def load_assets():
    """Deployed models (the ones selected in notebook 02) and the small lookup file."""
    models = {k: joblib.load(ROOT / "models" / f"{k}_pipeline.joblib") for k in ("regression", "classification", "segmentation")}
    assets = json.loads((ROOT / "app" / "assets" / "app_assets.json").read_text())
    return models, assets


def load_catalog():
    """All saved candidate models and their evaluation results (models/candidates, models/comparison.json)."""
    comp = json.loads((ROOT / "models" / "comparison.json").read_text())
    cands = {"regression": {}, "classification": {}}
    for task in cands:
        for name in comp[task]:
            if not name.startswith("_"):
                cands[task][name] = joblib.load(ROOT / "models" / "candidates" / f"{task}__{name.lower().replace(' ', '_')}.joblib")
    return cands, comp


# ---------------------------------------------------------------------------------------------------------------
# geography
# ---------------------------------------------------------------------------------------------------------------
def state_distance_km(assets, customer_state, seller_state):
    """Rough distance between the centres of two states (used when the user does not know the distance)."""
    c, s = assets["state_centres"].get(customer_state), assets["state_centres"].get(seller_state)
    if c is None or s is None:
        return np.nan
    return float(haversine_km(c[0], c[1], s[0], s[1]))


def _state_distances(assets, cust, sell):
    centres = assets["state_centres"]
    lat = lambda s, i: s.map(lambda x: centres.get(x, [np.nan, np.nan])[i]).astype(float)
    return haversine_km(lat(cust, 0).values, lat(cust, 1).values, lat(sell, 0).values, lat(sell, 1).values)


# ---------------------------------------------------------------------------------------------------------------
# validation of user input (manual or CSV)
# ---------------------------------------------------------------------------------------------------------------
def normalise_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def validate_batch(raw, assets):
    """Check a table of orders. Returns (frame, report):

    frame   one row per input row, with a typed copy of the input columns, a ``status`` ('ok' or 'rejected') and ``notes``.
            Rows are never dropped, so the output can be matched with the input row by row.
    report  dict with table-level problems (missing columns, ignored extra columns, counts).
    Reordered columns are fine (columns are matched by name). Missing optional values are allowed.
    """
    df = normalise_columns(raw)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing) +
                         ". Required columns: " + ", ".join(REQUIRED_COLUMNS) + ".")
    extra = [c for c in df.columns if c not in INPUT_COLUMNS]
    out = pd.DataFrame(index=df.index)
    notes = pd.Series([[] for _ in range(len(df))], index=df.index)
    reject = pd.Series([[] for _ in range(len(df))], index=df.index)

    def add(mask, text, target):
        for i in df.index[mask.values]:
            target.at[i].append(text)

    out["purchase_ts"] = pd.to_datetime(df["purchase_ts"], errors="coerce")
    out["promised_date"] = pd.to_datetime(df["promised_date"], errors="coerce")
    add(out.purchase_ts.isna(), "purchase date missing or not a valid date", reject)
    add(out.promised_date.isna(), "promised date missing or not a valid date", reject)
    # a date without a time means the end of that day for the promise (as in the app form)
    date_only = df["promised_date"].astype(str).str.len().le(10)
    out.loc[date_only & out.promised_date.notna(), "promised_date"] += pd.Timedelta(hours=23, minutes=59)
    add((out.promised_date <= out.purchase_ts), "promised date is not after the purchase date", reject)
    add(out.purchase_ts.notna() & ((out.purchase_ts < TRAIN_PERIOD[0]) | (out.purchase_ts > TRAIN_PERIOD[1] + pd.Timedelta(days=1))),
        "purchase date outside the training period (Sep 2016 - Aug 2018): seasonal patterns may not apply", notes)

    for col in ("customer_state", "seller_state"):
        s = df[col].astype(str).str.strip().str.upper().where(df[col].notna(), "")
        out[col] = s
        known = assets["customer_states"] if col == "customer_state" else assets["seller_states"]
        add(s.eq(""), f"{col} missing (distance and region effects unknown)", notes)
        add(s.ne("") & ~s.isin(known), f"{col} not seen in training: treated as an unknown region", notes)
    for col, known in (("main_category", assets["categories"]), ("main_payment_type", assets["payment_types"])):
        s = df[col].astype(str).str.strip().str.lower().where(df[col].notna(), "")
        out[col] = s.where(s.ne(""), "unknown")
        add(s.eq(""), f"{col} missing", notes)
        add(s.ne("") & ~s.isin(known), f"{col} value not seen in training: treated as an unknown category", notes)

    for col in OPTIONAL_NUMERIC:
        if col in df.columns:
            num = pd.to_numeric(df[col], errors="coerce")
            bad_text = df[col].notna() & num.isna() & df[col].astype(str).str.strip().ne("")
            add(bad_text, f"{col} is not a number: treated as missing", notes)
            _, hi = PLAUSIBLE[col]
            invalid = num.notna() & ((num < 0) | ((col in ("n_items", "max_installments")) & (num < 1)))
            add(invalid, f"{col} has an impossible value: treated as missing", notes)
            num = num.mask(invalid)
            add(num.notna() & (num > hi), f"{col} is extreme (above {hi:g}): clipped by the model's learned limits", notes)
        else:
            num = pd.Series(np.nan, index=df.index)
        out[col] = num
    out["n_items"] = out["n_items"].fillna(1).round().astype(int)
    out["max_installments"] = out["max_installments"].fillna(1).round().astype(int)
    for col in ("price_sum", "freight_sum", "weight_total_g", "volume_total_cm3"):
        add(out[col].isna(), f"{col} missing: filled with the typical training value", notes)

    ok = reject.map(len).eq(0)
    out["status"] = np.where(ok, "ok", "rejected")
    out["notes"] = [" | ".join(r + n) for r, n in zip(reject, notes)]
    report = {"n_rows": len(df), "n_ok": int(ok.sum()), "n_rejected": int((~ok).sum()),
              "n_with_warnings": int((ok & notes.map(len).gt(0)).sum()), "ignored_columns": extra,
              "missing_optional_columns": [c for c in OPTIONAL_NUMERIC if c not in df.columns]}
    return out, report


# ---------------------------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------------------------
def build_features_df(v, assets):
    """Turn validated order rows into the 24 model inputs (same derivations as src.features.add_features)."""
    dist = v["distance_km"].copy()
    est = pd.Series(_state_distances(assets, v["customer_state"], v["seller_state"]), index=v.index)
    dist = dist.fillna(est)
    d = pd.DataFrame({
        "order_purchase_timestamp": v["purchase_ts"], "order_estimated_delivery_date": v["promised_date"],
        "customer_state": v["customer_state"], "seller_state": v["seller_state"],
        "main_category": v["main_category"], "main_payment_type": v["main_payment_type"],
        "n_items": v["n_items"], "n_products": v["n_items"], "n_sellers": 1,
        "price_sum": v["price_sum"], "freight_sum": v["freight_sum"],
        "weight_total_g": v["weight_total_g"], "volume_total_cm3": v["volume_total_cm3"],
        "dist_max_km": dist, "dist_mean_km": dist,
        "pay_total": v["price_sum"] + v["freight_sum"], "max_installments": v["max_installments"], "n_payments": 1,
    })
    return add_features(d)[FEATURES]


def build_features(inp, assets):
    """Single-order version (dict of what the form collects)."""
    row = {k: inp.get(k) for k in INPUT_COLUMNS}
    row["purchase_ts"], row["promised_date"] = inp["purchase_ts"], inp["promised_date"]
    row["distance_km"] = inp.get("distance_km")
    v = pd.DataFrame([row])
    v["purchase_ts"] = pd.to_datetime(v["purchase_ts"]); v["promised_date"] = pd.to_datetime(v["promised_date"])
    for c in OPTIONAL_NUMERIC:
        v[c] = pd.to_numeric(v[c], errors="coerce")
    v["n_items"] = v["n_items"].fillna(1).astype(int); v["max_installments"] = v["max_installments"].fillna(1).astype(int)
    return build_features_df(v, assets)


# ---------------------------------------------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------------------------------------------
def risk_level(score, assets_or_quantiles):
    q = np.array(assets_or_quantiles["risk_quantiles"] if isinstance(assets_or_quantiles, dict) else assets_or_quantiles)
    pct = np.clip(np.searchsorted(q, np.atleast_1d(score), side="right") - 1, 0, 100).astype(float)
    level = np.select([pct >= 90, pct >= 70], ["High", "Elevated"], "Low")
    return (float(pct[0]), str(level[0])) if np.ndim(score) == 0 else (pct, level)


def explain_classifier(models, X):
    """Per-feature contribution to the late-delivery log-odds (only for the linear model: coefficient x standardised value)."""
    pipe = models["classification"]
    Xt = pipe.named_steps["pre"].transform(X)
    contrib = pd.Series(Xt.values[0] * pipe.named_steps["model"].coef_[0], index=Xt.columns)
    base = {c: next((f for f in CATEGORICAL_FEATURES if c.startswith(f + "_")), c) for c in contrib.index}
    out = contrib.groupby(base).sum().sort_values(key=abs, ascending=False)
    return out, float(pipe.named_steps["model"].intercept_[0])


def predict_frame(X, reg, clf, seg, quantiles, threshold):
    """Vectorised prediction of the three tasks for a table of model inputs."""
    score = clf.predict_proba(X)[:, 1]
    pct, level = risk_level(score, quantiles)
    return pd.DataFrame({
        "predicted_days": reg.predict(X), "promised_days": X["estimated_days"].values,
        "late_probability": score, "late_label": np.where(score >= threshold, "Late", "On time"),
        "risk_percentile": pct, "risk_level": level, "segment_id": seg.predict(X)}, index=X.index)


def predict_batch(raw, models, assets, reg=None, clf=None, quantiles=None, threshold=None):
    """CSV-style table -> validation -> predictions. Returns (results, report). Results keep every input row."""
    v, report = validate_batch(raw, assets)
    reg = reg or models["regression"]; clf = clf or models["classification"]
    quantiles = quantiles or assets["risk_quantiles"]
    threshold = 0.54 if threshold is None else threshold
    res = pd.DataFrame(index=v.index)
    res["row"] = np.arange(2, len(v) + 2)          # row number in the CSV file (row 1 = header)
    res["status"] = v["status"]; res["notes"] = v["notes"]
    ok = v.status.eq("ok")
    cols = ["predicted_days", "predicted_arrival", "promised_days", "late_probability", "late_label", "risk_percentile", "risk_level", "segment"]
    for c in cols:
        res[c] = np.nan if c not in ("predicted_arrival", "late_label", "risk_level", "segment") else None
    if ok.any():
        X = build_features_df(v[ok], assets)
        p = predict_frame(X, reg, clf, models["segmentation"], quantiles, threshold)
        res.loc[ok, "predicted_days"] = p.predicted_days.round(2)
        res.loc[ok, "predicted_arrival"] = (v.loc[ok, "purchase_ts"] + pd.to_timedelta(p.predicted_days, unit="D")).dt.strftime("%Y-%m-%d")
        res.loc[ok, "promised_days"] = p.promised_days.round(2)
        res.loc[ok, "late_probability"] = p.late_probability.round(4)
        res.loc[ok, "late_label"] = p.late_label; res.loc[ok, "risk_percentile"] = p.risk_percentile; res.loc[ok, "risk_level"] = p.risk_level
        res.loc[ok, "segment"] = p.segment_id.map(lambda s: assets["segments"][str(int(s))]["name"])
    return res[["row", "status", "notes"] + cols], report


def predict_all(inp, models, assets):
    X = build_features(inp, assets)
    days = float(models["regression"].predict(X)[0])
    score = float(models["classification"].predict_proba(X)[0, 1])
    pct, level = risk_level(score, assets)
    seg = int(models["segmentation"].predict(X)[0])
    contrib, intercept = explain_classifier(models, X)
    promised = float(X["estimated_days"].iloc[0])
    return {"features": X, "predicted_days": days, "promised_days": promised, "score": score, "percentile": pct,
            "level": level, "segment": assets["segments"][str(seg)], "contributions": contrib, "intercept": intercept,
            "distance_km": float(X["dist_mean_km"].iloc[0])}
