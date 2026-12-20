"""Prediction logic of the app (no Streamlit imports, so it can be tested)."""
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


def load_assets():
    models = {k: joblib.load(ROOT / "models" / f"{k}_pipeline.joblib") for k in ("regression", "classification", "segmentation")}
    assets = json.loads((ROOT / "app" / "assets" / "app_assets.json").read_text())
    return models, assets


def state_distance_km(assets, customer_state, seller_state):
    """Rough distance between the centres of two states (used when the user does not know the distance)."""
    c, s = assets["state_centres"].get(customer_state), assets["state_centres"].get(seller_state)
    if c is None or s is None:
        return np.nan
    return float(haversine_km(c[0], c[1], s[0], s[1]))


def build_features(inp, assets):
    """Turn what a user can type into the 24 model inputs (same derivations as src.features.add_features)."""
    n_items = int(inp["n_items"])
    dist = inp.get("distance_km")
    if dist is None:
        dist = state_distance_km(assets, inp["customer_state"], inp["seller_state"])
    row = {
        "order_purchase_timestamp": pd.Timestamp(inp["purchase_ts"]),
        "order_estimated_delivery_date": pd.Timestamp(inp["promised_date"]),
        "customer_state": inp["customer_state"], "seller_state": inp["seller_state"],
        "main_category": inp["main_category"], "main_payment_type": inp["main_payment_type"],
        "n_items": n_items, "n_products": int(inp.get("n_products", n_items)), "n_sellers": 1,
        "price_sum": float(inp["price_sum"]), "freight_sum": float(inp["freight_sum"]),
        "weight_total_g": float(inp["weight_total_g"]), "volume_total_cm3": float(inp["volume_total_cm3"]),
        "dist_max_km": dist, "dist_mean_km": dist,
        "pay_total": float(inp["price_sum"]) + float(inp["freight_sum"]),
        "max_installments": int(inp["max_installments"]), "n_payments": int(inp.get("n_payments", 1)),
    }
    return add_features(pd.DataFrame([row]))[FEATURES]


def risk_level(score, assets):
    q = np.array(assets["risk_quantiles"])
    pct = float(np.searchsorted(q, score, side="right") - 1)
    pct = float(np.clip(pct, 0, 100))
    level = next(name for lo, name in RISK_BANDS if pct >= lo)
    return pct, level


def explain_classifier(models, X):
    """Per-feature contribution to the late-delivery log-odds (linear model: coefficient x standardised value)."""
    pipe = models["classification"]
    Xt = pipe.named_steps["pre"].transform(X)
    contrib = pd.Series(Xt.values[0] * pipe.named_steps["model"].coef_[0], index=Xt.columns)
    base = {c: next((f for f in CATEGORICAL_FEATURES if c.startswith(f + "_")), c) for c in contrib.index}
    out = contrib.groupby(base).sum().sort_values(key=abs, ascending=False)
    return out, float(pipe.named_steps["model"].intercept_[0])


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
