"""Smoke tests for the Streamlit app and the prediction code (need only the files in models/ and app/assets/)."""
import datetime as dt
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.modeling import FEATURES
from src.predict import build_features, load_assets, predict_all

ROOT = Path(__file__).resolve().parents[1]
BASE = dict(purchase_ts=dt.datetime(2018, 8, 6, 10), promised_date=dt.datetime(2018, 8, 22, 23, 59), customer_state="RJ",
            seller_state="SP", main_category="bed_bath_table", main_payment_type="credit_card", n_items=2, price_sum=120.0,
            freight_sum=25.0, weight_total_g=1000.0, volume_total_cm3=6000.0, max_installments=3)


def test_features_have_all_model_inputs_and_correct_derivations():
    _, assets = load_assets()
    X = build_features(BASE, assets)
    assert list(X.columns) == FEATURES
    r = X.iloc[0]
    assert np.isclose(r.estimated_days, 16.58, atol=0.01) and r.same_state == 0 and r.is_weekend == 0
    assert np.isclose(r.freight_ratio, 25 / 120) and r.pay_total == 145 and r.purchase_dow == 0 and r.dist_missing == 0


def test_predictions_are_sane():
    models, assets = load_assets()
    out = predict_all(BASE, models, assets)
    assert 1 < out["predicted_days"] < 60 and 0 <= out["percentile"] <= 100 and out["level"] in {"Low", "Elevated", "High"}
    assert out["segment"]["name"] and len(out["contributions"]) > 0
    assert predict_all({**BASE, "distance_km": 20.0}, models, assets)["predicted_days"] < predict_all({**BASE, "distance_km": 2500.0}, models, assets)["predicted_days"]


def test_app_runs_and_rejects_promise_before_purchase():
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception and at.metric[0].label == "Predicted delivery time"
    at.date_input[1].set_value(dt.date(2018, 8, 1))
    at.button[0].click().run()
    assert not at.exception and any("after the purchase" in e.value for e in at.error)
