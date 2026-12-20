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


def _app():
    return AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180).run()


def _go(at, page):
    at.sidebar.radio[0].set_value(page).run()
    return at


def test_every_page_renders_without_error():
    at = _app()
    assert not at.exception
    for page in ["Overview", "Dataset exploration", "Predict one order", "Batch prediction (CSV)", "Model comparison", "Order segments"]:
        _go(at, page)
        assert not at.exception, page


def test_single_prediction_and_promise_validation():
    at = _go(_app(), "Predict one order")
    at.button[0].click().run()
    assert not at.exception and at.metric[0].label == "Predicted delivery time"
    at.date_input[1].set_value(dt.date(2018, 8, 1))
    at.button[0].click().run()
    assert not at.exception and any("after the purchase" in e.value for e in at.error)


def test_model_choice_changes_prediction():
    at = _go(_app(), "Predict one order")
    at.button[0].click().run()
    first = at.metric[0].value
    at.sidebar.selectbox[0].select("Linear Regression").run()
    at.button[0].click().run()
    assert not at.exception and at.metric[0].value != first


def test_batch_validation_handles_messy_file():
    import pandas as pd
    from src.predict import predict_batch
    models, assets = load_assets()
    raw = pd.read_csv(ROOT / "sample_data" / "sample_orders_messy.csv")      # reordered columns, missing, unknown, invalid, extreme
    res, rep = predict_batch(raw, models, assets)
    assert len(res) == len(raw) and rep["n_rejected"] == 2 and rep["n_ok"] == len(raw) - 2
    assert res.loc[res.status == "ok", "predicted_days"].between(0, 200).all()
    assert res.loc[res.status == "rejected", "predicted_days"].isna().all() and res.notes[res.status == "rejected"].str.len().gt(0).all()
    clean, rep2 = predict_batch(pd.read_csv(ROOT / "sample_data" / "sample_orders.csv"), models, assets)
    assert rep2["n_rejected"] == 0
    shuffled = pd.read_csv(ROOT / "sample_data" / "sample_orders.csv").sample(frac=1, axis=1, random_state=1)
    again, _ = predict_batch(shuffled, models, assets)
    assert np.allclose(clean.predicted_days, again.predicted_days)            # column order does not matter
    try:
        predict_batch(raw.drop(columns=["seller_state"]), models, assets)
        raise AssertionError("missing column not detected")
    except ValueError as e:
        assert "seller_state" in str(e)
