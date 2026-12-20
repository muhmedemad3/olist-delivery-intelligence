"""Shared loading and helpers for the Streamlit app."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.predict import load_assets, load_catalog

PLOT = dict(template="plotly_white", color_discrete_sequence=["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#d69e2e"])
FRIENDLY = {"estimated_days": "promised delivery time", "customer_state": "customer region", "seller_state": "seller region",
            "main_category": "product category", "main_payment_type": "payment type", "same_state": "seller and customer in the same state",
            "dist_mean_km": "distance", "dist_max_km": "maximum distance", "purchase_month": "month of purchase",
            "purchase_dow": "day of week", "purchase_hour": "hour of purchase", "freight_sum": "freight", "price_sum": "items price",
            "n_items": "number of items", "n_products": "number of products", "n_sellers": "number of sellers",
            "weight_total_g": "weight", "volume_total_cm3": "volume", "freight_ratio": "freight share of price",
            "pay_total": "total paid", "max_installments": "installments", "n_payments": "number of payments",
            "is_weekend": "weekend purchase", "dist_missing": "distance unknown"}


@st.cache_resource(show_spinner="Loading saved models...")
def get_models():
    return load_assets()


@st.cache_resource(show_spinner="Loading candidate models...")
def get_catalog():
    return load_catalog()


@st.cache_data
def get_eda():
    return pd.read_parquet(ROOT / "app" / "assets" / "eda_sample.parquet")


@st.cache_data
def get_eval():
    return pd.read_parquet(ROOT / "app" / "assets" / "eval_predictions.parquet")


@st.cache_data
def get_cluster_view():
    return pd.read_parquet(ROOT / "app" / "assets" / "cluster_view.parquet")


def selected_models():
    """The models the user picked in the sidebar (default: the ones selected by cross-validation)."""
    cands, comp = get_catalog()
    return (cands["regression"][st.session_state["reg_name"]], cands["classification"][st.session_state["clf_name"]],
            comp["classification"][st.session_state["clf_name"]], st.session_state["threshold"])
