"""Feature engineering and targets.

PREDICTION TIME = the moment the customer places the order.
Only information available at that moment may be used as a model input.
The actual delivery date is used ONLY to build the targets.
"""
import numpy as np
import pandas as pd

# ---- targets ---------------------------------------------------------------------------
TARGET_REG = "delivery_days"   # regression: purchase -> delivered to customer, in days
TARGET_CLF = "is_late"         # classification: delivered after the estimated date (1 = late)

# ---- columns that exist only after the order is placed -> never model inputs -------------
LEAKAGE_COLUMNS = [
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_status",
    "review_score",
    "delivery_days",
    "is_late",
    "delay_days",
]

NUMERIC_FEATURES = [
    "n_items", "n_products", "n_sellers",
    "price_sum", "freight_sum", "freight_ratio",
    "weight_total_g", "volume_total_cm3",
    "dist_max_km", "dist_mean_km", "dist_missing",
    "pay_total", "max_installments", "n_payments",
    "estimated_days",
    "purchase_month", "purchase_dow", "purchase_hour",
    "is_weekend", "same_state",
]
CATEGORICAL_FEATURES = [
    "main_category", "customer_state", "seller_state", "main_payment_type",
]
ID_COLUMNS = ["order_id", "customer_id", "customer_unique_id", "main_seller_id"]


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Targets need the actual delivery date, so they exist only for delivered orders."""
    df = df.copy()
    seconds = (df["order_delivered_customer_date"] - df["order_purchase_timestamp"]).dt.total_seconds()
    df[TARGET_REG] = seconds / 86400
    # delay relative to the promised date, in days (negative = early).
    # Late = delivered AFTER the estimated delivery timestamp. The estimate is stored at 00:00,
    # so a delivery on the promised day itself counts as late; the notebook reports how many
    # orders that affects (calendar-day variant) as a sensitivity check.
    delay = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400
    df["delay_days"] = delay
    df[TARGET_CLF] = (delay > 0).astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Order-level features that are all known when the order is placed."""
    df = df.copy()
    ts = df["order_purchase_timestamp"]
    df["purchase_month"] = ts.dt.month
    df["purchase_dow"] = ts.dt.dayofweek          # 0 = Monday
    df["purchase_hour"] = ts.dt.hour
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    # the promise shown to the customer at checkout
    df["estimated_days"] = (df["order_estimated_delivery_date"] - ts).dt.total_seconds() / 86400
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["freight_ratio"] = df["freight_sum"] / df["price_sum"].replace(0, np.nan)
    df["dist_missing"] = df["dist_max_km"].isna().astype(int)
    return df
