"""Cleaning and the time-based split.

Two kinds of cleaning:
1. RULE-BASED (select_modeling_base): fixed business rules, safe to apply BEFORE the split.
2. DATA-DEPENDENT (TrainCleaner): medians and clipping limits are learned on the TRAIN set only
   and then applied to train and test, so nothing from the test set leaks into preprocessing.
"""
import numpy as np
import pandas as pd

# Columns with outliers / missing values handled by TrainCleaner
CLEAN_NUMERIC = [
    "price_sum", "freight_sum", "freight_ratio",
    "weight_total_g", "volume_total_cm3",
    "dist_max_km", "dist_mean_km", "pay_total",
]


def select_modeling_base(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep orders that have a real, observed delivery. Returns (base, report of removed rows)."""
    steps = []
    cur = df
    rules = [
        ("status is not 'delivered'", cur["order_status"] != "delivered"),
    ]
    mask_remove = rules[0][1]
    steps.append((rules[0][0], int(mask_remove.sum())))
    cur = cur[~mask_remove]

    mask_remove = cur["order_delivered_customer_date"].isna()
    steps.append(("delivered but no delivery date", int(mask_remove.sum())))
    cur = cur[~mask_remove]

    mask_remove = cur["n_items"].isna()
    steps.append(("no order items", int(mask_remove.sum())))
    cur = cur[~mask_remove]

    report = pd.DataFrame(steps, columns=["rule", "orders_removed"])
    report["orders_left"] = len(df) - report["orders_removed"].cumsum()
    return cur.copy(), report


def time_split(df: pd.DataFrame, test_size: float = 0.2, time_col: str = "order_purchase_timestamp"):
    """Chronological split: the last ``test_size`` share of orders (by purchase time) is the test set."""
    cutoff = df[time_col].quantile(1 - test_size)
    train = df[df[time_col] <= cutoff].copy()
    test = df[df[time_col] > cutoff].copy()
    return train, test, cutoff


class TrainCleaner:
    """Learn imputation values and clipping limits on train; apply to any split."""

    def __init__(self, columns=CLEAN_NUMERIC, lower_q=0.005, upper_q=0.995):
        self.columns = list(columns)
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, train: pd.DataFrame):
        t = self._prep(train)
        self.medians_ = t[self.columns].median()
        self.lower_ = t[self.columns].quantile(self.lower_q)
        self.upper_ = t[self.columns].quantile(self.upper_q)
        return self

    @staticmethod
    def _prep(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # zero weight is physically impossible -> treat as missing
        df.loc[df["weight_total_g"] == 0, "weight_total_g"] = np.nan
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._prep(df)
        for c in self.columns:
            df[c] = df[c].fillna(self.medians_[c]).clip(self.lower_[c], self.upper_[c])
        # non-numeric gaps
        for c in ["main_payment_type"]:
            if c in df:
                df[c] = df[c].fillna("not_defined")
        for c in ["max_installments", "n_payments"]:
            if c in df:
                df[c] = df[c].fillna(1)
        return df

    def limits_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"median (imputation)": self.medians_, f"p{self.lower_q*100:g} (lower clip)": self.lower_,
             f"p{self.upper_q*100:g} (upper clip)": self.upper_}
        ).round(2)
