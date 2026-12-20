"""Merge the Olist tables into ONE ROW PER ORDER.

The one-to-many tables (items, payments, reviews) are aggregated to order level
*before* merging, otherwise orders with several items/payments would be duplicated.
"""
import numpy as np
import pandas as pd

# Rough bounding box of Brazil, used to drop wrong coordinates in the geolocation table.
BRAZIL_LAT = (-34.0, 6.0)
BRAZIL_LNG = (-74.0, -34.0)


def clean_geolocation(geo: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lng) per ZIP prefix: drop points outside Brazil, take the median."""
    inside = geo["geolocation_lat"].between(*BRAZIL_LAT) & geo["geolocation_lng"].between(*BRAZIL_LNG)
    zip_coords = (
        geo[inside]
        .groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
        .median()
    )
    zip_coords.columns = ["lat", "lng"]
    return zip_coords


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in km (vectorised)."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _translate_categories(products: pd.DataFrame, translation: pd.DataFrame) -> pd.DataFrame:
    products = products.merge(translation, on="product_category_name", how="left")
    # categories missing from the translation file keep their Portuguese name; no category -> "unknown"
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )
    products["product_volume_cm3"] = (
        products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
    )
    return products


def _aggregate_items(t: dict, zip_coords: pd.DataFrame) -> pd.DataFrame:
    """Items -> one row per order (size, weight, price, seller, distance)."""
    products = _translate_categories(t["products"], t["translation"])
    cust = t["orders"][["order_id", "customer_id"]].merge(
        t["customers"][["customer_id", "customer_zip_code_prefix"]], on="customer_id"
    )

    items = (
        t["items"]
        .merge(products[["product_id", "category", "product_weight_g", "product_volume_cm3"]], on="product_id", how="left")
        .merge(t["sellers"][["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id", how="left")
        .merge(cust[["order_id", "customer_zip_code_prefix"]], on="order_id", how="left")
    )
    items = items.merge(
        zip_coords.add_prefix("s_"), left_on="seller_zip_code_prefix", right_index=True, how="left"
    ).merge(
        zip_coords.add_prefix("c_"), left_on="customer_zip_code_prefix", right_index=True, how="left"
    )
    items["distance_km"] = haversine_km(items["s_lat"], items["s_lng"], items["c_lat"], items["c_lng"])

    # "primary" item = the most expensive one; it defines category / seller for the order
    primary = (
        items.sort_values(["order_id", "price"], ascending=[True, False])
        .groupby("order_id")
        .first()[["category", "seller_id", "seller_state", "seller_zip_code_prefix"]]
        .rename(columns={"category": "main_category", "seller_id": "main_seller_id"})
    )
    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_products=("product_id", "nunique"),
        n_sellers=("seller_id", "nunique"),
        price_sum=("price", "sum"),
        freight_sum=("freight_value", "sum"),
        weight_total_g=("product_weight_g", "sum"),
        volume_total_cm3=("product_volume_cm3", "sum"),
        # the farthest seller leg is what completes the order last
        dist_max_km=("distance_km", "max"),
        dist_mean_km=("distance_km", "mean"),
    )
    # sum() of all-NaN weights gives 0; those are really unknown
    all_nan_w = items.groupby("order_id")["product_weight_g"].apply(lambda s: s.isna().all())
    agg.loc[all_nan_w[all_nan_w].index, "weight_total_g"] = np.nan
    all_nan_v = items.groupby("order_id")["product_volume_cm3"].apply(lambda s: s.isna().all())
    agg.loc[all_nan_v[all_nan_v].index, "volume_total_cm3"] = np.nan
    return agg.join(primary)


def _aggregate_payments(payments: pd.DataFrame) -> pd.DataFrame:
    main_type = (
        payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
        .groupby("order_id")["payment_type"]
        .first()
        .rename("main_payment_type")
    )
    agg = payments.groupby("order_id").agg(
        pay_total=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
        n_payments=("payment_sequential", "count"),
    )
    return agg.join(main_type)


def _aggregate_reviews(reviews: pd.DataFrame) -> pd.Series:
    """Latest review score per order. Collected AFTER delivery -> EDA only, never a model input."""
    return (
        reviews.sort_values("review_answer_timestamp")
        .groupby("order_id")["review_score"]
        .last()
        .rename("review_score")
    )


def build_order_table(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a DataFrame with exactly one row per order in ``orders``."""
    zip_coords = clean_geolocation(t["geolocation"])

    df = (
        t["orders"]
        .merge(
            t["customers"][["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_state"]],
            on="customer_id",
            how="left",
        )
        .merge(_aggregate_items(t, zip_coords), left_on="order_id", right_index=True, how="left")
        .merge(_aggregate_payments(t["payments"]), left_on="order_id", right_index=True, how="left")
        .merge(_aggregate_reviews(t["reviews"]), left_on="order_id", right_index=True, how="left")
    )

    assert df["order_id"].is_unique, "merge duplicated orders"
    assert len(df) == len(t["orders"]), "merge changed the number of orders"
    return df
