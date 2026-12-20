"""Load the nine Olist CSV files into a dict of DataFrames."""
from pathlib import Path

import pandas as pd

FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "translation": "product_category_name_translation.csv",
}

ORDER_DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

# ZIP prefixes must stay strings, otherwise leading zeros are lost ("01037" -> 1037).
ZIP_DTYPES = {
    "customer_zip_code_prefix": str,
    "seller_zip_code_prefix": str,
    "geolocation_zip_code_prefix": str,
}


def load_tables(raw_dir: str | Path = "data/raw") -> dict[str, pd.DataFrame]:
    """Read every CSV in ``raw_dir`` and return ``{name: DataFrame}``."""
    raw_dir = Path(raw_dir)
    tables = {}
    for name, fname in FILES.items():
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download the Olist dataset from Kaggle and put the "
                f"CSV files in {raw_dir}/ (see README)."
            )
        kwargs = {"encoding": "utf-8-sig", "dtype": ZIP_DTYPES}
        if name == "orders":
            kwargs["parse_dates"] = ORDER_DATE_COLS
        tables[name] = pd.read_csv(path, **kwargs)
    return tables
