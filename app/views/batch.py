import io

import pandas as pd
import plotly.express as px
import streamlit as st

from app.common import PLOT, ROOT, get_models, selected_models
from src.predict import COLUMN_HELP, INPUT_COLUMNS, REQUIRED_COLUMNS, predict_batch

MAX_ROWS = 50000


def render():
    models, assets = get_models()
    reg, clf, clf_info, thr = selected_models()
    st.title("Batch prediction (CSV)")
    st.caption(f"Using: **{st.session_state['reg_name']}** (delivery time), **{st.session_state['clf_name']}** (late delivery, threshold {thr:.2f}), "
               "K-Means++ (order type). The saved preprocessing pipeline is applied automatically.")
    with st.expander("Which columns does the file need?", expanded=False):
        st.dataframe(pd.DataFrame({"column": INPUT_COLUMNS, "required": [c in REQUIRED_COLUMNS for c in INPUT_COLUMNS],
                                   "meaning": [COLUMN_HELP[c] for c in INPUT_COLUMNS]}), hide_index=True, width="stretch")
        st.markdown("Column order does not matter and extra columns are ignored. Empty optional values are filled with typical values; "
                    "unknown categories are handled; rows that cannot be predicted (invalid or missing dates, promise before purchase) "
                    "are reported with the reason and are not predicted.")
    c1, c2 = st.columns(2)
    c1.download_button("Download a valid sample file", (ROOT / "sample_data" / "sample_orders.csv").read_bytes(), "sample_orders.csv", "text/csv")
    c2.download_button("Download a messy test file (missing values, unknown categories, invalid rows)",
                       (ROOT / "sample_data" / "sample_orders_messy.csv").read_bytes(), "sample_orders_messy.csv", "text/csv")
    up = st.file_uploader("Upload a CSV file", type=["csv"])
    if up is None:
        st.info("Upload a file to start.")
        return
    try:
        raw = pd.read_csv(io.BytesIO(up.getvalue()), sep=None, engine="python")
    except Exception as e:                                         # noqa: BLE001 - any parse problem is a user-facing message
        st.error(f"The file could not be read as a CSV table ({type(e).__name__}). Check that it is a comma-separated text file with a header row.")
        return
    if raw.empty:
        st.error("The file has no rows.")
        return
    if len(raw) > MAX_ROWS:
        st.error(f"The file has {len(raw):,} rows; the limit is {MAX_ROWS:,}. Split the file.")
        return
    try:
        res, rep = predict_batch(raw, models, assets, reg, clf, clf_info["risk_quantiles"], thr)
    except ValueError as e:
        st.error(str(e))
        return
    a, b, c, d = st.columns(4)
    a.metric("Rows", rep["n_rows"]); b.metric("Predicted", rep["n_ok"]); c.metric("With warnings", rep["n_with_warnings"]); d.metric("Rejected", rep["n_rejected"])
    if rep["ignored_columns"]:
        st.info("Ignored columns: " + ", ".join(rep["ignored_columns"]))
    if rep["missing_optional_columns"]:
        st.info("Optional columns not in the file (typical values used): " + ", ".join(rep["missing_optional_columns"]))
    if rep["n_rejected"]:
        st.error(f"{rep['n_rejected']} row(s) could not be predicted. See the 'notes' column (row numbers refer to the file, header = row 1).")
    st.dataframe(res, hide_index=True, width="stretch")
    st.download_button("Download results (CSV)", res.to_csv(index=False).encode("utf-8"), "delivery_predictions.csv", "text/csv", type="primary")
    ok = res[res.status == "ok"]
    if len(ok):
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(ok, x="predicted_days", nbins=30, title="Predicted delivery time", labels={"predicted_days": "days"}, **PLOT), width="stretch")
        b.plotly_chart(px.pie(ok, names="late_label", title="Predicted outcome", **PLOT), width="stretch")
        st.plotly_chart(px.histogram(ok, x="segment", color="risk_level", barmode="group", title="Order types and risk levels", **PLOT), width="stretch")
