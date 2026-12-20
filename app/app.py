"""E-commerce Delivery Intelligence System: Streamlit app.

Run from the repository root:   python -m streamlit run app/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app.common import get_catalog, get_models
from app.views import batch, clusters, explore, models_page, overview, predict_one

st.set_page_config(page_title="Delivery Intelligence", page_icon="📦", layout="wide")

try:
    models, assets = get_models()
    cands, comp = get_catalog()
except Exception as e:                                                       # noqa: BLE001
    st.error("The saved models could not be loaded. Run the notebooks (or `python -m src.train_candidates`) first. "
             f"Details: {type(e).__name__}: {e}")
    st.stop()
st.session_state["assets"], st.session_state["comp"] = assets, comp

PAGES = {"Overview": overview, "Dataset exploration": explore, "Predict one order": predict_one,
         "Batch prediction (CSV)": batch, "Model comparison": models_page, "Order segments": clusters}
st.sidebar.title("📦 Delivery Intelligence")
page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.subheader("Models")
reg_names, clf_names = list(cands["regression"]), list(cands["classification"])
st.session_state["reg_name"] = st.sidebar.selectbox("Delivery time (regression)", reg_names, index=reg_names.index(comp["regression"]["_selected"]),
                                                    format_func=lambda n: n + (" ✓ selected" if n == comp["regression"]["_selected"] else ""))
st.session_state["clf_name"] = st.sidebar.selectbox("Late delivery (classification)", clf_names, index=clf_names.index(comp["classification"]["_selected"]),
                                                    format_func=lambda n: n + (" ✓ selected" if n == comp["classification"]["_selected"] else ""))
default_thr = float(comp["classification"][st.session_state["clf_name"]]["test"]["threshold"])
st.session_state["threshold"] = st.sidebar.slider("Late-delivery threshold", 0.05, 0.95, default_thr, 0.01,
                                                  key=f"thr_{st.session_state['clf_name']}",
                                                  help="Default: the threshold chosen on validation data for this model.")
st.sidebar.caption("✓ = chosen by cross-validation on training data. Order type: K-Means++ with 4 clusters.")
PAGES[page].render()
