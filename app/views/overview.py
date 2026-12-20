import json

import streamlit as st

from app.common import ROOT, get_catalog


def render():
    card = json.loads((ROOT / "models" / "model_card.json").read_text())
    _, comp = get_catalog()
    st.title("📦 E-commerce Delivery Intelligence System")
    st.markdown(
        "A decision-support tool for an online marketplace. From the details of an order **at checkout** it estimates "
        "**how many days the delivery will take** (regression), **whether it will arrive after the promised date** "
        "(classification) and **which type of order it is** (clustering).")
    c1, c2, c3 = st.columns(3)
    c1.markdown("##### Who uses it\nOperations and customer-service teams: they can warn customers early, review risky orders "
                "and set more realistic delivery promises.")
    c2.markdown("##### Data\nOlist Brazilian e-commerce dataset (Kaggle): 99,441 orders, 2016-2018, nine linked tables. "
                "96,470 delivered orders are used. Check the dataset licence on Kaggle before reusing the data.")
    c3.markdown("##### Prediction time\nThe moment the order is placed. Only information known then is used; "
                "the actual delivery dates are used only to build the targets.")
    st.divider()
    reg, clf = comp["regression"], comp["classification"]
    a, b, c, d = st.columns(4)
    a.metric("Delivery-time error (MAE, test)", f"{reg[reg['_selected']]['test']['MAE']:.2f} days", help=f"Selected model: {reg['_selected']}")
    b.metric("Late-delivery ROC-AUC (test)", f"{clf[clf['_selected']]['test']['ROC-AUC']:.2f}", help=f"Selected model: {clf['_selected']}")
    c.metric("Order segments", comp["clustering"]["k"], help="K-Means++")
    d.metric("Orders used", f"{card['train_orders'] + card['test_orders']:,}")
    st.markdown("##### How the system works")
    st.markdown("`New data → input validation → saved preprocessing pipeline → trained model → prediction / analysis → results`")
    st.markdown(
        "- **Dataset exploration**: statistics and charts of the orders.\n"
        "- **Predict one order**: fill in the form, get the delivery time, the late-delivery result and the order type.\n"
        "- **Batch prediction**: upload a CSV, get a result for every row, download it.\n"
        "- **Model comparison**: all trained models side by side, with a decision-threshold explorer.\n"
        "- **Order segments**: the clusters and what characterises each.\n"
        "- Pick the model for each task in the sidebar. A short list of known limitations is at the bottom of the comparison page.")
    st.info(f"Training data: orders until {card['split_cutoff'][:10]}; test data: later orders (time-based split). "
            "Delivery promises changed a lot over time in this data, so the late-delivery model is only moderately accurate "
            "and should be retrained regularly (details in notebook 03).")
