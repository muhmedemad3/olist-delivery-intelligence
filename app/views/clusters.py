import pandas as pd
import plotly.express as px
import streamlit as st

from app.common import PLOT, get_cluster_view, get_eda, get_catalog


def render():
    assets = st.session_state["assets"]
    names = {int(k): v["name"] for k, v in assets["segments"].items()}
    _, comp = get_catalog()
    st.title("Order segments (clustering)")
    st.caption("K-Means++ groups orders by distance, weight, price, freight share, promised time and number of items. "
               "The delivery outcome is not used to form the clusters; it only describes them afterwards.")
    eda = get_eda().copy()
    eda["segment"] = eda["segment"].map(names)
    prof = eda.groupby("segment").agg(share=("is_late", "size"), distance_km=("dist_mean_km", "median"), weight_g=("weight_total_g", "median"),
                                     price=("price_sum", "median"), items=("n_items", "mean"), promised_days=("estimated_days", "mean"),
                                     actual_days=("delivery_days", "mean"), late_rate=("is_late", "mean"))
    prof["share"] = prof["share"] / prof["share"].sum()
    st.subheader("Cluster profiles")
    fmt = {c: "{:,.1f}" for c in prof.columns}
    fmt.update({"share": "{:.0%}", "late_rate": "{:.1%}", "items": "{:.2f}"})
    st.dataframe(prof.style.format(fmt), width="stretch")
    for k, v in assets["segments"].items():
        st.markdown(f"- **{v['name']}**: {v['text']}")
    cv = get_cluster_view().copy()
    cv["segment"] = cv["cluster"].map(names)
    st.plotly_chart(px.scatter(cv, x="pc1", y="pc2", color="segment", opacity=.5,
                               title=f"Segments in two PCA dimensions ({comp['clustering']['pca_explained']:.0%} of the variance)",
                               labels={"pc1": "component 1", "pc2": "component 2"}, **PLOT), width="stretch")
    st.plotly_chart(px.bar(prof.reset_index(), x="segment", y="actual_days", color="segment", title="Mean delivery time by segment",
                           labels={"actual_days": "days", "segment": ""}, **PLOT).update_layout(showlegend=False), width="stretch")
    st.info("A new order is assigned to a segment by the saved K-Means model (see the prediction pages). Hierarchical clustering is compared on the "
            "model comparison page; it cannot assign new orders, so it is not deployed.")
