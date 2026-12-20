import pandas as pd
import plotly.express as px
import streamlit as st

from app.common import PLOT, get_eda


def render():
    st.title("Dataset exploration")
    df = get_eda().copy()
    seg_names = {int(k): v["name"] for k, v in st.session_state["assets"]["segments"].items()}
    df["segment"] = df["segment"].map(seg_names)
    df["month"] = df["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    df["late"] = df["is_late"].map({0: "On time", 1: "Late"})
    st.caption(f"Random sample of {len(df):,} delivered orders (of 96,470). Every chart answers one question.")

    c = st.columns(4)
    c[0].metric("Mean delivery time", f"{df.delivery_days.mean():.1f} days")
    c[1].metric("Median delivery time", f"{df.delivery_days.median():.1f} days")
    c[2].metric("Late deliveries", f"{df.is_late.mean():.1%}")
    c[3].metric("Mean promised time", f"{df.estimated_days.mean():.1f} days")

    t1, t2, t3, t4 = st.tabs(["Delivery time", "Where and what", "Over time", "Statistics"])
    with t1:
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(df, x="delivery_days", nbins=60, range_x=[0, 60], title="How long do deliveries take?",
                                    labels={"delivery_days": "delivery time, days"}, **PLOT), width="stretch")
        s = df.sample(4000, random_state=1)
        b.plotly_chart(px.scatter(s, x="dist_mean_km", y="delivery_days", color="late", opacity=.5, range_y=[0, 60],
                                  title="Does a longer distance mean a longer delivery?",
                                  labels={"dist_mean_km": "seller-customer distance, km", "delivery_days": "delivery time, days"},
                                  **PLOT), width="stretch")
        st.plotly_chart(px.box(df, x="segment", y="delivery_days", range_y=[0, 60], title="Delivery time by order segment",
                               labels={"delivery_days": "delivery time, days", "segment": ""}, **PLOT), width="stretch")
    with t2:
        g = df.groupby("customer_state").agg(orders=("is_late", "size"), late_rate=("is_late", "mean"), days=("delivery_days", "mean")).reset_index()
        g = g[g.orders >= 100].sort_values("days")
        a, b = st.columns(2)
        a.plotly_chart(px.bar(g, x="customer_state", y="days", title="Mean delivery time by customer state (states with 100+ sampled orders)",
                              labels={"days": "mean delivery time, days", "customer_state": "state"}, **PLOT), width="stretch")
        pay = df.main_payment_type.value_counts().reset_index()
        b.plotly_chart(px.pie(pay, names="main_payment_type", values="count", title="Share of orders by payment type", **PLOT), width="stretch")
        top = df.main_category.value_counts().head(10).index
        cat = df[df.main_category.isin(top)].groupby("main_category").agg(orders=("is_late", "size"), price=("price_sum", "median"),
                                                                           days=("delivery_days", "mean")).reset_index()
        st.plotly_chart(px.scatter(cat, x="price", y="days", size="orders", text="main_category",
                                   title="Top 10 categories: typical price vs delivery time (bubble = number of orders)",
                                   labels={"price": "median items price, R$", "days": "mean delivery time, days"}, **PLOT), width="stretch")
    with t3:
        m = df.groupby("month").agg(days=("delivery_days", "mean"), promised=("estimated_days", "mean"), late=("is_late", "mean"),
                                    orders=("is_late", "size")).reset_index()
        m = m[m.orders >= 50]
        long = m.melt("month", ["days", "promised"], var_name="measure", value_name="days_value")
        long["measure"] = long["measure"].map({"days": "actual delivery time", "promised": "promised delivery time"})
        st.plotly_chart(px.line(long, x="month", y="days_value", color="measure", markers=True,
                                title="Actual vs promised delivery time by month",
                                labels={"days_value": "days", "month": ""}, **PLOT), width="stretch")
        st.plotly_chart(px.area(m, x="month", y="late", title="Share of late deliveries by month",
                                labels={"late": "late share", "month": ""}, **PLOT), width="stretch")
        st.caption("Promises were reduced a lot during 2018 while actual delivery time fell less: this drift is why the late-delivery "
                   "model is hard to keep accurate over time.")
    with t4:
        num = ["n_items", "price_sum", "freight_sum", "weight_total_g", "dist_mean_km", "estimated_days", "delivery_days", "is_late"]
        st.dataframe(df[num].describe().T.round(2), width="stretch")
        corr = df[num].corr().round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                                  title="Correlation between numeric variables"), width="stretch")
