"""E-commerce Delivery Intelligence System: Streamlit app.

Run from the repository root:   streamlit run app/app.py
"""
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.predict import load_assets, predict_all, state_distance_km

st.set_page_config(page_title="Delivery Intelligence", page_icon="📦", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return load_assets()


models, assets = get_models()
M = assets["metrics"]
FRIENDLY = {"estimated_days": "promised delivery time", "customer_state": "customer region", "seller_state": "seller region",
            "main_category": "product category", "main_payment_type": "payment type", "same_state": "seller and customer in the same state",
            "dist_mean_km": "distance", "dist_max_km": "maximum distance", "purchase_month": "month of purchase",
            "purchase_dow": "day of week", "purchase_hour": "hour of purchase", "freight_sum": "freight", "price_sum": "items price",
            "n_items": "number of items", "n_products": "number of products", "n_sellers": "number of sellers",
            "weight_total_g": "weight", "volume_total_cm3": "volume", "freight_ratio": "freight share of price",
            "pay_total": "total paid", "max_installments": "installments", "n_payments": "number of payments",
            "is_weekend": "weekend purchase", "dist_missing": "distance unknown"}
LEVEL_STYLE = {"High": st.error, "Elevated": st.warning, "Low": st.success}

st.title("📦 E-commerce Delivery Intelligence")
st.caption("Enter an order as it looks at checkout. The app predicts how many days the delivery will take, "
           "how risky the order is for a late delivery, and which type of order it is. "
           "Models are trained on Olist orders from 2016-2018.")

with st.form("order"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Product")
        category = st.selectbox("Product category", assets["categories"], index=assets["categories"].index("bed_bath_table"))
        n_items = st.number_input("Number of items", 1, 30, 1)
        price = st.number_input("Items price, R$", 1.0, 20000.0, 120.0, step=10.0)
        freight = st.number_input("Freight, R$", 0.0, 1500.0, 25.0, step=1.0)
        weight = st.number_input("Total weight, g", 1.0, 100000.0, 1000.0, step=100.0)
        volume = st.number_input("Total volume, cm³", 1.0, 300000.0, 6000.0, step=500.0,
                                 help="length x width x height of the package(s)")
    with c2:
        st.subheader("Location")
        seller_state = st.selectbox("Seller state", assets["seller_states"], index=assets["seller_states"].index("SP"))
        customer_state = st.selectbox("Customer state", assets["customer_states"], index=assets["customer_states"].index("RJ"))
        know_dist = st.checkbox("I know the seller-customer distance")
        distance_in = st.number_input("Distance, km", 0.0, 5000.0, 400.0, step=10.0, disabled=not know_dist)
        st.caption("If unknown, the distance between the two state centres is used. It is rough, "
                   "especially for large states.")
    with c3:
        st.subheader("Dates and payment")
        d_buy = st.date_input("Purchase date", date(2018, 8, 6))
        t_buy = st.time_input("Purchase time", time(10, 0))
        d_prom = st.date_input("Delivery date promised at checkout", date(2018, 8, 6) + timedelta(days=16))
        pay_type = st.selectbox("Payment type", assets["payment_types"], index=assets["payment_types"].index("credit_card"))
        installments = st.number_input("Installments", 1, 24, 3)
    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if not submitted:
    st.info("Fill in the order and press **Predict**.")
    st.stop()

purchase_ts = datetime.combine(d_buy, t_buy)
promised_ts = datetime.combine(d_prom, time(23, 59))
if promised_ts <= purchase_ts:
    st.error("The promised delivery date must be after the purchase date.")
    st.stop()

dist = float(distance_in) if know_dist else None
res = predict_all(dict(purchase_ts=purchase_ts, promised_date=promised_ts, customer_state=customer_state, seller_state=seller_state,
                       main_category=category, main_payment_type=pay_type, n_items=n_items, price_sum=price, freight_sum=freight,
                       weight_total_g=weight, volume_total_cm3=volume, max_installments=installments, distance_km=dist),
                  models, assets)

warnings = []
if not (date(2016, 9, 1) <= d_buy <= date(2018, 9, 30)):
    warnings.append("The purchase date is outside the period the models were trained on (Sep 2016 - Aug 2018); "
                    "season and promise patterns may not apply.")
if res["promised_days"] > 70 or res["promised_days"] < 3:
    warnings.append(f"A promise of {res['promised_days']:.0f} days is unusual in the training data; treat the result with caution.")
if not know_dist and pd.isna(res["distance_km"]):
    warnings.append("No distance could be estimated for these states; the typical distance was used.")
for w in warnings:
    st.warning(w)

st.divider()
left, mid, right = st.columns(3)

with left:
    st.subheader("Delivery time")
    st.metric("Predicted delivery time", f"{res['predicted_days']:.1f} days",
              delta=f"{res['predicted_days'] - res['promised_days']:+.1f} days vs promise", delta_color="inverse")
    st.write(f"Expected arrival: **{(purchase_ts + timedelta(days=res['predicted_days'])).strftime('%d %b %Y')}**  "
             f"(promised: {d_prom.strftime('%d %b %Y')})")
    st.caption(f"On unseen recent orders the average error was {M['regression_test_mae']:.1f} days. "
               "Very long deliveries (over about 3 weeks) are systematically under-predicted.")

with mid:
    st.subheader("Late-delivery risk")
    LEVEL_STYLE[res["level"]](f"**{res['level']} risk**: riskier than {res['percentile']:.0f} % of recent orders")
    st.progress(min(1.0, res["percentile"] / 100))
    top_up = [FRIENDLY.get(k, k) for k, v in res["contributions"].items() if v > 0][:3]
    if top_up:
        st.write("Main risk factors: " + ", ".join(top_up) + ".")
    if res["level"] == "High" and res["predicted_days"] < res["promised_days"] - 3:
        st.info(f"The delivery-time model expects this order {res['promised_days'] - res['predicted_days']:.0f} days before the promise. "
                "The two models answer different questions (typical delivery time vs how often similar orders were late), "
                "so read the risk level as a prompt to double-check the order, not as a forecast.")
    st.caption(f"Model score {res['score']:.2f}. This is a **ranking** of orders, not a verdict: "
               f"the model separates late from on-time orders only moderately (ROC-AUC {M['classification_roc_auc']:.2f}), "
               "and most 'High' orders still arrive on time.")

with right:
    st.subheader("Order type")
    st.markdown(f"**{res['segment']['name']}**")
    st.caption(res["segment"]["text"])
    st.write(f"Distance used: **{res['distance_km']:,.0f} km**" + ("" if know_dist else " (estimated from state centres)"))

st.divider()
st.subheader("What drives the late-delivery risk of this order?")
contrib = res["contributions"].head(7)[::-1]
contrib.index = [FRIENDLY.get(k, k) for k in contrib.index]
st.bar_chart(pd.DataFrame({"effect on risk": contrib}), horizontal=True, color="#2b6cb0")
st.caption("Bars to the right raise the risk, bars to the left lower it (log-odds of the logistic regression). "
           "A short promise relative to what the route usually needs is the main driver of risk in the data.")

with st.expander("Model inputs and about the models"):
    st.dataframe(res["features"].T.astype(str).rename(columns={0: "value"}), width="stretch")
    st.markdown(
        f"- **Delivery time:** AdaBoost regression on the log of the delivery days.\n"
        f"- **Late risk:** logistic regression with balanced classes; the risk level is the percentile of the score among {assets['risk_reference']} "
        f"(High: top 10 %, Elevated: next 20 %). It is relative to recent orders on purpose: the absolute probability drifts over time.\n"
        f"- **Order type:** K-Means with four clusters.\n"
        f"- Trained on orders until {M['train_end'][:10]}. A frozen model loses accuracy over time, because the promises shown to customers "
        f"and the late-delivery pattern changed (see notebook 03), so it should be retrained regularly.")
