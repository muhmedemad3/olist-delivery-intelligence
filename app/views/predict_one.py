from datetime import date, datetime, time, timedelta

import pandas as pd
import streamlit as st

from app.common import FRIENDLY, selected_models, get_models
from src.predict import explain_classifier, predict_frame, build_features, risk_level, state_distance_km, validate_batch

LEVEL_STYLE = {"High": st.error, "Elevated": st.warning, "Low": st.success}


def render():
    models, assets = get_models()
    reg, clf, clf_info, thr = selected_models()
    st.title("Predict one order")
    st.caption(f"Using: **{st.session_state['reg_name']}** for delivery time, **{st.session_state['clf_name']}** for late delivery "
               f"(threshold {thr:.2f}), K-Means++ for the order type. Change them in the sidebar.")
    with st.form("order"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Product")
            category = st.selectbox("Product category", assets["categories"], index=assets["categories"].index("bed_bath_table"))
            n_items = st.number_input("Number of items", 1, 30, 1)
            price = st.number_input("Items price, R$", 1.0, 20000.0, 120.0, step=10.0)
            freight = st.number_input("Freight, R$", 0.0, 1500.0, 25.0, step=1.0)
            weight = st.number_input("Total weight, g", 1.0, 100000.0, 1000.0, step=100.0)
            volume = st.number_input("Total volume, cm³", 1.0, 300000.0, 6000.0, step=500.0, help="length x width x height of the package(s)")
        with c2:
            st.subheader("Location")
            seller_state = st.selectbox("Seller state", assets["seller_states"], index=assets["seller_states"].index("SP"))
            customer_state = st.selectbox("Customer state", assets["customer_states"], index=assets["customer_states"].index("RJ"))
            know_dist = st.checkbox("I know the seller-customer distance")
            distance_in = st.number_input("Distance, km", 0.0, 5000.0, 400.0, step=10.0, disabled=not know_dist)
            st.caption("If unknown, the distance between the two state centres is used. It is rough, especially for large states.")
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
        return
    purchase_ts, promised_ts = datetime.combine(d_buy, t_buy), datetime.combine(d_prom, time(23, 59))
    if promised_ts <= purchase_ts:
        st.error("The promised delivery date must be after the purchase date.")
        return

    row = pd.DataFrame([dict(purchase_ts=purchase_ts, promised_date=promised_ts, customer_state=customer_state, seller_state=seller_state,
                             main_category=category, main_payment_type=pay_type, n_items=n_items, price_sum=price, freight_sum=freight,
                             weight_total_g=weight, volume_total_cm3=volume, max_installments=installments,
                             distance_km=float(distance_in) if know_dist else None)])
    v, _ = validate_batch(row, assets)
    X = build_features(v.iloc[0].to_dict(), assets)
    p = predict_frame(X, reg, clf, models["segmentation"], clf_info["risk_quantiles"], thr).iloc[0]
    seg = assets["segments"][str(int(p.segment_id))]
    dist = float(X["dist_mean_km"].iloc[0])

    for w in [n for n in v.notes.iloc[0].split(" | ") if n]:
        st.warning(w)
    if p.promised_days > 70 or p.promised_days < 3:
        st.warning(f"A promise of {p.promised_days:.0f} days is unusual in the training data; treat the result with caution.")
    st.divider()
    left, mid, right = st.columns(3)
    with left:
        st.subheader("Delivery time (regression)")
        st.metric("Predicted delivery time", f"{p.predicted_days:.1f} days", delta=f"{p.predicted_days - p.promised_days:+.1f} days vs promise", delta_color="inverse")
        st.write(f"Expected arrival: **{(purchase_ts + timedelta(days=float(p.predicted_days))).strftime('%d %b %Y')}** (promised: {d_prom.strftime('%d %b %Y')})")
        mae = st.session_state["comp"]["regression"][st.session_state["reg_name"]]["test"]["MAE"]
        st.caption(f"On unseen recent orders this model's average error was {mae:.1f} days. Very long deliveries are under-predicted.")
    with mid:
        st.subheader("Late delivery (classification)")
        label_fn = st.error if p.late_label == "Late" else st.success
        label_fn(f"Predicted: **{p.late_label}**  (probability {p.late_probability:.0%})")
        st.progress(float(min(1, p.late_probability)))
        st.caption(f"Decision threshold {thr:.2f}. Classes were balanced during training, so this probability is **higher than the real chance** of "
                   "being late (about 5-9 % of orders are late). Use it to rank orders, not as a literal percentage.")
        LEVEL_STYLE[p.risk_level](f"**{p.risk_level} risk**: riskier than {p.risk_percentile:.0f} % of recent orders")
    with right:
        st.subheader("Order type (clustering)")
        st.markdown(f"**{seg['name']}**")
        st.caption(seg["text"])
        st.write(f"Distance used: **{dist:,.0f} km**" + ("" if know_dist else " (estimated from state centres)"))

    st.divider()
    if st.session_state["clf_name"] == "Logistic Regression":
        st.subheader("What drives the late-delivery risk of this order?")
        contrib, _ = explain_classifier({"classification": clf}, X)
        contrib = contrib.head(7)[::-1]
        contrib.index = [FRIENDLY.get(k, k) for k in contrib.index]
        st.bar_chart(pd.DataFrame({"effect on risk": contrib}), horizontal=True, color="#2b6cb0")
        st.caption("Bars to the right raise the risk, bars to the left lower it (log-odds of the logistic regression).")
    else:
        st.info("The per-feature explanation of one order is available for the logistic regression (select it in the sidebar). "
                "Global SHAP explanations for all models are in notebook 03.")
    with st.expander("Model inputs"):
        st.dataframe(X.T.astype(str).rename(columns={X.index[0]: "value"}), width="stretch")
