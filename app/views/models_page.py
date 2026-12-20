import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from app.common import PLOT, get_catalog, get_eval
import streamlit as st


def render():
    _, comp = get_catalog()
    ev = get_eval()
    st.title("Model comparison")
    st.caption("All models were trained on the same training orders, compared with the same five forward-in-time validation folds, "
               "and evaluated once on an independent later test period. The default model of each task is chosen by validation results only.")
    t1, t2, t3 = st.tabs(["Regression: delivery time", "Classification: late delivery", "Clustering"])

    with t1:
        rows = []
        for n, v in comp["regression"].items():
            if n.startswith("_"):
                continue
            rows.append({"model": n + (" (selected)" if n == comp["regression"]["_selected"] else ""), "CV MAE": v["cv_MAE"], **{f"test {k}": x for k, x in v["test"].items()},
                         "fit s": v["fit_seconds"], "inference ms / 1000 orders": v["inference_ms_per_1000"], "size KB": v["model_size_kb"]})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        name = st.session_state["reg_name"]
        ypred = ev[f"reg::{name}"]
        s = ev.assign(pred=ypred).sample(4000, random_state=1)
        a, b = st.columns(2)
        fig = px.scatter(s, x="y_days", y="pred", opacity=.4, title=f"{name}: predicted vs actual (test orders)",
                         labels={"y_days": "actual days", "pred": "predicted days"}, range_x=[0, 60], range_y=[0, 60], **PLOT)
        fig.add_shape(type="line", x0=0, y0=0, x1=60, y1=60, line=dict(dash="dash", color="grey"))
        a.plotly_chart(fig, width="stretch")
        res = (ev.y_days - ypred)
        b.plotly_chart(px.histogram(res[res.between(-30, 30)], nbins=60, title="Residuals (actual - predicted), days", labels={"value": "residual, days"}, **PLOT).update_layout(showlegend=False), width="stretch")
        st.caption("The error is smallest for typical deliveries (1-3 weeks). Very long deliveries are systematically under-predicted. "
                   "The platform's own promise is far less accurate than any model (MAE about 13 days; see notebook 02).")

    with t2:
        rows = []
        for n, v in comp["classification"].items():
            if n.startswith("_"):
                continue
            t = v["test"]
            rows.append({"model": n + (" (selected)" if n == comp["classification"]["_selected"] else ""), "CV PR-AUC": v["cv_PR_AUC"],
                         "test ROC-AUC": t["ROC-AUC"], "test PR-AUC": t["PR-AUC"], "threshold": t["threshold"], "accuracy": t["Accuracy"],
                         "precision": t["Precision"], "recall": t["Recall"], "specificity": t["Specificity"], "F1": t["F1"],
                         "fit s": v["fit_seconds"], "inference ms / 1000 orders": v["inference_ms_per_1000"], "size KB": v["model_size_kb"]})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.caption(f"Only about {ev.y_late.mean():.1%} of the test orders are late, so accuracy alone is misleading; "
                   "PR-AUC (baseline = late share) and recall/precision are more informative. ROC-AUC is the average over thresholds.")
        name = st.session_state["clf_name"]
        proba, y = ev[f"clf::{name}"].values, ev.y_late.values
        st.subheader(f"Decision-threshold explorer: {name}")
        thr = st.slider("Decision threshold (flag an order as late when its probability is at least this)", 0.05, 0.95,
                        float(np.clip(st.session_state["threshold"], 0.05, 0.95)), 0.01, key="thr_explorer")
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        c = st.columns(5)
        c[0].metric("Precision", f"{prec:.1%}"); c[1].metric("Recall", f"{rec:.1%}"); c[2].metric("Specificity", f"{tn / (tn + fp):.1%}")
        c[3].metric("F1", f"{2 * prec * rec / max(1e-9, prec + rec):.3f}"); c[4].metric("Flagged as late", f"{pred.mean():.1%}")
        a, b = st.columns(2)
        cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["actually on time", "actually late"], columns=["predicted on time", "predicted late"])
        a.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale="Blues", title="Confusion matrix (test orders)"), width="stretch")
        pr, rc, th = precision_recall_curve(y, proba)
        fig = go.Figure(go.Scatter(x=th, y=pr[:-1], name="precision")); fig.add_scatter(x=th, y=rc[:-1], name="recall")
        fig.add_vline(x=thr, line_dash="dash", line_color="grey"); fig.update_layout(template="plotly_white", title="Precision and recall vs threshold",
                                                                                      xaxis_title="threshold", yaxis_title="value")
        b.plotly_chart(fig, width="stretch")
        fpr, tpr, _ = roc_curve(y, proba)
        fig = go.Figure(go.Scatter(x=fpr, y=tpr, name=name)); fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
        fig.update_layout(template="plotly_white", title="ROC curve (test orders)", xaxis_title="false positive rate", yaxis_title="true positive rate")
        st.plotly_chart(fig, width="stretch")
        st.caption("Lower thresholds catch more late orders (higher recall) but flag many orders that arrive on time (lower precision). "
                   "Choose the threshold from the cost of a missed late delivery versus a false alarm.")

    with t3:
        cl = comp["clustering"]
        rows = [{"method": n, "silhouette": v["silhouette"], "Davies-Bouldin (lower is better)": v["davies_bouldin"],
                 "Calinski-Harabasz": v["calinski_harabasz"], "largest cluster": f"{v['largest_cluster_share']:.0%}",
                 "assigns new orders": "yes" if v["assigns_new_records"] else "no"} for n, v in cl["methods"].items()]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.caption(f"k = {cl['k']} clusters, {cl['sample']}. Average, complete and single linkage put almost all orders in one cluster, so their high "
                   "silhouette is misleading. K-Means++ is deployed because it gives balanced, interpretable segments and can assign new orders.")

    with st.expander("Limitations"):
        st.markdown(
            "- Delivery promises fell sharply in 2018; models trained on older data drift (see notebook 03). Retrain regularly.\n"
            "- The late-delivery task is hard: all models are only moderately better than chance, and thresholds that work on old data over-flag recent orders.\n"
            "- Long deliveries (over about 3 weeks) are under-predicted.\n"
            "- Distances are estimated from state centres when unknown.\n"
            "- Data are from one Brazilian marketplace (2016-2018).")
