"""Build the small lookup file the Streamlit app needs (run once, needs data/raw):

    python -m src.make_app_assets

Contents of app/assets/app_assets.json
  state_centres     median latitude / longitude of the geolocation points of each state (rough distance estimate)
  categories        product categories known to the model (English names)
  states            customer / seller states known to the model
  risk_quantiles    101 quantiles (0..100 %) of the classifier score on the orders of July-August 2018
  segments          cluster id -> name / description, derived from the cluster profile
  model metrics     read from model_card.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .cleaning import TrainCleaner
from .data_loading import load_tables
from .features import TARGET_CLF, TARGET_REG
from .modeling import FEATURES, prepare_raw_splits

ROOT = Path(__file__).resolve().parents[1]


def main():
    tables = load_tables(ROOT / "data" / "raw")
    geo = tables["geolocation"]
    geo = geo[geo.geolocation_lat.between(-34, 6) & geo.geolocation_lng.between(-74, -33)]
    centres = geo.groupby("geolocation_state")[["geolocation_lat", "geolocation_lng"]].median()
    centres = {s: [round(r.geolocation_lat, 4), round(r.geolocation_lng, 4)] for s, r in centres.iterrows()}

    train, test, _ = prepare_raw_splits(ROOT / "data" / "raw")
    clf = joblib.load(ROOT / "models" / "classification_pipeline.joblib")
    reg = joblib.load(ROOT / "models" / "regression_pipeline.joblib")
    seg = joblib.load(ROOT / "models" / "segmentation_pipeline.joblib")
    enc = reg.named_steps["pre"].named_steps["prep"].named_transformers_["cat"]
    cats = dict(zip(["main_category", "customer_state", "seller_state", "main_payment_type"], enc.categories_))

    # reference for the risk level: the classifier score of the most recent orders in the data (July-August 2018,
    # all out-of-sample). Using old training orders would label almost every recent order "High" because the promised
    # delivery times became much shorter over time (notebook 03, section 26).
    recent = test[test.order_purchase_timestamp >= "2018-07-01"]
    scores = clf.predict_proba(recent[FEATURES])[:, 1]
    quantiles = np.quantile(scores, np.linspace(0, 1, 101)).round(5).tolist()

    # name the clusters from their profile (rules, so the mapping survives a retrain)
    clean = TrainCleaner().fit(train).transform(train).assign(cluster=seg.predict(train[FEATURES]))
    prof = clean.groupby("cluster").agg(distance=("dist_mean_km", "median"), items=("n_items", "mean"),
                                        weight=("weight_total_g", "median"), value=("price_sum", "median"),
                                        share=("order_id", "size"), days=(TARGET_REG, "mean"), late=(TARGET_CLF, "mean"))
    prof["share"] /= prof["share"].sum()
    names, left = {}, set(prof.index)
    c = prof.distance.idxmin(); names[c] = "Local orders"; left.discard(c)
    c = prof.loc[list(left), "items"].idxmax(); names[c] = "Heavy multi-item orders"; left.discard(c)
    c = prof.loc[list(left), "weight"].idxmin(); names[c] = "Light, cheap, freight-heavy orders"; left.discard(c)
    for c in left: names[c] = "Standard parcels"
    desc = {int(c): {"name": names[c],
                     "text": f"typical order: {prof.loc[c, 'weight']:,.0f} g, R$ {prof.loc[c, 'value']:,.0f}, {prof.loc[c, 'distance']:,.0f} km; "
                             f"{prof.loc[c, 'share']:.0%} of training orders; mean delivery {prof.loc[c, 'days']:.1f} days"}
            for c in prof.index}
    card = json.loads((ROOT / "models" / "model_card.json").read_text())
    out = {"state_centres": centres,
           "categories": [str(x) for x in cats["main_category"]],
           "customer_states": [str(x) for x in cats["customer_state"]],
           "seller_states": [str(x) for x in cats["seller_state"]],
           "payment_types": [str(x) for x in cats["main_payment_type"] if x != "not_defined"],
           "risk_quantiles": quantiles, "segments": desc,
           "risk_reference": f"{len(recent):,} orders from July-August 2018",
           "metrics": {"regression_test_mae": card["regression"]["test"]["MAE"],
                       "classification_roc_auc": card["classification"]["test"]["ROC-AUC"],
                       "classification_pr_auc": card["classification"]["test"]["PR-AUC"],
                       "train_end": card["split_cutoff"]}}
    (ROOT / "app" / "assets" / "app_assets.json").write_text(json.dumps(out, indent=1))
    print("saved", len(centres), "state centres;", len(cats["main_category"]), "categories; segments:", {k: v["name"] for k, v in desc.items()})


if __name__ == "__main__":
    main()
