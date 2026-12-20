# E-commerce Delivery Intelligence System

Predict **delivery time** (regression), **late delivery** (classification) and **delivery-behaviour segments**
(clustering) for Brazilian e-commerce orders, using the Olist public dataset.

> **Prediction time:** the moment the customer places the order. Only information known at that moment is used as
> model input; the actual delivery date is used only to build the targets.

## Project status

| Phase | Content | Status |
|---|---|---|
| 1 | `01_Data_Analysis.ipynb`: project definition, data integration, split, cleaning, EDA, feature engineering, modeling plan | done |
| 2 | `02_Model_Training.ipynb`: preprocessing pipeline, baselines, regression, classification, clustering, model export | done |
| 3 | `03_Experiments_and_Bonus.ipynb`: experiments E01-E09, SHAP, robustness over time, dynamic threshold | done |
| 4 | Streamlit app (`app/app.py`), tests | done |
| 5 | final report and demo video | planned |

## Dataset

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle,
license CC BY-NC-SA 4.0 -- check the dataset page). Download the 9 CSV files and place them in `data/raw/`:

```
data/raw/
  olist_orders_dataset.csv            olist_order_items_dataset.csv     olist_order_payments_dataset.csv
  olist_order_reviews_dataset.csv     olist_customers_dataset.csv       olist_sellers_dataset.csv
  olist_products_dataset.csv          olist_geolocation_dataset.csv     product_category_name_translation.csv
```

`data/` is in `.gitignore` (the geolocation file alone is 61 MB).

## Repository structure

```
notebooks/   01_Data_Analysis, 02_Model_Training, 03_Experiments_and_Bonus (.ipynb)
src/         shared code used by the notebooks and the Streamlit app
  data_loading.py   load the 9 CSV files
  integration.py    clean geolocation, distance, one-row-per-order merge
  cleaning.py       modeling-base rules, chronological split, TrainCleaner (fit on train only)
  features.py       targets, engineered features, feature lists, leakage columns
  experiments.py    small framework for the preprocessing experiments E01-E05
  predict.py        turns app inputs into the 24 model features and produces all predictions (no Streamlit imports)
  make_app_assets.py  builds app/assets/app_assets.json (state centres, risk reference, segment names); needs data/raw
  modeling.py       sklearn Pipelines (cleaner + scaling + encoding), metrics, forward-chaining CV helper, K-Means pipeline
data/        raw/ (CSV from Kaggle) and processed/ (train/test parquet, created by notebook 01)
models/      saved pipelines (joblib) + model_card.json (threshold, metrics, versions)
app/         Streamlit app (app.py) and its lookup file (assets/app_assets.json)
tests/       smoke tests of the prediction code and the app (pytest)
reports/     figures and the final report
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
jupyter notebook 01_Data_Analysis.ipynb      # Run All (about 30 seconds); creates data/processed/
jupyter notebook 02_Model_Training.ipynb     # Run All (about 5 minutes); creates models/
jupyter notebook 03_Experiments_and_Bonus.ipynb  # Run All (about 17 minutes; needs the models from notebook 02)
```

## Key design decisions

- **One row per order.** Items, payments and reviews are aggregated to order level *before* merging.
- **Target definitions.** `delivery_days` = delivery - purchase (days). `is_late` = delivered after the estimated
  delivery timestamp (8.1 % of delivered orders; 6.8 % if a delivery on the promised day counts as on time).
- **Chronological split.** The last 20 % of orders (purchase date after 2018-05-26) is the test set; model selection
  uses 5-fold *forward-chaining* cross-validation inside the training set (random folds were optimistic, see notebook 02, section 15.5).
- **No leakage.** Imputation values and outlier limits are learned on the training set only (`TrainCleaner`).
  Post-purchase columns (delivery dates, status, review score) are never model inputs.
- **One Pipeline per model.** Cleaning, scaling, one-hot encoding and the estimator are a single sklearn `Pipeline`
  fitted on training data only (also inside every CV fold), so the saved `.joblib` accepts the raw feature columns.
- **Imbalance.** About 5-9 % of orders are late, so accuracy is not reported; PR-AUC, recall/precision, F1 and lift are.
  The decision threshold is chosen on out-of-fold training predictions, never on the test set.

## Main results (test set = the last 20 % of orders)

| Task | Best simple baseline | Selected model | Result |
|---|---|---|---|
| Delivery time (MAE, days) | 4.44 (median per customer state) | AdaBoost | 3.86 (Decision Tree: 3.63) |
| Late delivery (PR-AUC; base rate 0.053) | 0.053 (prior) | Logistic Regression | 0.115, ROC-AUC 0.72, lift 2.1 in the top 10 % |
| Segments | - | K-Means, k = 4 | local / light / standard / heavy orders |

The late-delivery pattern in the test period differs from the training period, so the classifier is a ranking tool, not a
reliable per-order alarm. Details and caveats: notebook 02, section 18.

## Findings from the experiments (notebook 03)

- The promised delivery time (`estimated_days`) is the strongest feature for both tasks; without it the late-delivery model falls to chance.
- Preprocessing choices (missing values, outlier clipping, scaling, PCA) matter little, except: `log1p` target (regression) and scaling (logistic regression).
- Boosting is not reliably better than one tree here and is much slower; tuning gains are below the noise level.
- Retrained monthly, the models keep moderate skill; a frozen model decays because the promise length and the late-delivery pattern drift.
- A fixed probability threshold is unsafe (flagged share drifted from 2 % to about 65 % of orders); use percentile / capacity-based risk levels in the app.

## Streamlit app

```bash
pip install -r requirements.txt
streamlit run app/app.py          # from the repository root; needs models/ (created by notebook 02)
python -m pytest tests -q         # smoke tests (no dataset needed)
```

The user enters an order as it looks at checkout (product, price, freight, weight, volume, states, optional distance, dates, the
**promised delivery date**, payment). The app returns the predicted delivery time and arrival date, a late-delivery **risk level**,
the order type (K-Means segment) and the factors behind the risk.

Design decisions (from notebook 03):
- The risk level is the **percentile of the model score among July-August 2018 orders** (High = top 10 %, Elevated = next 20 %), not a fixed
  probability threshold, because the absolute scores drift with the promised delivery time.
- If the distance is unknown it is estimated from the distance between state centres (rough), and the app says so.
- The app warns for dates outside the training period and for unusual promises, and rejects a promise earlier than the purchase.
- Limitation: single-seller orders only (`n_sellers = 1`); installments are used as the number of payments = 1.
