# Airbnb Price Lab — DATA 602 final project (v2)

What sets the price of an Airbnb night? An interactive Streamlit app and a reproducible analysis of
80,000+ listings across 11 cities, rebuilt from my first-semester DATA 602 project.

**App pages**
| Page | What it shows |
|---|---|
| Overview | research question, headline findings, what changed from v1 |
| Data cleaning | rows kept at each step, the decimal-comma parsing bug, why log(price) |
| Market explorer | filter by city / room type / guests; price by city, capacity, city × room heatmap |
| Price drivers | permutation importance, same listing in every city, what-if curves |
| Model comparison | grouped-CV leaderboard, reconciling v1's R² 0.63, out-of-fold diagnostics |
| Price estimator | describe a listing → estimated price, calibrated 80% range, local percentile, what would move it |

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
The cleaned data and trained model are included, so the app starts immediately.
To rebuild them from the raw CSV (≈3 min): `python -m src.train`

## Project layout
```
app.py                     navigation
pages/                     one file per app page
src/cleaning.py            cleaning pipeline (v2)
src/train.py               cross-validation, importance, final models
src/app_utils.py           cached loaders, chart styling, prediction helpers
data/airbnb_raw.csv        original Kaggle file
data/airbnb_clean.parquet  cleaned listings
models/                    trained model + metrics used by the app
notebooks/AirBnB_v2_analysis.ipynb   narrative version of the analysis
PROJECT_CONTEXT.md         full project summary, v1 → v2 changes, results
```

## Results (5-fold GroupKFold on host — scores are on hosts the model never saw)
| Model | R² (log price) | MAE | Median % error |
|---|---|---|---|
| City × room median baseline | 0.409 | $105 | 39% |
| Ridge regression | 0.557 | $92 | 34% |
| Random forest | 0.623 | $83 | 29% |
| **Hist gradient boosting** | **0.627** | **$83** | **30%** |

See `PROJECT_CONTEXT.md` for how this relates to the R² of 0.63 reported in v1.

## Deploy to Streamlit Community Cloud
Push this folder to GitHub, then at share.streamlit.io choose the repo and `app.py` as the entry point.

Data: [Kaggle — airbnb-site-hotel](https://www.kaggle.com/datasets/willianoliveiragibin/airbnb-site-hotel)
