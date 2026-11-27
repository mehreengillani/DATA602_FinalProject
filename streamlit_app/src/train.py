"""
Train + evaluate price models and write everything the Streamlit app needs.

    python -m src.train              # from the project root

Outputs
    data/airbnb_clean.parquet        cleaned listings
    models/price_model.joblib        HistGB (log price) + 10th/90th percentile models
    models/metrics.json              cross-validated scores for every model
    models/importance.json           permutation importance
    models/cleaning_log.json         what the cleaning step changed
    models/holdout_predictions.parquet   out-of-fold predictions (for residual plots)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.cleaning import CAT_FEATURES, FEATURES, NUM_FEATURES, TARGET, clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
SEED = 42


# ---------------------------------------------------------------------------
# model factories
# ---------------------------------------------------------------------------
def ridge():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         NUM_FEATURES),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0))


def _ordinal_pre():
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
        ("num", "passthrough", NUM_FEATURES),
    ], verbose_feature_names_out=False)


def random_forest():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
    ])
    return make_pipeline(pre, RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                                    max_features=0.5, n_jobs=-1, random_state=SEED))


def hist_gb(loss="squared_error", quantile=None):
    kw = dict(loss=loss, learning_rate=0.05, max_iter=1000, max_leaf_nodes=31, min_samples_leaf=50,
              l2_regularization=3.0, categorical_features=[0, 1], random_state=SEED)
    if quantile is not None:
        kw["quantile"] = quantile
    return make_pipeline(_ordinal_pre(), HistGradientBoostingRegressor(**kw))


class GroupMedianBaseline:
    """Predict the median log price of the listing's city x room type."""

    def fit(self, X, y):
        d = X[CAT_FEATURES].assign(y=np.asarray(y))
        self.table_ = d.groupby(CAT_FEATURES)["y"].median()
        self.global_ = float(np.median(y))
        return self

    def predict(self, X):
        idx = pd.MultiIndex.from_frame(X[CAT_FEATURES])
        return self.table_.reindex(idx).fillna(self.global_).to_numpy()


# ---------------------------------------------------------------------------
def scores(y_log, pred_log):
    y, p = np.exp(y_log), np.exp(pred_log)
    ape = np.abs(p - y) / y
    return {
        "r2_log": r2_score(y_log, pred_log),
        "r2_dollar": r2_score(y, p),
        "mae_dollar": mean_absolute_error(y, p),
        "median_ape": float(np.median(ape)),
        "within_25pct": float((ape <= 0.25).mean()),
    }


def cross_validate(name, factory, X, y, groups, splitter):
    oof = np.zeros(len(y))
    t = time.time()
    for tr, te in splitter.split(X, y, groups):
        m = factory()
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict(X.iloc[te])
    s = scores(y.to_numpy(), oof)
    s["fit_seconds"] = round(time.time() - t, 1)
    print(f"  {name:<28} R²(log)={s['r2_log']:.3f}  R²($)={s['r2_dollar']:.3f}  "
          f"MAE=${s['mae_dollar']:.0f}  medAPE={s['median_ape']:.1%}  ({s['fit_seconds']}s)")
    return s, oof


def main():
    MODELS.mkdir(exist_ok=True)
    raw_path = DATA / "airbnb_raw.csv"
    raw = load_raw(str(raw_path) if raw_path.exists() else None)
    df, log = clean(raw)
    df.to_parquet(DATA / "airbnb_clean.parquet", index=False)
    (MODELS / "cleaning_log.json").write_text(json.dumps(log, indent=2, default=float))
    print(f"clean rows: {len(df):,}")

    X, y, groups = df[FEATURES], df[TARGET], df["host_id"]
    gkf = GroupKFold(n_splits=5)
    results, oof_store = {}, {}

    print("\n5-fold GroupKFold (no host appears in both train and test):")
    for name, fac in [("Baseline: city x room median", GroupMedianBaseline),
                      ("Ridge regression", ridge),
                      ("Random forest", random_forest),
                      ("Hist gradient boosting", hist_gb)]:
        results[name], oof_store[name] = cross_validate(name, fac, X, y, groups, gkf)

    # How much does a random split (the v1 setup) flatter the score?
    print("\nSame HistGB, random KFold (hosts can leak across folds):")
    leak, _ = cross_validate("HistGB, random split", hist_gb, X, y, None,
                             KFold(5, shuffle=True, random_state=SEED))

    # v1-comparable setup: dollar target capped at the 99th percentile, default HistGB
    cap = float(df["price"].quantile(0.99))
    y_cap = df["price"].clip(upper=cap)
    v1_like = {}
    for label, split, g in [("random_split", KFold(5, shuffle=True, random_state=SEED), None),
                            ("group_split", gkf, groups)]:
        oof = np.zeros(len(y_cap))
        for tr_, te_ in split.split(X, y_cap, g):
            mm = make_pipeline(_ordinal_pre(), HistGradientBoostingRegressor(
                categorical_features=[0, 1], random_state=SEED)).fit(X.iloc[tr_], y_cap.iloc[tr_])
            oof[te_] = mm.predict(X.iloc[te_])
        v1_like[label] = r2_score(y_cap, oof)
    v1_like["cap"] = cap
    print("v1-style ($ capped) R²:", v1_like)

    metrics = {
        "cv": "5-fold GroupKFold on host_id",
        "n_rows": len(df),
        "models": results,
        "random_split_histgb": leak,
        "v1_style_correct_parsing": v1_like,
        "v1_reported": {  # numbers from the original presentation (random 80/20 split, $ target)
            "SVM (sample)": 0.3729, "Linear regression": 0.4753, "KNN": 0.4950,
            "Gradient boosting": 0.5669, "Random forest": 0.6144, "HistGB": 0.6301,
        },
    }

    # ---------------- permutation importance (one group holdout) -------------
    tr, te = next(gkf.split(X, y, groups))
    m = hist_gb().fit(X.iloc[tr], y.iloc[tr])
    pi = permutation_importance(m, X.iloc[te], y.iloc[te], n_repeats=5, random_state=SEED,
                                scoring="r2", n_jobs=-1)
    imp = (pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean, "std": pi.importances_std})
           .sort_values("importance", ascending=False))
    (MODELS / "importance.json").write_text(imp.to_json(orient="records", indent=2))

    # ---------------- final models on all data ------------------------------
    print("\nFitting final models on all rows ...")
    final = {
        "median": hist_gb().fit(X, y),
        "q10": hist_gb("quantile", 0.10).fit(X, y),
        "q90": hist_gb("quantile", 0.90).fit(X, y),
        "features": FEATURES,
    }
    joblib.dump(final, MODELS / "price_model.joblib", compress=3)

    # Conformal calibration of the 80% range (quantile models alone under-cover on unseen hosts):
    # fit on fold A, measure how far outside the range fold-B prices fall, widen by that amount,
    # then check coverage on a third fold C.
    folds = list(gkf.split(X, y, groups))
    (trA, calB), (_, testC) = folds[0], folds[1]
    trA = np.setdiff1d(trA, testC)
    lo_m = hist_gb("quantile", 0.10).fit(X.iloc[trA], y.iloc[trA])
    hi_m = hist_gb("quantile", 0.90).fit(X.iloc[trA], y.iloc[trA])
    yb = y.iloc[calB].to_numpy()
    raw_cov = float(((yb >= lo_m.predict(X.iloc[calB])) & (yb <= hi_m.predict(X.iloc[calB]))).mean())
    score = np.maximum(lo_m.predict(X.iloc[calB]) - yb, yb - hi_m.predict(X.iloc[calB]))
    adj = float(np.quantile(score, 0.80))
    yc = y.iloc[testC].to_numpy()
    lo, hi = lo_m.predict(X.iloc[testC]) - adj, hi_m.predict(X.iloc[testC]) + adj
    metrics["interval_80_raw_coverage"] = raw_cov
    metrics["interval_80_coverage"] = float(((yc >= lo) & (yc <= hi)).mean())
    metrics["interval_80_median_ratio"] = float(np.median(np.exp(hi - lo)))  # q90 / q10
    metrics["interval_adjust_log"] = adj
    final["interval_adjust_log"] = adj
    joblib.dump(final, MODELS / "price_model.joblib", compress=3)
    print(f"80% interval: raw coverage {raw_cov:.1%}, calibrated {metrics['interval_80_coverage']:.1%}")
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    hold = df[["city", "room_type", "accommodates", "price"]].copy()
    hold["pred_histgb"] = np.exp(oof_store["Hist gradient boosting"])
    hold["pred_ridge"] = np.exp(oof_store["Ridge regression"])
    hold.sample(min(15000, len(hold)), random_state=SEED).to_parquet(
        MODELS / "holdout_predictions.parquet", index=False)
    print("done.")


if __name__ == "__main__":
    main()
