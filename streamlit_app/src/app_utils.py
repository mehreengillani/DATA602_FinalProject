"""Shared helpers for the Streamlit pages: cached data/model loaders and chart styling."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"

# Categorical order is fixed (validated CVD-safe order) and follows the entity, not its rank.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY = "#9c9c9c"
ROOM_ORDER = ["Entire home/apt", "Private room", "Hotel room", "Shared room"]
ROOM_COLORS = dict(zip(ROOM_ORDER, [BLUE, ORANGE, AQUA, YELLOW]))
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

pio.templates["clean"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, system-ui, sans-serif", size=13, color="#333"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(showgrid=False, linecolor="#ccc", ticks="outside", tickcolor="#ccc"),
    yaxis=dict(gridcolor="#ececec", zeroline=False),
    colorway=[BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17"],
    margin=dict(l=10, r=10, t=40, b=10), hoverlabel=dict(bgcolor="white", font_size=12),
    legend=dict(orientation="h", y=1.08, x=0, title=None),
    bargap=0.25,
))
pio.templates.default = "clean"

CSS = """
<style>
  .block-container {padding-top: 3rem; max-width: 1200px;}
  h1 {font-weight: 700; letter-spacing: -0.02em;}
  .kicker {color:#e8505b; font-weight:600; text-transform:uppercase; letter-spacing:.08em; font-size:.78rem;}
  .card {border:1px solid #e9e9ee; border-radius:12px; padding:1rem 1.1rem; background:#fff; height:100%;}
  .card h4 {margin:0 0 .35rem 0; font-size:1rem;}
  .card p {margin:0; color:#555; font-size:.92rem; line-height:1.45;}
  .tag {display:inline-block; font-size:.72rem; padding:.1rem .5rem; border-radius:99px;
        background:#fdecee; color:#b42a35; margin-bottom:.4rem; font-weight:600;}
  .tag.ok {background:#e6f6f1; color:#047857;}
  div[data-testid="stMetricValue"] {font-size: 1.7rem;}
</style>
"""


def page_header(kicker: str, title: str, subtitle: str | None = None):
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<span class="kicker">{kicker}</span>'
                + (f'<span style="color:#666;font-size:.92rem"> &nbsp;·&nbsp; {subtitle}</span>' if subtitle else ""),
                unsafe_allow_html=True)


def card(title: str, body: str, tag: str | None = None, ok: bool = False):
    t = f'<span class="tag{" ok" if ok else ""}">{tag}</span><br>' if tag else ""
    st.markdown(f'<div class="card">{t}<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


@st.cache_data
def load_clean() -> pd.DataFrame:
    return pd.read_parquet(DATA / "airbnb_clean.parquet")


@st.cache_data
def load_json(name: str):
    return json.loads((MODELS / name).read_text())


@st.cache_data
def load_holdout() -> pd.DataFrame:
    return pd.read_parquet(MODELS / "holdout_predictions.parquet")


@st.cache_resource(show_spinner="Loading price model ...")
def load_model():
    path = MODELS / "price_model.joblib"
    try:
        return joblib.load(path)
    except Exception:  # e.g. scikit-learn version mismatch on a new host -> retrain (~1 min)
        from src.cleaning import FEATURES, TARGET
        from src.train import hist_gb
        df = load_clean()
        X, y = df[FEATURES], df[TARGET]
        bundle = {"median": hist_gb().fit(X, y), "q10": hist_gb("quantile", .10).fit(X, y),
                  "q90": hist_gb("quantile", .90).fit(X, y), "features": FEATURES}
        joblib.dump(bundle, path, compress=3)
        return bundle


def predict(bundle, X: pd.DataFrame) -> pd.DataFrame:
    X = X[bundle["features"]]
    adj = bundle.get("interval_adjust_log", 0.0)
    out = pd.DataFrame({"q10": np.exp(bundle["q10"].predict(X) - adj),
                        "median": np.exp(bundle["median"].predict(X)),
                        "q90": np.exp(bundle["q90"].predict(X) + adj)})
    out["q10"] = np.minimum(out["q10"], out["median"])
    out["q90"] = np.maximum(out["q90"], out["median"])
    return out


def typical_listing(df: pd.DataFrame, city: str, room_type: str, **overrides) -> pd.DataFrame:
    """A 'median' listing for a city/room type, used as the baseline for what-if analysis."""
    sub = df[(df.city == city) & (df.room_type == room_type)]
    if len(sub) < 30:
        sub = df[df.city == city]
    row = sub.median(numeric_only=True).to_dict()
    for c in ["accommodates", "bedrooms", "beds", "reviews", "host_listings"]:
        row[c] = round(row[c])
    row.update(city=city, room_type=room_type)
    row.update(overrides)
    r = pd.DataFrame([row])
    r["is_spacious"] = int((r.bedrooms >= 2).iloc[0] and (r.bathrooms.fillna(0) >= 2).iloc[0])
    r["beds_per_guest"] = r.beds / r.accommodates.clip(lower=1)
    r["host_reliability"] = r.response_rate * r.acceptance_rate
    r["is_multi_host"] = (r.host_listings > 5).astype(int)
    return r


def money(x: float) -> str:
    return f"${x:,.0f}"
