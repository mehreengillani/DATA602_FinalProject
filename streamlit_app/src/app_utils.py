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
BLUE, ORANGE, AQUA, YELLOW = "#2b62a6", "#d9645a", "#22a08e", "#c99a1e"
GREY = "#9aa3af"
ROOM_ORDER = ["Entire home/apt", "Private room", "Hotel room", "Shared room"]
ROOM_COLORS = dict(zip(ROOM_ORDER, [BLUE, ORANGE, AQUA, YELLOW]))
SEQ_BLUE = ["#dde6f2", "#b4c8e3", "#86a7d0", "#5a85bb", "#2b62a6", "#1f4e86", "#13294b"]

pio.templates["clean"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, system-ui, sans-serif", size=13, color="#333"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(showgrid=False, linecolor="#ccc", ticks="outside", tickcolor="#ccc"),
    yaxis=dict(gridcolor="#ececec", zeroline=False),
    colorway=[BLUE, ORANGE, AQUA, YELLOW, "#7a5195", "#4d7c0f"],
    margin=dict(l=10, r=10, t=40, b=10), hoverlabel=dict(bgcolor="white", font_size=12),
    legend=dict(orientation="h", y=1.08, x=0, title=None),
    bargap=0.25,
))
pio.templates.default = "clean"

CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
  html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {
      font-family: 'Inter', system-ui, sans-serif !important;}
  .block-container {padding-top: 3.6rem; max-width: 1220px;}
  h1, h2, h3, h4 {font-family: 'Inter', sans-serif !important; letter-spacing: -0.02em;}
  h1 {font-weight: 800 !important;}
  h4 {font-weight: 700 !important;}

  /* sidebar */
  section[data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #eceef3;}
  section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {border-radius: 10px;}

  /* metric tiles */
  div[data-testid="stMetric"] {background:#fff; border:1px solid #eceef3; border-radius:14px;
      padding: .85rem 1rem; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
  div[data-testid="stMetricLabel"] p {color:#6b7280; font-weight:600; font-size:.8rem;
      text-transform: uppercase; letter-spacing:.05em;}
  div[data-testid="stMetricValue"] {font-size: 1.5rem; font-weight: 800; color:#13294b;}

  /* bordered containers become cards */
  div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {
      background:#fff; border-radius:16px !important; border-color:#eceef3 !important;
      box-shadow: 0 1px 3px rgba(16,24,40,.05);}

  .kicker {color:#c8553d; font-weight:700; text-transform:uppercase; letter-spacing:.1em; font-size:.74rem;}
  .card {border:1px solid #eceef3; border-radius:16px; padding:1.1rem 1.2rem; background:#fff; height:100%;
         box-shadow: 0 1px 3px rgba(16,24,40,.05); transition: transform .15s ease, box-shadow .15s ease;}
  .card:hover {transform: translateY(-2px); box-shadow: 0 8px 20px rgba(16,24,40,.08);}
  .card h4 {margin:0 0 .4rem 0; font-size:1rem;}
  .card p {margin:0; color:#555; font-size:.92rem; line-height:1.5;}
  .card .num {font-size:1.9rem; font-weight:800; color:#1f4e86; line-height:1; margin-bottom:.35rem;}
  .tag {display:inline-block; font-size:.72rem; padding:.12rem .55rem; border-radius:99px;
        background:#f8ebe7; color:#9c3f2c; margin-bottom:.5rem; font-weight:700;}
  .tag.ok {background:#e3f1ee; color:#1c6e61;}

  /* hero */
  .hero {position:relative; overflow:hidden; border-radius:22px; padding:2.3rem 2.4rem 2.1rem;
         background: linear-gradient(120deg, #13294b 0%, #1d3d6b 45%, #2b5a8f 100%); color:#fff;
         box-shadow: 0 12px 32px rgba(19,41,75,.25); margin-bottom: 1.4rem;}
  .hero:after {content:""; position:absolute; right:-90px; top:-120px; width:380px; height:380px;
         border-radius:50%; background: radial-gradient(circle, rgba(217,100,90,.35) 0%, rgba(217,100,90,0) 70%);}
  .hero:before {content:""; position:absolute; right:120px; bottom:-140px; width:260px; height:260px;
         border-radius:50%; background: rgba(255,255,255,.05);}
  .hero .row {display:flex; align-items:center; gap:1rem; position:relative; z-index:1;}
  .hero img {width:58px; height:58px; filter: drop-shadow(0 4px 10px rgba(0,0,0,.18));
         background:#fff; border-radius:16px; padding:3px;}
  .hero .eyebrow {font-size:.78rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; opacity:.9;}
  .hero h1 {color:#fff !important; font-size:2.5rem; margin:.15rem 0 .2rem 0; padding:0; line-height:1.1;}
  .hero p {font-size:1.05rem; opacity:.95; margin:.6rem 0 1rem 0; max-width:720px; position:relative; z-index:1;}
  .hero.compact {padding:1.5rem 2rem 1.3rem; border-radius:18px; margin-bottom:1.2rem;}
  .hero.compact h1 {font-size:1.9rem;}
  .hero.compact img {width:48px; height:48px; border-radius:13px;}
  .hero.compact p {margin:.5rem 0 0 0; font-size:.98rem;}
  .chips {display:flex; flex-wrap:wrap; gap:.5rem; position:relative; z-index:1;}
  .chip {background: rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.3); padding:.3rem .75rem;
         border-radius:99px; font-size:.85rem; font-weight:600; backdrop-filter: blur(4px);}

  /* page header */
  .ph {display:flex; align-items:center; gap:.9rem; margin-bottom:.4rem;}
  .ph img {width:44px; height:44px;}
  .ph h1 {margin:0 !important; padding:0 !important; font-size:2.1rem;}
  .ph-sub {color:#6b7280; font-size:.98rem; margin:.1rem 0 1.2rem 0;}
  .section {font-size:1.15rem; font-weight:800; color:#13294b; margin: 1.6rem 0 .6rem 0; letter-spacing:-.01em;}
  .section span {color:#c8553d;}
  hr {border-color:#eceef3 !important;}
  div[data-testid="stExpander"] details {background:#fff; border-radius:12px;}
</style>
"""

LOGO = ROOT / "assets" / "logo.svg"
WORDMARK = ROOT / "assets" / "wordmark.svg"


@st.cache_data
def _svg_data_uri(path: str) -> str:
    import base64
    return "data:image/svg+xml;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(kicker: str, title: str, subtitle: str | None = None):
    """Same navy banner as the Overview page, in a compact size, for every other page."""
    hero(kicker, title, subtitle or "", [], compact=True)


def hero(eyebrow: str, title: str, body: str, chips: list[str], compact: bool = False):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    chips_div = f'<div class="chips">{chip_html}</div>' if chips else ""
    body_p = f"<p>{body}</p>" if body else ""
    st.markdown(f"""
<div class="hero{' compact' if compact else ''}">
  <div class="row"><img src="{_svg_data_uri(str(LOGO))}"/>
    <div><div class="eyebrow">{eyebrow}</div><h1>{title}</h1></div></div>
  {body_p}
  {chips_div}
</div>""", unsafe_allow_html=True)


def section(text: str, accent: str = ""):
    st.markdown(f'<div class="section">{text} <span>{accent}</span></div>', unsafe_allow_html=True)


def card(title: str, body: str, tag: str | None = None, ok: bool = False, num: str | None = None):
    t = f'<span class="tag{" ok" if ok else ""}">{tag}</span><br>' if tag else ""
    n = f'<div class="num">{num}</div>' if num else ""
    st.markdown(f'<div class="card">{t}{n}<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def chart_card(fig, title: str, caption: str | None = None, height: int | None = None):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if height:
            fig.update_layout(height=height)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        if caption:
            st.caption(caption)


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
