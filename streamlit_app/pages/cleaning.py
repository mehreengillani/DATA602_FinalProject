import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app_utils import BLUE, GREY, ORANGE, load_clean, load_json, page_header

df = load_clean()
log = load_json("cleaning_log.json")

page_header("Step 1", "Data cleaning",
            "From 86,186 raw rows to a modelling-ready table, and the parsing bug that changed the results.")

# ---- funnel ---------------------------------------------------------------
steps = [
    ("Raw listings", log["raw_rows"]),
    ("Exact duplicates removed", log["raw_rows"] - log["exact_duplicates_removed"]),
    ("Rows without a price dropped", log["raw_rows"] - log["exact_duplicates_removed"] - log["rows_missing_price"]),
    (f"Prices outside ${log['price_outliers_removed']['floor']}–${log['price_outliers_removed']['ceiling']:,} removed",
     log["clean_rows"]),
]
c1, c2 = st.columns([1.1, 1])
with c1:
    st.markdown("#### Rows kept at each step")
    fig = go.Figure(go.Bar(x=[s[1] for s in steps], y=[s[0] for s in steps], orientation="h",
                           marker_color=BLUE, text=[f"{s[1]:,}" for s in steps], textposition="inside",
                           insidetextanchor="end", textfont_color="white",
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=260, xaxis_title=None, xaxis_range=[0, log["raw_rows"] * 1.02])
    st.plotly_chart(fig, use_container_width=True)
with c2:
    st.markdown("#### Cleaning decisions")
    st.markdown(f"""
- **Decimal commas parsed everywhere**: price, bathrooms, response and acceptance rates.
- **{log['exact_duplicates_removed']:,} exact duplicates** removed (all columns identical except the row id).
  The first version removed 5,144 rows *after* dropping name and other columns, so it may also have
  removed distinct listings that happened to share the same features.
- **Target never imputed**: {log['rows_missing_price']:,} rows without a price are left out of modelling.
- **`consumer` dropped**: it's a rating that only exists for North American listings ({log['consumer_missing']:.0%} missing).
- **`bathrooms = 0` treated as missing**: Munich, Singapore and Taipei report 0 for every listing.
- **`host since` kept** as host tenure in years.
- **Sydney's region corrected**: the source labels its {log.get('sydney_area_fixed', 0):,} listings as North America; they're now Oceania.
""")

st.divider()

# ---- the parsing bug -------------------------------------------------------
st.markdown("#### The parsing bug: prices with decimal commas")
st.markdown(
    f"`pd.to_numeric(price, errors='coerce')` turns `'22,857'` into NaN. That made price look "
    f"**{log['price_missing_naive_parse']:.1%} missing** when only **{log['price_missing_true']:.1%}** really was. "
    "The missing prices were concentrated in Asian cities and were filled with group medians, which pulled "
    "those cities' averages around and gave the model easy-to-predict targets.")
naive = pd.Series(log["price_missing_by_city_naive"]).sort_values()
true_missing = pd.Series(log["price_missing_by_city_true"]).reindex(naive.index)
fig = go.Figure()
fig.add_bar(y=naive.index, x=naive.values, name="Looked missing (v1 parsing)", orientation="h", marker_color=ORANGE,
            hovertemplate="%{y}: %{x:.0%}<extra>v1 parsing</extra>")
fig.add_bar(y=naive.index, x=true_missing.values, name="Actually missing", orientation="h", marker_color=BLUE,
            hovertemplate="%{y}: %{x:.0%}<extra>actual</extra>")
fig.update_layout(barmode="group", height=420, xaxis_tickformat=".0%", bargroupgap=0.08)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---- skew -----------------------------------------------------------------
st.markdown("#### Why model log(price)")
a, b = st.columns(2)
with a:
    fig = go.Figure(go.Histogram(x=df.price, nbinsx=120, marker_color=GREY,
                                 hovertemplate="$%{x}: %{y:,} listings<extra></extra>"))
    fig.update_layout(title=f"Price, skew {df.price.skew():.1f}", height=300, xaxis_title="Nightly price ($)",
                      bargap=0.02)
    st.plotly_chart(fig, use_container_width=True)
with b:
    fig = go.Figure(go.Histogram(x=df.log_price, nbinsx=80, marker_color=BLUE,
                                 hovertemplate="log price %{x:.2f}: %{y:,}<extra></extra>"))
    ticks = [10, 30, 100, 300, 1000, 3000]
    fig.update_xaxes(tickvals=np.log(ticks), ticktext=[f"${t:,}" for t in ticks], title="Nightly price (log scale)")
    fig.update_layout(title=f"log(price), skew {df.log_price.skew():.2f}", height=300, bargap=0.02)
    st.plotly_chart(fig, use_container_width=True)
st.caption("The first version capped price at the 99th percentile ($1,296). Capping changes the target itself; "
           "a log target keeps every real price and stops a few $5,000 listings from dominating the loss.")

with st.expander("Preview the cleaned table"):
    st.dataframe(df.head(200), use_container_width=True, hide_index=True)
    st.download_button("Download cleaned CSV", df.to_csv(index=False).encode(), "airbnb_clean_v2.csv", "text/csv")
