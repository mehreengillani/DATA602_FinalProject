import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app_utils import BLUE, GREY, ORANGE, load_holdout, load_json, page_header

m = load_json("metrics.json")
hold = load_holdout()

page_header("Step 4", "Model comparison",
            "Every score here is on hosts the model never saw during training (5-fold GroupKFold on host_id).")

# ---- leaderboard ----------------------------------------------------------
res = pd.DataFrame(m["models"]).T
res = res.sort_values("r2_log")
st.markdown("#### Leaderboard")
a, b = st.columns([1, 1.25])
with a:
    colors = [BLUE if n == "Hist gradient boosting" else GREY for n in res.index]
    fig = go.Figure(go.Bar(y=res.index, x=res.r2_log, orientation="h", marker_color=colors,
                           text=[f"{v:.3f}" for v in res.r2_log], textposition="outside",
                           customdata=np.c_[res.mae_dollar, res.median_ape],
                           hovertemplate="<b>%{y}</b><br>R² (log) %{x:.3f}<br>MAE $%{customdata[0]:.0f}"
                                         "<br>Median error %{customdata[1]:.0%}<extra></extra>"))
    fig.update_layout(height=280, xaxis_title="R² on log price (higher is better)", xaxis_range=[0, .75])
    st.plotly_chart(fig, use_container_width=True)
with b:
    tbl = res[::-1][["r2_log", "mae_dollar", "median_ape", "within_25pct"]].rename(columns={
        "r2_log": "R² (log)", "mae_dollar": "MAE ($)", "median_ape": "Median % error",
        "within_25pct": "Within ±25%", "fit_seconds": "CV time (s)"})
    st.dataframe(tbl.style.format({"R² (log)": "{:.3f}", "MAE ($)": "${:.0f}", "Median % error": "{:.0%}",
                                   "Within ±25%": "{:.0%}"}),
                 use_container_width=True)
    st.caption("HistGB and random forest are tied on accuracy. HistGB is kept because it trains ~2× faster, "
               "handles missing values and categories natively, and supports quantile loss for price ranges.")

st.divider()

# ---- v1 vs v2 -------------------------------------------------------------
st.markdown("#### Why the headline R² went from 0.63 to 0.59 — and why that's better")
v = m["v1_style_correct_parsing"]
steps = pd.DataFrame([
    ("v1 as presented", m["v1_reported"]["HistGB"], "Imputed prices, random split, $ capped at p99"),
    ("Fix price parsing, drop imputed targets", v["random_split"], "Same model and split, real prices only"),
    ("Split by host", v["group_split"], "No host in both train and test"),
], columns=["Step", "R2", "What changed"])
c1, c2 = st.columns([1.3, 1])
with c1:
    fig = go.Figure(go.Bar(x=steps.Step, y=steps.R2, marker_color=[GREY, BLUE, BLUE],
                           text=[f"{r:.3f}" for r in steps.R2], textposition="outside",
                           customdata=steps["What changed"],
                           hovertemplate="<b>%{x}</b><br>R² $%{y:.3f}<br>%{customdata}<extra></extra>"))
    fig.update_layout(height=320, yaxis_title="R² on capped $ price", yaxis_range=[0, .72])
    st.plotly_chart(fig, use_container_width=True)
with c2:
    st.markdown(f"""
- **Imputed targets are easy targets.** In v1, ~23% of prices were filled with the median of their
  city/room/guests group, which the model can reproduce almost exactly. Removing them costs
  **{m['v1_reported']['HistGB'] - v['random_split']:.3f}** R².
- **Host leakage.** Many hosts list several near-identical units. With a random split the model
  sees a host's other listings during training. Splitting by host costs another
  **{v['random_split'] - v['group_split']:.3f}**.
- On the improved log-price setup the same leak is worth
  **{m['random_split_histgb']['r2_log'] - m['models']['Hist gradient boosting']['r2_log']:.3f}** R²
  ({m['random_split_histgb']['r2_log']:.3f} random vs {m['models']['Hist gradient boosting']['r2_log']:.3f} grouped).

The lower number is the one to trust for a *new* host pricing a listing.
""")

with st.expander("Original v1 results (as reported in the presentation)"):
    st.dataframe(pd.Series(m["v1_reported"], name="R² ($, random split)").sort_values(ascending=False),
                 use_container_width=True)
    st.caption("KNN and SVM were trained on unscaled features in v1 (and SVM on a 5,000-row sample with a "
               "linear kernel), so their low scores partly reflect setup rather than the algorithm.")

st.divider()

# ---- diagnostics ----------------------------------------------------------
st.markdown("#### Out-of-fold predictions")
c1, c2 = st.columns(2)
with c1:
    s = hold.sample(min(5000, len(hold)), random_state=0)
    fig = go.Figure()
    fig.add_scatter(x=s.price, y=s.pred_histgb, mode="markers", marker=dict(size=5, color=BLUE, opacity=.25),
                    customdata=np.c_[s.city, s.room_type],
                    hovertemplate="%{customdata[0]} · %{customdata[1]}<br>Actual $%{x:.0f}<br>"
                                  "Predicted $%{y:.0f}<extra></extra>", name="Listing")
    fig.add_scatter(x=[10, 5000], y=[10, 5000], mode="lines", line=dict(color="#444", dash="dash", width=1.5),
                    hoverinfo="skip", name="Perfect")
    ticks = [10, 30, 100, 300, 1000, 3000]
    fig.update_xaxes(type="log", tickvals=ticks, ticktext=[f"${t:,}" for t in ticks], title="Actual price")
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"${t:,}" for t in ticks], title="Predicted price")
    fig.update_layout(height=380, showlegend=False, title="Actual vs predicted (5,000 sampled listings)")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    hold["ape"] = (hold.pred_histgb - hold.price).abs() / hold.price
    e = hold.groupby("city").ape.median().sort_values()
    fig = go.Figure(go.Bar(y=e.index, x=e.values, orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: %{x:.0%} median error<extra></extra>"))
    fig.update_layout(height=380, xaxis_tickformat=".0%", title="Median % error by city",
                      xaxis_title="Median absolute % error")
    st.plotly_chart(fig, use_container_width=True)

st.caption(f"80% price ranges: raw quantile models covered only {m['interval_80_raw_coverage']:.0%} of "
           f"unseen hosts' prices, so the ranges are widened by conformal calibration; calibrated coverage on "
           f"another held-out fold is **{m['interval_80_coverage']:.0%}** (target 80%). The top of a typical "
           f"range is about {m['interval_80_median_ratio']:.1f}× the bottom, "
           "which says as much about the data as the model: listing text, photos, exact location and "
           "seasonality aren't in this dataset.")
