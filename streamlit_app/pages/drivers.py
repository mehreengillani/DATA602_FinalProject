import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app_utils import (BLUE, GREY, ORANGE, ROOM_ORDER, load_clean, load_json, load_model, page_header,
                           predict, typical_listing)

df = load_clean()
imp = pd.DataFrame(load_json("importance.json"))
bundle = load_model()

page_header("Step 3", "What drives price",
            "Feature importance from the gradient-boosting model, plus what-if curves that hold everything else fixed.")

LABELS = {
    "room_type": "Room type", "city": "City", "accommodates": "Guests", "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms", "beds": "Beds", "reviews": "Number of reviews", "host_listings": "Host's listing count",
    "host_years": "Host tenure (years)", "response_rate": "Host response rate", "acceptance_rate": "Host acceptance rate",
    "replies_within_day": "Replies within a day", "guest_favourite": "Guest favourite badge",
    "host_verified": "Host verified", "is_spacious": "Spacious (2+ bed, 2+ bath)", "beds_per_guest": "Beds per guest",
    "host_reliability": "Host reliability score", "is_multi_host": "Multi-listing host (>5)",
}
HOST = {"response_rate", "acceptance_rate", "replies_within_day", "host_reliability", "host_verified",
        "is_multi_host", "host_listings", "host_years"}

# ---- importance -----------------------------------------------------------
st.markdown("#### Permutation importance")
st.caption("How much R² (log price) drops on unseen hosts when one feature is shuffled. "
           "Orange = host-behaviour features.")
imp = imp.sort_values("importance")
imp["label"] = imp.feature.map(LABELS)
fig = go.Figure(go.Bar(
    y=imp.label, x=imp.importance, orientation="h",
    marker_color=[ORANGE if f in HOST else BLUE for f in imp.feature],
    error_x=dict(type="data", array=imp["std"], color="#888", thickness=1, width=0),
    hovertemplate="%{y}: −%{x:.3f} R²<extra></extra>"))
fig.update_layout(height=520, xaxis_title="Drop in R² when shuffled")
st.plotly_chart(fig, use_container_width=True)

host_share = imp[imp.feature.isin(HOST)].importance.clip(lower=0).sum() / imp.importance.clip(lower=0).sum()
top3 = imp.sort_values("importance", ascending=False).label.head(3).tolist()
st.info(f"**{', '.join(top3)}** are the strongest signals. All host-behaviour features together account for "
        f"about **{host_share:.0%}** of total importance.")

st.divider()

# ---- city premium ---------------------------------------------------------
st.markdown("#### Same listing, different city")
c1, c2 = st.columns([1, 2.4])
with c1:
    rt = st.selectbox("Room type", ROOM_ORDER[:2], index=0)
    g = st.slider("Guests", 1, 8, 2, key="city_guests")
    br = st.slider("Bedrooms", 0, 4, 1, key="city_bed")
    st.caption("Each city's 'typical' listing of this type is used for the remaining features "
               "(reviews, host tenure, etc.), with guests and bedrooms set as chosen.")
rows = pd.concat([typical_listing(df, c, rt, accommodates=g, bedrooms=br, beds=max(1, br)) for c in
                  sorted(df.city.unique())])
p = predict(bundle, rows).assign(city=rows.city.values).sort_values("median")
with c2:
    fig = go.Figure()
    fig.add_bar(y=p.city, x=p["median"], orientation="h", marker_color=BLUE, name="Estimate",
                error_x=dict(type="data", symmetric=False, array=p.q90 - p["median"],
                             arrayminus=p["median"] - p.q10, color="#888", thickness=1.2, width=0),
                customdata=np.c_[p.q10, p.q90],
                hovertemplate="<b>%{y}</b><br>$%{x:.0f} (80%: $%{customdata[0]:.0f}–$%{customdata[1]:.0f})"
                              "<extra></extra>")
    fig.update_layout(height=420, xaxis_title=f"Estimated nightly price ($) — {rt.lower()}, {g} guests, "
                                              f"{br} bedroom{'s' if br != 1 else ''}")
    st.plotly_chart(fig, use_container_width=True)
hi, lo = p.iloc[-1], p.iloc[0]
st.caption(f"{hi.city} comes out about {hi['median'] / lo['median']:.1f}× {lo.city} for the same spec. "
           "The thin lines are the model's 80% range.")

st.divider()

# ---- what-if --------------------------------------------------------------
st.markdown("#### What-if curve")
w1, w2, w3 = st.columns(3)
city = w1.selectbox("City", sorted(df.city.unique()), index=sorted(df.city.unique()).index("New York"))
rt2 = w2.selectbox("Room type ", ROOM_ORDER[:2])
feat = w3.selectbox("Vary", ["accommodates", "bedrooms", "bathrooms", "reviews", "host_years",
                             "response_rate", "guest_favourite"], format_func=LABELS.get)
grids = {"accommodates": np.arange(1, 11), "bedrooms": np.arange(0, 6), "bathrooms": np.arange(0.5, 4.5, .5),
         "reviews": np.array([0, 1, 3, 5, 10, 20, 40, 75, 150, 300]), "host_years": np.arange(0, 15),
         "response_rate": np.linspace(0, 1, 11), "guest_favourite": np.array([0, 1])}
base = typical_listing(df, city, rt2)
grid = grids[feat]
rows = pd.concat([base.assign(**{feat: v}) for v in grid])
if feat == "accommodates":
    rows["beds"] = np.maximum(1, np.ceil(rows.accommodates / 2))
rows["beds_per_guest"] = rows.beds / rows.accommodates.clip(lower=1)
rows["is_spacious"] = ((rows.bedrooms >= 2) & (rows.bathrooms.fillna(0) >= 2)).astype(int)
rows["host_reliability"] = rows.response_rate * rows.acceptance_rate
pp = predict(bundle, rows)
fig = go.Figure()
fig.add_scatter(x=np.r_[grid, grid[::-1]], y=np.r_[pp.q90, pp.q10[::-1]], fill="toself",
                fillcolor="rgba(37,125,224,.12)", line=dict(width=0), hoverinfo="skip", name="80% range")
fig.add_scatter(x=grid, y=pp["median"], mode="lines+markers", line=dict(color=BLUE, width=2),
                marker=dict(size=8), name="Estimate",
                hovertemplate=f"{LABELS[feat]} = %{{x}}<br>$%{{y:.0f}}<extra></extra>")
fig.update_layout(height=360, xaxis_title=LABELS[feat], yaxis_title="Estimated nightly price ($)")
st.plotly_chart(fig, use_container_width=True)
if city in {"Munich", "Singapore", "Taipei"} and feat == "bathrooms":
    st.warning(f"{city} has no bathroom data, so this curve is borrowed from other cities.")

st.divider()

# ---- raw host comparisons -------------------------------------------------
st.markdown("#### Host signals, raw data")
st.caption("Median price within the same city and room type, so the comparison isn't driven by mix.")
rows = []
for col, lab in [("guest_favourite", "Guest favourite"), ("replies_within_day", "Replies within a day"),
                 ("is_multi_host", "Host has >5 listings")]:
    t = df.dropna(subset=[col]).groupby(["city", "room_type", col]).price.median().unstack(col).dropna()
    rows.append({"Signal": lab, "Median within-group difference":
                 f"{(t[1] / t[0] - 1).median():+.0%}", "Groups compared": len(t)})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
