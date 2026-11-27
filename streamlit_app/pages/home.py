import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app_utils import (AQUA, BLUE, ORANGE, YELLOW, card, chart_card, hero,
                           load_clean, load_json, money, section)

df = load_clean()
m = load_json("metrics.json")
best = m["models"]["Hist gradient boosting"]
imp = pd.DataFrame(load_json("importance.json")).set_index("feature").importance.clip(lower=0)
HOST = ["response_rate", "acceptance_rate", "replies_within_day", "host_reliability", "host_verified",
        "is_multi_host", "host_listings", "host_years"]
host_share = imp[HOST].sum() / imp.sum()
core_share = imp[["city", "accommodates", "room_type"]].sum() / imp.sum()
city_med = (df[(df.room_type == "Entire home/apt") & (df.accommodates == 2)]
            .groupby("city").price.median().sort_values())
AREA_COLORS = {"North America": BLUE, "Europe": ORANGE, "Asia": AQUA, "Oceania": YELLOW}
AREA_ORDER = list(AREA_COLORS)
city_area = df.groupby("city").area.first()

hero("DATA 602 · Final project, revisited",
     "What sets the price of an Airbnb night?",
     "An end-to-end look at 80,000+ listings in 11 cities: cleaning a messy public dataset, finding what really "
     "drives nightly prices, and turning it into a model a host could use.",
     [f"{len(df):,} listings", f"{df.city.nunique()} cities", f"{df.area.nunique()} continents",
      f"{df.host_id.nunique():,} hosts", "Gradient boosting · grouped CV"])

k = st.columns(4)
k[0].metric("Median nightly price", money(df.price.median()))
k[1].metric("Entire homes", f"{(df.room_type == 'Entire home/apt').mean():.0%}")
k[2].metric("Guest favourites", f"{df.guest_favourite.mean():.0%}")
k[3].metric("Model error (median)", f"±{best['median_ape']:.0%}",
            help="Median absolute percentage error on hosts the model never saw (grouped 5-fold CV).")

# ---------------------------------------------------------------------------
section("Market at a glance", "· the dataset")

c1, c2 = st.columns(2)
with c1:
    cnt = df.groupby("city").size().sort_values()
    fig = go.Figure(go.Bar(
        y=cnt.index, x=cnt.values, orientation="h",
        marker=dict(color=[AREA_COLORS[city_area[c]] for c in cnt.index], cornerradius=4),
        customdata=[city_area[c] for c in cnt.index],
        hovertemplate="<b>%{y}</b> · %{customdata}<br>%{x:,} listings<extra></extra>", showlegend=False))
    for a in AREA_ORDER:  # legend entries
        fig.add_bar(x=[None], y=[None], name=a, marker_color=AREA_COLORS[a], orientation="h")
    fig.update_layout(xaxis_title="Listings", barmode="overlay")
    chart_card(fig, "Where the listings are", "Coloured by continent.", height=380)
with c2:
    ppg = (df.assign(ppg=df.price / df.accommodates.clip(lower=1))
           .groupby("city").ppg.median().sort_values())
    fig = go.Figure(go.Bar(
        y=ppg.index, x=ppg.values, orientation="h",
        marker=dict(color=[AREA_COLORS[city_area[c]] for c in ppg.index], cornerradius=4),
        text=[f"${v:.0f}" for v in ppg.values], textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>$%{x:.0f} per guest per night<extra></extra>", showlegend=False))
    for a in AREA_ORDER:
        fig.add_bar(x=[None], y=[None], name=a, marker_color=AREA_COLORS[a], orientation="h")
    fig.update_layout(xaxis_title="Median price per guest ($)", barmode="overlay",
                      xaxis_range=[0, ppg.max() * 1.18])
    chart_card(fig, "What a guest pays per night", "Nightly price ÷ guests the listing sleeps.", height=380)

c3, c4 = st.columns(2)
with c3:
    ent = (df.room_type == "Entire home/apt").groupby(df.city).mean().sort_values()
    fig = go.Figure(go.Bar(
        y=ent.index, x=ent.values, orientation="h", marker=dict(color=BLUE, cornerradius=4),
        text=[f"{v:.0%}" for v in ent.values], textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:.0%} entire homes<extra></extra>"))
    fig.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, 1.05])
    chart_card(fig, "How often you get the whole place",
               "Share of listings that are entire homes/apartments. Tokyo and Sydney are ~80%; "
               "Hong Kong and Singapore are under half, with private rooms making up most of the rest.",
               height=380)
with c4:
    t = (df[df.bedrooms.between(0, 5)].groupby(["area", "bedrooms"]).price.median().reset_index())
    fig = go.Figure()
    for a in AREA_ORDER:
        s = t[t.area == a]
        fig.add_scatter(x=s.bedrooms, y=s.price, name=a, mode="lines+markers",
                        line=dict(color=AREA_COLORS[a], width=2.5), marker=dict(size=9, line=dict(color="white", width=2)),
                        hovertemplate=f"<b>{a}</b><br>%{{x}} bedrooms: $%{{y:.0f}}<extra></extra>")
    fig.update_layout(xaxis_title="Bedrooms (0 = studio / not listed)", yaxis_title="Median price ($)",
                      xaxis=dict(dtick=1))
    chart_card(fig, "Each bedroom adds to the price", "Median nightly price by bedroom count and continent.",
               height=380)

with st.container(border=True):
    st.markdown("**Nightly price distribution by continent**")
    fig = go.Figure()
    ticks = [10, 30, 100, 300, 1000, 3000]
    for a in AREA_ORDER:
        s = df[df.area == a]
        fig.add_violin(x=np.log(s.price), y=[a] * len(s), name=a, orientation="h", side="positive",
                       line_color=AREA_COLORS[a], fillcolor=AREA_COLORS[a], opacity=.55, width=1.6,
                       points=False, meanline_visible=True, hoverinfo="skip", showlegend=False)
    fig.update_xaxes(tickvals=np.log(ticks), ticktext=[f"${x:,}" for x in ticks], title="Nightly price (log scale)")
    fig.update_layout(height=330, violingap=0, yaxis=dict(categoryorder="array", categoryarray=AREA_ORDER[::-1]))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    med = df.groupby("area").price.median()
    st.caption(" · ".join(f"{a}: median {money(med[a])}" for a in AREA_ORDER))

# ---------------------------------------------------------------------------
section("Headline findings")
a, b, cc = st.columns(3)
with a:
    card("Location, capacity and room type",
         f"City, number of guests and whether it's the whole place carry {core_share:.0%} of the model's "
         "importance. Bedrooms and bathrooms add a little on top of guest count.", num=f"{core_share:.0%}")
with b:
    card("Location is a multiplier",
         f"A 2-guest entire place has a median of {money(city_med.iloc[-1])} in {city_med.index[-1]} vs "
         f"{money(city_med.iloc[0])} in {city_med.index[0]}. Top: {', '.join(city_med.index[-3:][::-1])}. "
         f"Bottom: {', '.join(city_med.index[:3])}.", num=f"{city_med.iloc[-1] / city_med.iloc[0]:.1f}×")
with cc:
    card("Host behaviour is a minor factor",
         f"All host features together (response and acceptance rates, tenure, listing count, badges) account "
         f"for about {host_share:.0%} of importance. Guest favourites are priced higher in raw comparisons, but "
         "the badge adds little once size and location are known.", num=f"{host_share:.0%}")

section("What changed from the first version")
st.caption("Re-reading the semester notebooks turned up a few issues. Fixing them made the results more honest "
           "(slightly lower headline R², but no longer inflated).")
r1 = st.columns(3)
with r1[0]:
    card("Prices with commas were thrown away",
         "Prices like <code>22,857</code> became NaN on parsing, so ~23% of prices "
         "(87–99% of Tokyo, Hong Kong and Taipei) were <i>imputed</i> rather than read. Now parsed correctly.",
         tag="Bug fixed")
with r1[1]:
    card("The target was imputed",
         "Imputed prices are group medians, which a model can predict almost perfectly, inflating R². "
         "Rows without a price are now dropped from modelling.", tag="Leakage fixed")
with r1[2]:
    card("Same host in train and test",
         "Hosts with many near-identical listings let the model memorise. Models are now scored with "
         "GroupKFold on host_id.", tag="Evaluation fixed")
st.write("")
r2 = st.columns(3)
with r2[0]:
    card("Room type was a number", "Codes 1–4 were fed in as if 'hotel room' (4) > 'entire home' (3). "
         "Now decoded and treated as categories. Sydney's region is also corrected to Oceania.", tag="Fixed")
with r2[1]:
    card("Log-price target", f"Price is right-skewed (skew ≈ {df.price.skew():.0f}). Modelling log(price) "
         "handles this without capping, and errors are reported in dollars and percent.", tag="Improved", ok=True)
with r2[2]:
    card("Price ranges, not just a number", "Quantile models give a calibrated 80% range for every estimate, "
         "which is more useful to a host than a single figure.", tag="New", ok=True)

st.write("")
with st.container(border=True):
    l, r = st.columns([3, 1])
    l.markdown("**Try the model.** Describe a listing and get an estimated nightly price, a calibrated range "
               "and what would move it.")
    if r.button("Open the price estimator →", type="primary", use_container_width=True):
        st.switch_page("pages/estimator.py")
