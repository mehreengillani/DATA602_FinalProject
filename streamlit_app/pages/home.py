import streamlit as st

import pandas as pd

from src.app_utils import card, load_clean, load_json, money, page_header

df = load_clean()
m = load_json("metrics.json")
imp = pd.DataFrame(load_json("importance.json")).set_index("feature").importance.clip(lower=0)
HOST = ["response_rate", "acceptance_rate", "replies_within_day", "host_reliability", "host_verified",
        "is_multi_host", "host_listings", "host_years"]
host_share = imp[HOST].sum() / imp.sum()
core_share = imp[["city", "accommodates", "room_type"]].sum() / imp.sum()
city_med = (df[(df.room_type == "Entire home/apt") & (df.accommodates == 2)]
            .groupby("city").price.median().sort_values())
best = m["models"]["Hist gradient boosting"]

page_header("DATA 602 · Final project, revisited",
            "What sets the price of an Airbnb night?",
            "80,000+ listings across 11 cities. A cleaned-up, re-modelled version of my first-semester project.")

c = st.columns(4)
c[0].metric("Listings analysed", f"{len(df):,}")
c[1].metric("Cities", df.city.nunique())
c[2].metric("Median nightly price", money(df.price.median()))
c[3].metric("Model error (median)", f"±{best['median_ape']:.0%}",
            help="Median absolute percentage error on hosts the model never saw (grouped 5-fold CV).")

st.markdown("#### Research question")
st.markdown(
    "> What are the key determinants of Airbnb listing prices, and can a model built on property, "
    "location and host features help hosts price a listing?")

st.markdown("#### Headline findings")
a, b, cc = st.columns(3)
with a:
    card("Location, capacity and room type",
         f"City, number of guests and whether it's the whole place carry about {core_share:.0%} of the "
         "model's importance. Bedrooms and bathrooms add a little on top of guest count.")
with b:
    card("Location is a multiplier",
         f"A 2-guest entire place has a median of {money(city_med.iloc[-1])} in {city_med.index[-1]} vs "
         f"{money(city_med.iloc[0])} in {city_med.index[0]}. Top: {', '.join(city_med.index[-3:][::-1])}. "
         f"Bottom: {', '.join(city_med.index[:3])}.")
with cc:
    card("Host behaviour is a minor factor",
         f"All host features together (response and acceptance rates, tenure, listing count, badges) "
         f"account for about {host_share:.0%} of importance. Guest favourites are priced higher in raw "
         "comparisons, but the badge adds little once size and location are known.")

st.markdown("#### What changed from the first version")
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
r2 = st.columns(3)
with r2[0]:
    card("Room type was a number", "Codes 1–4 were fed in as if 'hotel room' (4) > 'entire home' (3). "
         "Now decoded and treated as categories.", tag="Fixed")
with r2[1]:
    card("Log-price target", f"Price is right-skewed (skew ≈ {df.price.skew():.0f}). Modelling log(price) handles this "
         "without capping, and errors are reported in dollars and percent.", tag="Improved", ok=True)
with r2[2]:
    card("Price ranges, not just a number", "Quantile models give an 80% range for every estimate, "
         "which is more useful to a host than a single figure.", tag="New", ok=True)

st.divider()
st.markdown("Use the pages on the left to follow the analysis, or jump to the **Price estimator** to try it.")
