import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app_utils import BLUE, ORANGE, ROOM_ORDER, load_clean, load_model, money, page_header, predict

df = load_clean()
bundle = load_model()
page_header("Try it", "Price estimator",
            "Describe a listing and get an estimated nightly price, an 80% range, and how it compares locally.")

cities = sorted(df.city.unique())
left, right = st.columns([1, 1.5], gap="large")
with left:
    with st.container(border=True):
        st.markdown("**The place**")
        city = st.selectbox("City", cities, index=cities.index("New York"))
        room = st.selectbox("Room type", ROOM_ORDER)
        c1, c2 = st.columns(2)
        guests = c1.number_input("Guests", 1, 16, 2)
        bedrooms = c2.number_input("Bedrooms", 0, 10, 1)
        beds = c1.number_input("Beds", 0, 16, 1)
        no_bath = city in {"Munich", "Singapore", "Taipei"}
        baths = c2.number_input("Bathrooms", 0.0, 8.0, 1.0, 0.5, disabled=no_bath,
                                help="Not recorded for this city." if no_bath else None)
        st.markdown("**The host**")
        c3, c4 = st.columns(2)
        reviews = c3.number_input("Reviews", 0, 2000, 20)
        host_years = c4.number_input("Years hosting", 0.0, 16.0, 3.0, 0.5)
        host_listings = c3.number_input("Host's listings", 1, 500, 1)
        response = c4.slider("Response rate", 0, 100, 100, format="%d%%")
        accept = st.slider("Acceptance rate", 0, 100, 95, format="%d%%")
        fav = st.toggle("Guest favourite badge", False)
        fast = st.toggle("Replies within a day", True)


def make_row(**kw):
    base = dict(city=city, room_type=room, accommodates=guests, bedrooms=bedrooms, beds=beds,
                bathrooms=np.nan if no_bath else baths, reviews=reviews, host_listings=host_listings,
                host_years=host_years, response_rate=response / 100, acceptance_rate=accept / 100,
                replies_within_day=float(fast), guest_favourite=int(fav), host_verified=1)
    base.update(kw)
    r = pd.DataFrame([base])
    r["is_spacious"] = ((r.bedrooms >= 2) & (r.bathrooms.fillna(0) >= 2)).astype(int)
    r["beds_per_guest"] = r.beds / r.accommodates.clip(lower=1)
    r["host_reliability"] = r.response_rate * r.acceptance_rate
    r["is_multi_host"] = (r.host_listings > 5).astype(int)
    return r


p = predict(bundle, make_row()).iloc[0]
peers = df[(df.city == city) & (df.room_type == room)]
pct = (peers.price < p["median"]).mean() if len(peers) else np.nan

with right:
    k = st.columns(3)
    k[0].metric("Estimated price / night", money(p["median"]))
    k[1].metric("80% range", f"{money(p.q10)} – {money(p.q90)}")
    k[2].metric("Local percentile", f"{pct * 100:.0f}th" if pct == pct else "n/a",
                help=f"Share of {room.lower()} listings in {city} priced below this estimate.")

    if len(peers) >= 20:
        fig = go.Figure(go.Histogram(x=np.log(peers.price), nbinsx=50, marker_color="#c9d9ee",
                                     hovertemplate="%{y:,} listings<extra></extra>", name="Listings"))
        fig.add_vrect(x0=np.log(p.q10), x1=np.log(p.q90), fillcolor=BLUE, opacity=.10, line_width=0)
        fig.add_vline(x=np.log(p["median"]), line_color=BLUE, line_width=2.5,
                      annotation_text=f"Your estimate {money(p['median'])}", annotation_position="top")
        ticks = [10, 30, 100, 300, 1000, 3000]
        fig.update_xaxes(tickvals=np.log(ticks), ticktext=[f"${t:,}" for t in ticks],
                         title=f"{room} prices in {city} ({len(peers):,} listings)")
        fig.update_layout(height=300, bargap=0.03, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"Only {len(peers)} {room.lower()} listings in {city}, too few to compare against.")

    st.markdown("**What would move the price?**")
    tweaks = [
        ("+1 guest", dict(accommodates=guests + 1)),
        ("+1 bedroom", dict(bedrooms=bedrooms + 1, beds=beds + 1)),
        ("+1 bathroom", dict(bathrooms=(np.nan if no_bath else baths + 1))),
        ("Entire place instead", dict(room_type="Entire home/apt")),
        ("Guest favourite badge", dict(guest_favourite=1)),
        ("+50 reviews", dict(reviews=reviews + 50)),
    ]
    rows = pd.concat([make_row(**kw) for _, kw in tweaks])
    deltas = predict(bundle, rows)["median"].to_numpy() - p["median"]
    t = pd.DataFrame({"change": [n for n, _ in tweaks], "delta": deltas})
    t = t[~((t.change == "Entire place instead") & (room == "Entire home/apt"))]
    t = t[~((t.change == "+1 bathroom") & no_bath)]
    t = t[~((t.change == "Guest favourite badge") & fav)]
    t = t.sort_values("delta")
    fig = go.Figure(go.Bar(y=t.change, x=t.delta, orientation="h",
                           marker_color=[BLUE if v >= 0 else ORANGE for v in t.delta],
                           text=[f"{v:+,.0f}" for v in t.delta], textposition="outside",
                           hovertemplate="%{y}: %{x:+$,.0f}/night<extra></extra>"))
    span = max(10, t.delta.abs().max() * 1.3)
    fig.update_layout(height=280, xaxis_title="Change in estimated price ($/night)", xaxis_range=[-span, span])
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Model estimates from the Kaggle listing snapshot; they reflect association, not a guarantee. "
               "Photos, description, exact location and season aren't in the data.")
