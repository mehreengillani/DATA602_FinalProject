import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.app_utils import BLUE, ROOM_COLORS, ROOM_ORDER, SEQ_BLUE, load_clean, money, page_header

df = load_clean()
page_header("Step 2", "Market explorer", "Filter the listings and see how prices shift by city, size and room type.")

# ---- filters in one row ----------------------------------------------------
cities = sorted(df.city.unique())
f1, f2, f3 = st.columns([2.2, 1.6, 1.2])
sel_cities = f1.multiselect("Cities", cities, default=[], placeholder="All cities")
sel_rooms = f2.multiselect("Room type", ROOM_ORDER, default=[], placeholder="All room types")
guests = f3.slider("Guests", 1, 16, (1, 16))
d = df[df.city.isin(sel_cities or cities) & df.room_type.isin(sel_rooms or ROOM_ORDER)
       & df.accommodates.between(*guests)]
if d.empty:
    st.warning("No listings match these filters.")
    st.stop()

k = st.columns(4)
k[0].metric("Listings", f"{len(d):,}")
k[1].metric("Median price", money(d.price.median()))
k[2].metric("Middle 50%", f"{money(d.price.quantile(.25))} – {money(d.price.quantile(.75))}")
k[3].metric("Guest favourites", f"{d.guest_favourite.mean():.0%}")

# ---- median price by city -------------------------------------------------
st.markdown("#### Median nightly price by city")
st.caption("Bars show the median; the thin line spans the middle 50% of listings.")
g = d.groupby("city").price.agg(med="median", q1=lambda s: s.quantile(.25), q3=lambda s: s.quantile(.75),
                                n="size").sort_values("med")
fig = go.Figure(go.Bar(
    y=g.index, x=g.med, orientation="h", marker_color=BLUE,
    error_x=dict(type="data", symmetric=False, array=g.q3 - g.med, arrayminus=g.med - g.q1,
                 color="#888", thickness=1.2, width=0),
    customdata=np.c_[g.q1, g.q3, g.n],
    hovertemplate="<b>%{y}</b><br>Median $%{x:.0f}<br>IQR $%{customdata[0]:.0f}–$%{customdata[1]:.0f}"
                  "<br>%{customdata[2]:,} listings<extra></extra>"))
fig.update_layout(height=max(260, 34 * len(g)), xaxis_title="Nightly price ($)")
st.plotly_chart(fig, use_container_width=True)

# ---- price vs guests by room type -----------------------------------------
a, b = st.columns(2)
with a:
    st.markdown("#### Price rises with capacity")
    t = (d[d.accommodates <= 10].groupby(["room_type", "accommodates"]).price
         .agg(["median", "size"]).reset_index())
    t = t[t["size"] >= 30]
    fig = go.Figure()
    for rt in ROOM_ORDER:
        s = t[t.room_type == rt]
        if len(s) < 2:
            continue
        fig.add_scatter(x=s.accommodates, y=s["median"], name=rt, mode="lines+markers",
                        line=dict(color=ROOM_COLORS[rt], width=2), marker=dict(size=8),
                        customdata=s["size"],
                        hovertemplate=f"<b>{rt}</b><br>%{{x}} guests: $%{{y:.0f}}"
                                      "<br>%{customdata:,} listings<extra></extra>")
    fig.update_layout(height=360, xaxis_title="Guests", yaxis_title="Median price ($)", hovermode="closest")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Points with fewer than 30 listings are hidden.")
with b:
    st.markdown("#### City × room type")
    h = d.pivot_table(index="city", columns="room_type", values="price", aggfunc="median")
    h = h[[c for c in ROOM_ORDER if c in h.columns]]
    n = d.pivot_table(index="city", columns="room_type", values="price", aggfunc="size").reindex_like(h)
    h = h.where(n >= 20)
    h = h.loc[h.mean(axis=1).sort_values().index]
    fig = go.Figure(go.Heatmap(
        z=h.values, x=h.columns, y=h.index, colorscale=SEQ_BLUE, xgap=2, ygap=2,
        text=np.where(np.isnan(h.values), "", np.vectorize(lambda v: f"${v:.0f}" if v == v else "")(h.values)),
        texttemplate="%{text}", customdata=n.values,
        hovertemplate="%{y} · %{x}<br>Median $%{z:.0f}<br>%{customdata:,} listings<extra></extra>",
        colorbar=dict(title="$", thickness=10)))
    fig.update_layout(height=360, xaxis_showgrid=False, yaxis_showgrid=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Blank cells have fewer than 20 listings.")

# ---- distribution ---------------------------------------------------------
st.markdown("#### Price distribution")
fig = go.Figure(go.Histogram(x=np.log(d.price), nbinsx=70, marker_color=BLUE,
                             hovertemplate="%{y:,} listings<extra></extra>"))
ticks = [10, 30, 100, 300, 1000, 3000]
fig.update_xaxes(tickvals=np.log(ticks), ticktext=[f"${t:,}" for t in ticks], title="Nightly price (log scale)")
fig.update_layout(height=260, bargap=0.03)
st.plotly_chart(fig, use_container_width=True)

with st.expander(f"Show the {len(d):,} filtered listings"):
    cols = ["city", "room_type", "price", "accommodates", "bedrooms", "beds", "bathrooms", "reviews",
            "guest_favourite", "host_years", "host_listings"]
    st.dataframe(d[cols].sort_values("price", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Download CSV", d[cols].to_csv(index=False).encode(), "airbnb_filtered.csv", "text/csv")
