import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Airbnb Price Lab", page_icon="🏠", layout="wide")

pages = [
    st.Page("pages/home.py", title="Overview", icon=":material/home:", default=True),
    st.Page("pages/cleaning.py", url_path="cleaning", title="Data cleaning", icon=":material/cleaning_services:"),
    st.Page("pages/explore.py", url_path="explore", title="Market explorer", icon=":material/travel_explore:"),
    st.Page("pages/drivers.py", url_path="drivers", title="Price drivers", icon=":material/insights:"),
    st.Page("pages/models.py", url_path="models", title="Model comparison", icon=":material/model_training:"),
    st.Page("pages/estimator.py", url_path="estimator", title="Price estimator", icon=":material/calculate:"),
]
nav = st.navigation(pages)
with st.sidebar:
    st.caption("DATA 602 final project · Mehreen Ali Gillani  \n"
               "[GitHub repo](https://github.com/mehreengillani/DATA602_FinalProject) · "
               "[Kaggle data](https://www.kaggle.com/datasets/willianoliveiragibin/airbnb-site-hotel)")
nav.run()
