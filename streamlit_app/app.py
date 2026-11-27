import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Airbnb Price Lab", page_icon=str(ROOT / "assets" / "logo.svg"), layout="wide")

from src.app_utils import inject_css  # noqa: E402

inject_css()
st.logo(str(ROOT / "assets" / "wordmark.svg"), icon_image=str(ROOT / "assets" / "logo.svg"), size="large")

pages = {
    "": [st.Page("pages/home.py", title="Overview", icon=":material/space_dashboard:", default=True)],
    "Analysis": [
        st.Page("pages/cleaning.py", url_path="cleaning", title="Data cleaning", icon=":material/cleaning_services:"),
        st.Page("pages/explore.py", url_path="explore", title="Market explorer", icon=":material/travel_explore:"),
        st.Page("pages/drivers.py", url_path="drivers", title="Price drivers", icon=":material/insights:"),
        st.Page("pages/models.py", url_path="models", title="Model comparison", icon=":material/model_training:"),
    ],
    "Tool": [
        st.Page("pages/estimator.py", url_path="estimator", title="Price estimator", icon=":material/calculate:"),
    ],
}
nav = st.navigation(pages)
with st.sidebar:
    st.markdown(
        "<div style='font-size:.82rem;color:#6b7280;line-height:1.6;margin-top:.5rem'>"
        "<b style='color:#1f2430'>Mehreen Ali Gillani</b><br>DATA 602 · CUNY<br>"
        "<a href='https://github.com/mehreengillani/DATA602_FinalProject'>GitHub repo</a> · "
        "<a href='https://www.kaggle.com/datasets/willianoliveiragibin/airbnb-site-hotel'>Kaggle data</a></div>",
        unsafe_allow_html=True)
nav.run()
