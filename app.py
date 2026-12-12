import streamlit as st
from pathlib import Path

from hero import hero

st.set_page_config(page_title="Pharma Analytics Portfolio", page_icon="💊", layout="wide")

HERE = Path(__file__).resolve().parent

hero("💊 Pharma Analytics Portfolio",
     "Laxmikant Pendam · Data Analyst / Data Scientist · Pharma domain focus",
     "cover_banner.jpg", height=230)

st.markdown(
    """
Interactive demos of my pharma-related analytics and ML projects.
Open any project below or from the **sidebar**.

> ℹ️ All demos use **sample / public data** (real pharma company data is confidential).
> The goal is to show *how* I would analyse your data, not to report real numbers.
"""
)

PROJECTS = [
    ("cover_sales.jpg", "1 · Sales & Inventory Dashboard",
     "KPIs, regional sales, monthly trend, **expired-stock revenue loss** and distributor ranking.",
     "Python · SQL · Power BI → Streamlit", "pages/1_Sales_Inventory_Dashboard.py", "Open dashboard", "📊"),
    ("cover_forecasting.jpg", "2 · Pharma Sales Forecasting",
     "Monthly drug sales 1991–2008: why plain Linear Regression fails, and models that capture seasonality.",
     "Linear Regression · Holt-Winters · Time series", "pages/2_Sales_Forecasting.py", "Open forecasting", "📈"),
    ("cover_cardiac.jpg", "3 · Cardiac Disease Prediction",
     "Logistic Regression heart-disease risk with an adjustable decision threshold.",
     "Logistic Regression · Classification", "pages/3_Cardiac_Disease_Prediction.py", "Open demo", "❤️"),
    ("cover_diabetes.jpg", "4 · Diabetes Prediction",
     "KNN risk screening with adjustable K, confusion matrix and elbow chart.",
     "K-Nearest Neighbors · Classification", "pages/4_Diabetes_Prediction.py", "Open demo", "🩺"),
]

for row in (PROJECTS[:2], PROJECTS[2:]):
    cols = st.columns(2, gap="large")
    for col, (cover, title, desc, tech, page, label, icon) in zip(cols, row):
        with col:
            with st.container(border=True):
                c_img, c_txt = st.columns([1, 2.3], vertical_alignment="center")
                p = HERE / cover
                if p.exists():
                    c_img.image(str(p), width="stretch")
                with c_txt:
                    st.markdown(f"**{title}**")
                    st.write(desc)
                    st.caption(tech)
                    st.page_link(page, label=label, icon=icon)

st.divider()
st.markdown(
    "**Contact:** Laxmikant Pendam · "
    "[GitHub](https://github.com/laxmikantpendam) · "
    "[LinkedIn](https://www.linkedin.com/in/laxmikant-pendam/) · "
    "working.laxmikantpendam@gmail.com · Open to freelance analytics work for pharma companies."
)
