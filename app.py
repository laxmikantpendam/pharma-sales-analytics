import streamlit as st

st.set_page_config(page_title="Pharma Analytics Portfolio", page_icon="💊", layout="wide")

st.title("💊 Pharma Analytics Portfolio")
st.caption("Laxmikant Pendam · Data Analyst / Data Scientist · Pharma domain focus")

st.markdown(
    """
Interactive demos of my pharma-related analytics and ML projects.
Open any project below or from the **sidebar**.

> ℹ️ All demos use **sample / public data** (real pharma company data is confidential).
> The goal is to show *how* I would analyse your data, not to report real numbers.
"""
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("1 · Sales & Inventory Dashboard")
    st.write("KPIs, regional sales, monthly trend, **expired-stock revenue loss** and distributor ranking.")
    st.caption("Python · SQL · Power BI → Streamlit")
    st.page_link("pages/1_Sales_Inventory_Dashboard.py", label="Open dashboard", icon="📊")
    st.subheader("3 · Cardiac Disease Prediction")
    st.write("Logistic Regression heart-disease risk with an adjustable decision threshold.")
    st.page_link("pages/3_Cardiac_Disease_Prediction.py", label="Open demo", icon="❤️")
with c2:
    st.subheader("2 · Pharma Sales Forecasting")
    st.write("Monthly drug sales 1991–2008: why plain Linear Regression fails, and models that capture seasonality.")
    st.page_link("pages/2_Sales_Forecasting.py", label="Open forecasting", icon="📈")
    st.subheader("4 · Diabetes Prediction")
    st.write("KNN risk screening with adjustable K, confusion matrix and elbow chart.")
    st.page_link("pages/4_Diabetes_Prediction.py", label="Open demo", icon="🩺")

st.divider()
st.markdown(
    "**Contact:** Laxmikant Pendam · "
    "[GitHub](https://github.com/laxmikantpendam) · Open to freelance analytics work for pharma companies."
)
