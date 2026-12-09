import streamlit as st

st.set_page_config(page_title="Pharma Analytics Portfolio", page_icon="💊", layout="wide")

st.title("💊 Pharma Analytics Portfolio")
st.caption("Laxmikant Pendam · Data Analyst / Data Scientist · Pharma domain focus")

st.markdown(
    """
Interactive demos of my pharma-related analytics and ML projects.
Use the **sidebar** to open each project.

> ℹ️ All demos use **sample / simulated data** (real pharma company data is confidential).
> The goal is to show *how* I would analyse your data, not to report real numbers.
"""
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("1 · Sales & Inventory Dashboard")
    st.write("KPIs, regional sales, monthly trend, **expired-stock revenue loss** and distributor ranking.")
    st.caption("Python · SQL · Power BI → Streamlit")
    st.subheader("3 · Cardiac Disease Prediction")
    st.write("Logistic Regression heart-disease risk with an adjustable decision threshold. **Live** — open from the sidebar.")
with c2:
    st.subheader("2 · Pharma Sales Forecasting")
    st.write("Monthly drug sales 1991–2008, Linear Regression vs seasonal model. *(coming next)*")
    st.subheader("4 · Diabetes Prediction")
    st.write("KNN risk screening with adjustable K, confusion matrix and elbow chart. **Live** — open from the sidebar.")

st.divider()
st.markdown(
    "**Contact:** Laxmikant Pendam · "
    "[GitHub](https://github.com/laxmikantpendam) · Open to freelance analytics work for pharma companies."
)
