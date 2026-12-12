import pandas as pd
import plotly.express as px
import streamlit as st
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
from hero import hero  # noqa: E402
from pathlib import Path

st.set_page_config(page_title="Pharma Sales & Inventory", page_icon="💊", layout="wide")


@st.cache_data
def load_data():
    path = Path(__file__).resolve().parent.parent / "pharma_sales.csv"
    df = pd.read_csv(path, parse_dates=["Date"])
    df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    df["Expiry_Status"] = pd.cut(
        df["Expiry_Days_Left"],
        bins=[-10_000, -1, 30, 90, 10_000],
        labels=["Expired", "Expires in 0-30 days", "Expires in 31-90 days", "Safe (90+ days)"],
    )
    return df


def inr(x):
    if x >= 1e7:
        return f"₹{x/1e7:.2f} Cr"
    if x >= 1e5:
        return f"₹{x/1e5:.2f} L"
    return f"₹{x:,.0f}"


df = load_data()

hero("💊 Pharma Sales & Inventory Analytics", "Simulated data · 2,000 orders · 5 drugs · 5 regions · 4 distributors", "cover_sales.jpg")

# ---------- Filters ----------
with st.sidebar:
    st.header("Filters")
    regions = st.multiselect("Region", sorted(df.Region.unique()), default=sorted(df.Region.unique()))
    drugs = st.multiselect("Drug", sorted(df.Drug_Name.unique()), default=sorted(df.Drug_Name.unique()))
    dists = st.multiselect("Distributor", sorted(df.Distributor.unique()), default=sorted(df.Distributor.unique()))
    cats = st.multiselect("Category", sorted(df.Category.unique()), default=sorted(df.Category.unique()))
    dmin, dmax = df.Date.min().date(), df.Date.max().date()
    date_range = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)

f = df[
    df.Region.isin(regions) & df.Drug_Name.isin(drugs) & df.Distributor.isin(dists) & df.Category.isin(cats)
]
if len(date_range) == 2:
    f = f[(f.Date.dt.date >= date_range[0]) & (f.Date.dt.date <= date_range[1])]

if f.empty:
    st.warning("No data for the selected filters.")
    st.stop()

expired = f[f.Expired_Stock == "Yes"]

# ---------- KPIs ----------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Revenue", inr(f.Total_Sales.sum()))
k2.metric("Total Orders", f"{len(f):,}")
k3.metric("Units Sold", f"{f.Quantity.sum():,}")
k4.metric(
    "Revenue in Expired Stock",
    inr(expired.Total_Sales.sum()),
    f"{expired.Total_Sales.sum() / f.Total_Sales.sum():.1%} of revenue",
    delta_color="inverse",
)

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Sales Trend", "Inventory Risk", "Distributor Performance"])

# ---------- Overview ----------
with tab1:
    a, b = st.columns(2)
    by_drug = f.groupby("Drug_Name", as_index=False)["Total_Sales"].sum().sort_values("Total_Sales", ascending=False)
    a.plotly_chart(
        px.bar(by_drug, x="Drug_Name", y="Total_Sales", color="Drug_Name", title="Revenue by Drug",
               labels={"Total_Sales": "Revenue (₹)", "Drug_Name": ""}).update_layout(showlegend=False),
        width='stretch',
    )
    by_cat = f.groupby("Category", as_index=False)["Total_Sales"].sum()
    b.plotly_chart(
        px.pie(by_cat, names="Category", values="Total_Sales", hole=0.45, title="Revenue Split by Category"),
        width='stretch',
    )
    top = by_drug.iloc[0]
    st.info(f"**Insight:** {top.Drug_Name} is the top revenue drug ({inr(top.Total_Sales)}, "
            f"{top.Total_Sales / by_drug.Total_Sales.sum():.0%} of selected revenue).")

# ---------- Sales Trend ----------
with tab2:
    monthly = f.groupby("Month", as_index=False)["Total_Sales"].sum()
    st.plotly_chart(
        px.line(monthly, x="Month", y="Total_Sales", markers=True, title="Monthly Revenue Trend",
                labels={"Total_Sales": "Revenue (₹)"}),
        width='stretch',
    )
    reg = f.groupby("Region", as_index=False)["Total_Sales"].sum().sort_values("Total_Sales", ascending=False)
    c, d = st.columns(2)
    c.plotly_chart(px.bar(reg, x="Region", y="Total_Sales", color="Region", title="Revenue by Region",
                          labels={"Total_Sales": "Revenue (₹)"}).update_layout(showlegend=False),
                   width='stretch')
    # Region-wise drug ranking (same idea as RANK() OVER PARTITION BY in SQL)
    rk = f.groupby(["Region", "Drug_Name"], as_index=False)["Total_Sales"].sum()
    rk["Rank"] = rk.groupby("Region")["Total_Sales"].rank(ascending=False, method="dense").astype(int)
    d.markdown("**Top drug in each region** (rank 1)")
    d.dataframe(rk[rk.Rank == 1][["Region", "Drug_Name", "Total_Sales"]].rename(
        columns={"Drug_Name": "Top Drug", "Total_Sales": "Revenue (₹)"}).round(0),
        hide_index=True, width='stretch')

# ---------- Inventory Risk ----------
with tab3:
    st.markdown("Batches with **negative days left** are expired; revenue tied to them is stock-loss risk.")
    r1, r2 = st.columns(2)
    status = f.groupby("Expiry_Status", observed=True, as_index=False)["Total_Sales"].sum()
    r1.plotly_chart(
        px.bar(status, x="Expiry_Status", y="Total_Sales", color="Expiry_Status", title="Revenue by Expiry Status",
               labels={"Total_Sales": "Revenue (₹)", "Expiry_Status": ""},
               color_discrete_sequence=["#d62728", "#ff7f0e", "#f2c12e", "#2ca02c"]).update_layout(showlegend=False),
        width='stretch',
    )
    exp_drug = expired.groupby("Drug_Name", as_index=False).agg(
        Expired_Batches=("Order_ID", "count"), Expired_Units=("Quantity", "sum"), Revenue_Locked=("Total_Sales", "sum")
    ).sort_values("Revenue_Locked", ascending=False)
    r2.plotly_chart(
        px.bar(exp_drug, x="Drug_Name", y="Revenue_Locked", color="Drug_Name",
               title="Revenue Locked in Expired Stock, by Drug",
               labels={"Revenue_Locked": "Revenue (₹)", "Drug_Name": ""}).update_layout(showlegend=False),
        width='stretch',
    )
    st.dataframe(exp_drug.round(0), hide_index=True, width='stretch')
    near = f[f.Expiry_Status.isin(["Expires in 0-30 days", "Expires in 31-90 days"])]
    st.warning(f"**Action:** {len(near):,} batches worth {inr(near.Total_Sales.sum())} expire within 90 days. "
               "Prioritise these for discounts or redistribution before they become losses.")
    with st.expander("Near-expiry batches (next 30 days)"):
        st.dataframe(
            f[f.Expiry_Status == "Expires in 0-30 days"].sort_values("Expiry_Days_Left")
            [["Order_ID", "Drug_Name", "Region", "Distributor", "Quantity", "Expiry_Days_Left", "Total_Sales"]],
            hide_index=True, width='stretch')

# ---------- Distributor Performance ----------
with tab4:
    dist = f.groupby("Distributor", as_index=False).agg(
        Revenue=("Total_Sales", "sum"), Orders=("Order_ID", "count"), Units=("Quantity", "sum")
    ).sort_values("Revenue", ascending=False)
    dist["Rank"] = range(1, len(dist) + 1)
    dist["Avg Order Value"] = dist.Revenue / dist.Orders
    x, y = st.columns([3, 2])
    x.plotly_chart(px.bar(dist, x="Distributor", y="Revenue", color="Distributor", title="Distributor Revenue Ranking",
                          labels={"Revenue": "Revenue (₹)"}).update_layout(showlegend=False),
                   width='stretch')
    y.dataframe(dist[["Rank", "Distributor", "Revenue", "Orders", "Avg Order Value"]].round(0),
                hide_index=True, width='stretch')
    heat = f.pivot_table(index="Distributor", columns="Region", values="Total_Sales", aggfunc="sum")
    st.plotly_chart(px.imshow(heat, text_auto=".2s", aspect="auto", color_continuous_scale="Blues",
                              title="Revenue: Distributor × Region"), width='stretch')

st.divider()
with st.expander("About this project"):
    st.markdown(
        "End-to-end pipeline: **Python** (data prep) → **SQL Server** (window functions: RANK, PARTITION BY) → "
        "**Power BI** (4-page dashboard). This Streamlit version makes the same analysis interactive. "
        "Data is simulated. Source: [GitHub](https://github.com/laxmikantpendam/pharma-sales-analytics)"
    )
