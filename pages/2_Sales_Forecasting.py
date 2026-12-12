import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
from hero import hero  # noqa: E402
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Pharma Sales Forecasting", page_icon="📈", layout="wide")

DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/a10.csv"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
M_NOTEBOOK = "Linear Regression (year + month)"
M_NAIVE = "Seasonal naive (same month last year)"
M_LRSEAS = "Linear Regression + seasonality"
M_HW = "Holt-Winters (trend + seasonality)"


@st.cache_data
def load():
    local = Path(__file__).resolve().parent.parent / "a10.csv"
    df = pd.read_csv(local if local.exists() else DATA_URL, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def month_dummies(months):
    X = pd.DataFrame({f"m{i}": (np.asarray(months) == i).astype(float) for i in range(1, 13)})
    return X


def design(dates, t0):
    t = np.arange(t0, t0 + len(dates), dtype=float)
    X = month_dummies(pd.DatetimeIndex(dates).month)
    X["t"] = t
    return X


def forecast(model, train_dates, train_y, future_dates):
    """Fit on (train_dates, train_y) and predict the future_dates."""
    n, h = len(train_dates), len(future_dates)
    fd = pd.DatetimeIndex(future_dates)
    if model == M_NOTEBOOK:
        X = pd.DataFrame({"year": pd.DatetimeIndex(train_dates).year, "month": pd.DatetimeIndex(train_dates).month})
        lr = LinearRegression().fit(X, train_y)
        return lr.predict(pd.DataFrame({"year": fd.year, "month": fd.month}))
    if model == M_NAIVE:
        last = np.asarray(train_y)[-12:]
        return np.array([last[i % 12] for i in range(h)])
    if model == M_LRSEAS:
        lr = LinearRegression().fit(design(train_dates, 0), np.log(train_y))
        return np.exp(lr.predict(design(fd, n)))
    hw = ExponentialSmoothing(np.asarray(train_y), trend="mul", damped_trend=True, seasonal="mul",
                              seasonal_periods=12).fit()
    return hw.forecast(h)


def scores(y, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": float(mean_absolute_error(y, p)),
            "R²": float(r2_score(y, p))}


@st.cache_data
def evaluate():
    df = load()
    s = int(len(df) * 0.8)
    tr, te = df.iloc[:s], df.iloc[s:]
    out, preds = [], {}
    for m in [M_NOTEBOOK, M_NAIVE, M_LRSEAS, M_HW]:
        p = forecast(m, tr.date, tr.value.values, te.date)
        preds[m] = p
        out.append({"Model": m, **scores(te.value.values, p)})
    return pd.DataFrame(out), preds, s


df = load()
res, preds, split = evaluate()
test = df.iloc[split:]

hero("📈 Pharma Sales Forecasting", f"Monthly drug sales · {df.date.min():%b %Y} to {df.date.max():%b %Y} · {len(df)} months · public dataset", "cover_forecasting.jpg")
st.info("**Public demo dataset** (monthly antidiabetic drug sales, Australia). It shows *how* I would forecast "
        "your sales data: spot trend and seasonality, test models on unseen months, then forecast ahead.")

tab1, tab2, tab3 = st.tabs(["Overview", "Model Comparison", "Forecast"])

# ---------------- Overview ----------------
with tab1:
    k1, k2, k3 = st.columns(3)
    first_year = df[df.date.dt.year == df.date.dt.year.min() + 1].value.sum()
    last_year = df[df.date.dt.year == df.date.dt.year.max() - 1].value.sum()
    k1.metric("Months of data", len(df))
    k2.metric("Latest month sales", f"{df.value.iloc[-1]:.1f}")
    k3.metric("Growth, first vs last full year", f"{last_year / first_year - 1:+.0%}")
    st.plotly_chart(px.line(df, x="date", y="value", title="Monthly sales over time",
                            labels={"value": "Sales value", "date": ""}), width="stretch")
    d = df.copy()
    d["Month"] = d.date.dt.month
    d["Index"] = d.value / d.groupby(d.date.dt.year).value.transform("mean")
    seas = d.groupby("Month", as_index=False).Index.mean()
    seas["Name"] = [MONTHS[i - 1] for i in seas.Month]
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(seas, x="Name", y="Index", title="Seasonality: average month vs year average (1.0 = normal)",
                           labels={"Name": "", "Index": "Seasonal index"}).add_hline(y=1, line_dash="dot"),
                    width="stretch")
    yr = d.groupby(d.date.dt.year, as_index=False).value.sum()
    yr.columns = ["Year", "Total"]
    yr = yr[yr.Year.between(df.date.dt.year.min() + 1, df.date.dt.year.max() - 1)]
    c2.plotly_chart(px.bar(yr, x="Year", y="Total", title="Yearly total (full years only)"), width="stretch")
    peak, low = seas.loc[seas.Index.idxmax()], seas.loc[seas.Index.idxmin()]
    st.success(f"**Insight:** sales show a clear upward trend plus a strong yearly pattern. {peak.Name} runs about "
               f"{peak.Index - 1:.0%} above the yearly average and {low.Name} about {1 - low.Index:.0%} below. "
               "Stock and production planning should follow this cycle, not a flat average.")

# ---------------- Model comparison ----------------
with tab2:
    st.markdown(f"All models are trained on the first **{split} months** and tested on the **last {len(test)} months** "
                "(chronological split, no shuffling).")
    show = res.copy()
    st.dataframe(show.style.format({"RMSE": "{:.2f}", "MAE": "{:.2f}", "R²": "{:.2f}"}),
                 hide_index=True, width="stretch")
    base = res[res.Model == M_NOTEBOOK].iloc[0]
    best = res.loc[res["R²"].idxmax()]
    st.info(f"**Reading the result:** my original Linear Regression (year + month as plain numbers) scored "
            f"R² = {base['R²']:.2f}. That is worse than predicting the average, because it cannot model the yearly "
            f"cycle. **{best.Model}** reaches R² = {best['R²']:.2f} and cuts RMSE from {base.RMSE:.2f} to "
            f"{best.RMSE:.2f}. Same idea, better features.")
    pick = st.multiselect("Models to draw", list(res.Model), default=[M_NOTEBOOK, best.Model])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test.date, y=test.value, name="Actual", line=dict(color="black", width=3)))
    for m in pick:
        fig.add_trace(go.Scatter(x=test.date, y=preds[m], name=m, mode="lines"))
    fig.update_layout(title="Actual vs predicted on unseen months", yaxis_title="Sales value")
    st.plotly_chart(fig, width="stretch")
    with st.expander("What each model does"):
        st.markdown(
            f"- **{M_NOTEBOOK}:** my original notebook model. Fits one straight trend line. No seasonality.\n"
            f"- **{M_NAIVE}:** simply repeats last year's value for each month. A useful benchmark.\n"
            f"- **{M_LRSEAS}:** still Linear Regression, but on log(sales) with a trend term and 12 month "
            "indicators, so seasonality grows with the level of sales.\n"
            f"- **{M_HW}:** exponential smoothing that learns level, a damped growth trend and multiplicative seasonality.")

# ---------------- Forecast ----------------
with tab3:
    f1, f2 = st.columns(2)
    model_name = f1.selectbox("Model", [M_LRSEAS, M_HW, M_NAIVE, M_NOTEBOOK])
    horizon = f2.slider("Months to forecast", 3, 36, 12)
    fdates = pd.date_range(df.date.max() + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    fvals = forecast(model_name, df.date, df.value.values, fdates)
    fc = pd.DataFrame({"Month": fdates, "Forecast": fvals})
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.date, y=df.value, name="History", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=fc.Month, y=fc.Forecast, name="Forecast", line=dict(color="#d62728", dash="dash")))
    fig.update_layout(title=f"Forecast: next {horizon} months ({model_name})", yaxis_title="Sales value")
    st.plotly_chart(fig, width="stretch")
    prev = df.value.iloc[-horizon:].sum() if horizon <= len(df) else np.nan
    n1, n2 = st.columns(2)
    n1.metric(f"Forecast total, next {horizon} months", f"{fc.Forecast.sum():.1f}")
    n2.metric(f"vs the last {horizon} months", f"{fc.Forecast.sum() / prev - 1:+.0%}")
    out = fc.copy()
    out["Month"] = out.Month.dt.strftime("%b %Y")
    out["Forecast"] = out.Forecast.round(2)
    st.dataframe(out, hide_index=True, width="stretch")
    st.download_button("Download forecast (CSV)", out.to_csv(index=False).encode(), "sales_forecast.csv", "text/csv")
    st.caption("Forecasts are estimates from historical patterns; real demand can change with prices, "
               "competition, policy and supply. Treat them as a planning aid, not a promise.")

st.divider()
st.caption("Source code: github.com/laxmikantpendam/T-D-Python-Assignment-06-Pharmaceutical-Sales-Forecasting-using-Linear-Regression")
