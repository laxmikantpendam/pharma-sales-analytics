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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Cardiac Disease Prediction", page_icon="❤️", layout="wide")

DATA_URL = "https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv"

# In this dataset the rows labelled target = 1 are the LOWER-risk group (younger, higher max heart rate,
# less exercise angina, fewer blocked vessels; 165 vs 138 matches the Cleveland "no disease" vs "disease" split).
# So "disease" = target 0. Set this to True only if you are sure the labels mean the opposite.
CLASS1_IS_DISEASE = False
DISEASE_CLASS = 1 if CLASS1_IS_DISEASE else 0

NICE = {"age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
        "chol": "Cholesterol", "fbs": "Fasting sugar > 120", "restecg": "Resting ECG",
        "thalach": "Max heart rate", "exang": "Exercise-induced angina", "oldpeak": "ST depression (oldpeak)",
        "slope": "ST slope", "ca": "Major vessels (0-4)", "thal": "Thalassemia code"}


@st.cache_data
def load_raw():
    local = Path(__file__).resolve().parent.parent / "heart-disease.csv"
    return pd.read_csv(local if local.exists() else DATA_URL, encoding="utf-8-sig")


@st.cache_data
def prepare():
    raw = load_raw()
    df = raw.copy()
    df = df.fillna(df.median())
    feats = [c for c in df.columns if c != "target"]
    X, y = df[feats], df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_tr)
    model = LogisticRegression().fit(scaler.transform(X_tr), y_tr)
    return raw, df, feats, scaler, model, scaler.transform(X_te), y_te


raw, df, FEATS, scaler, model, Xte, yte = prepare()


def p_disease(Xs):
    return model.predict_proba(Xs)[:, list(model.classes_).index(DISEASE_CLASS)]


hero("❤️ Cardiac Disease Prediction", "Logistic Regression · Heart disease dataset · 303 patients · 13 clinical features", "cover_cardiac.jpg")
st.warning("**Educational demo only — not medical advice or a diagnostic tool.** "
           "It shows how a machine-learning model can support risk screening.")

with st.sidebar:
    st.header("Decision threshold")
    thr = st.slider("Flag as 'higher risk' when probability ≥", 0.10, 0.90, 0.50, 0.05,
                    help="Lower threshold = fewer missed patients but more false alarms.")
    st.caption("0.50 is the default used in the original notebook.")

tab1, tab2, tab3 = st.tabs(["Predict", "Model Performance", "Data & Insights"])

# ---------------- Predict ----------------
with tab1:
    st.subheader("Enter patient values")
    a1, a2, a3, a4 = st.columns(4)
    age = a1.number_input("Age (years)", 20, 90, 55)
    sex = a2.selectbox("Sex", [1, 0], format_func=lambda v: "Male" if v == 1 else "Female")
    trestbps = a3.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = a4.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    b1, b2, b3, b4 = st.columns(4)
    thalach = b1.number_input("Max heart rate achieved", 60, 220, 150)
    oldpeak = b2.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
    ca = b3.selectbox("Major vessels coloured (0-4)", [0, 1, 2, 3, 4])
    exang = b4.selectbox("Exercise-induced angina", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
    c1, c2, c3, c4 = st.columns(4)
    cp = c1.selectbox("Chest pain type (dataset code)", [0, 1, 2, 3],
                      help="Categorical code 0-3 exactly as stored in the dataset.")
    fbs = c2.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
    restecg = c3.selectbox("Resting ECG (dataset code)", [0, 1, 2])
    slope = c4.selectbox("ST slope (dataset code)", [0, 1, 2], index=1)
    thal = st.selectbox("Thalassemia (dataset code)", [0, 1, 2, 3], index=2)

    row = pd.DataFrame([{"age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol, "fbs": fbs,
                         "restecg": restecg, "thalach": thalach, "exang": exang, "oldpeak": oldpeak,
                         "slope": slope, "ca": ca, "thal": thal}])[FEATS]
    prob = float(p_disease(scaler.transform(row))[0])
    flagged = prob >= thr

    st.divider()
    l, r = st.columns(2)
    with l:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%"},
            title={"text": "Estimated heart-disease probability"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#d62728" if flagged else "#2ca02c"},
                   "threshold": {"line": {"color": "black", "width": 3}, "value": thr * 100},
                   "steps": [{"range": [0, 33], "color": "#e8f5e9"}, {"range": [33, 66], "color": "#fff8e1"},
                             {"range": [66, 100], "color": "#fdecea"}]}))
        fig.update_layout(height=300, margin=dict(t=60, b=10, l=20, r=20))
        st.plotly_chart(fig, width="stretch")
    with r:
        if flagged:
            st.error(f"**Model result: higher risk** (probability {prob:.0%} ≥ threshold {thr:.0%})")
        else:
            st.success(f"**Model result: lower risk** (probability {prob:.0%} < threshold {thr:.0%})")
        coefs = pd.Series(model.coef_[0], index=FEATS) * (1 if CLASS1_IS_DISEASE else -1)
        contrib = (pd.Series(scaler.transform(row)[0], index=FEATS) * coefs).sort_values()
        top = pd.concat([contrib.head(3), contrib.tail(3)]).drop_duplicates()
        cdf = pd.DataFrame({"Feature": [NICE[i] for i in top.index], "Effect on risk": top.values})
        figc = px.bar(cdf, x="Effect on risk", y="Feature", orientation="h",
                      color=cdf["Effect on risk"] > 0,
                      color_discrete_map={True: "#d62728", False: "#2ca02c"},
                      title="What pushed this result (red = raises risk, green = lowers)")
        figc.update_layout(showlegend=False, height=300, margin=dict(t=50, b=10))
        st.plotly_chart(figc, width="stretch")
    st.caption("A model with ~85% accuracy on a small dataset can be wrong. "
               "This is never a diagnosis; tests and a doctor are needed.")

# ---------------- Performance ----------------
with tab2:
    prob_te = p_disease(Xte)
    pred_dis = (prob_te >= thr).astype(int)
    actual_dis = (yte.values == DISEASE_CLASS).astype(int)
    acc = accuracy_score(actual_dis, pred_dis)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.1%}")
    m2.metric("Precision (disease)", f"{precision_score(actual_dis, pred_dis, zero_division=0):.2f}")
    m3.metric("Recall (disease)", f"{recall_score(actual_dis, pred_dis, zero_division=0):.2f}")
    m4.metric("Threshold", f"{thr:.2f}")
    st.caption(f"Test set: {len(yte)} patients (20% split, random_state=42)")

    cm = confusion_matrix(actual_dis, pred_dis, labels=[0, 1])
    x1, x2 = st.columns(2)
    x1.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              x=["Pred: No disease", "Pred: Disease"], y=["Actual: No disease", "Actual: Disease"],
                              title="Confusion Matrix"), width="stretch")
    ths = np.arange(0.1, 0.91, 0.05)
    rec = [recall_score(actual_dis, (prob_te >= t).astype(int), zero_division=0) for t in ths]
    prc = [precision_score(actual_dis, (prob_te >= t).astype(int), zero_division=0) for t in ths]
    tdf = pd.DataFrame({"Threshold": ths, "Recall (disease)": rec, "Precision (disease)": prc}).melt(
        "Threshold", var_name="Metric", value_name="Score")
    figt = px.line(tdf, x="Threshold", y="Score", color="Metric", markers=True,
                   title="Threshold trade-off: catch more patients vs false alarms")
    figt.add_vline(x=thr, line_dash="dot")
    x2.plotly_chart(figt, width="stretch")
    missed, false_alarm = int(cm[1][0]), int(cm[0][1])
    st.info(f"**Reading the result:** {missed} patients with disease were missed and {false_alarm} healthy "
            "patients were flagged. In diagnosis, missing a patient is usually costlier, so lowering the threshold "
            "(sidebar) catches more patients at the price of more false alarms.")

# ---------------- Data ----------------
with tab3:
    st.markdown("**Preprocessing and model (same as my notebook)**")
    st.markdown("1. Missing values filled with the median (this dataset has none).\n"
                "2. 80/20 train-test split, features **standardised**.\n"
                "3. Logistic Regression; performance checked with accuracy, confusion matrix, precision and recall.")
    coef_all = pd.Series(model.coef_[0], index=FEATS) * (1 if CLASS1_IS_DISEASE else -1)
    cdf = pd.DataFrame({"Feature": [NICE[i] for i in coef_all.index], "Effect on risk": coef_all.values}).sort_values(
        "Effect on risk")
    st.plotly_chart(px.bar(cdf, x="Effect on risk", y="Feature", orientation="h",
                           color=cdf["Effect on risk"] > 0, color_discrete_map={True: "#d62728", False: "#2ca02c"},
                           title="Model coefficients (red raises risk, green lowers risk)").update_layout(
        showlegend=False), width="stretch")
    corr = df.corr().round(2)
    st.plotly_chart(px.imshow(corr.rename(index=NICE, columns=NICE), text_auto=True, aspect="auto",
                              color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Feature correlation"),
                    width="stretch")
    with st.expander("Preview data"):
        st.dataframe(raw.head(50), width="stretch")
    st.caption("Dataset: public heart-disease (Cleveland-based) data. "
               "Source code: github.com/laxmikantpendam/T-D-Python-Assignment-07-Cardiac-Disease-Prediction-using-Logistic-Regression")
