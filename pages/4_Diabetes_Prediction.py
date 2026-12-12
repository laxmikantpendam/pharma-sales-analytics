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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Diabetes Prediction (KNN)", page_icon="🩺", layout="wide")

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
            "DiabetesPedigreeFunction", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
DATA_URL = "https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv"


@st.cache_data
def load_raw():
    local = Path(__file__).resolve().parent.parent / "diabetes.csv"
    return pd.read_csv(local if local.exists() else DATA_URL)


@st.cache_data
def prepare():
    raw = load_raw()
    df = raw.copy()
    # Same preprocessing as the notebook: 0 is not a valid value for these columns -> median
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    medians = df.median()
    df = df.fillna(medians)
    X, y = df[FEATURES], df["Outcome"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_tr)
    return raw, df, medians, scaler, scaler.transform(X_tr), scaler.transform(X_te), y_tr, y_te


@st.cache_data
def elbow(max_k=20):
    _, _, _, _, Xtr, Xte, ytr, yte = prepare()
    errs = []
    for k in range(1, max_k + 1):
        m = KNeighborsClassifier(n_neighbors=k).fit(Xtr, ytr)
        errs.append(float(np.mean(m.predict(Xte) != yte)))
    return errs


def fit_knn(k):
    _, _, _, _, Xtr, _, ytr, _ = prepare()
    return KNeighborsClassifier(n_neighbors=k).fit(Xtr, ytr)


raw, df, medians, scaler, Xtr, Xte, ytr, yte = prepare()
errs = elbow()
best_k = int(np.argmin(errs)) + 1

hero("🩺 Diabetes Prediction", "K-Nearest Neighbors · Pima Indians Diabetes dataset · 768 patients · 8 clinical features", "cover_diabetes.jpg")
st.warning("**Educational demo only — not medical advice or a diagnostic tool.** "
           "It shows how a machine-learning model can support risk screening.")

with st.sidebar:
    st.header("Model setting")
    k = st.slider("K (number of neighbours)", 1, 20, 5,
                  help=f"The elbow chart suggests K = {best_k} gives the lowest test error.")
    st.caption(f"Best K on this test split: **{best_k}** (error {errs[best_k-1]:.1%})")

tab1, tab2, tab3 = st.tabs(["Predict", "Model Performance", "Data & Preprocessing"])

# ---------------- Predict ----------------
with tab1:
    st.subheader("Enter patient values")
    c1, c2, c3, c4 = st.columns(4)
    preg = c1.number_input("Pregnancies", 0, 20, 2)
    gluc = c2.number_input("Glucose (mg/dL)", 40, 250, 120)
    bp = c3.number_input("Blood pressure (mm Hg)", 30, 140, 70)
    bmi = c4.number_input("BMI", 10.0, 70.0, 28.0, step=0.1)
    c5, c6, c7, c8 = st.columns(4)
    age = c5.number_input("Age (years)", 18, 100, 35)
    dpf = c6.number_input("Diabetes pedigree function", 0.05, 2.5, 0.45, step=0.01,
                          help="Score of diabetes history in relatives (dataset feature).")
    skin_unknown = c7.checkbox("Skin thickness unknown", value=False)
    skin = c7.number_input("Skin thickness (mm)", 5, 100, 23, disabled=skin_unknown)
    ins_unknown = c8.checkbox("Insulin unknown", value=True)
    ins = c8.number_input("Insulin (mu U/ml)", 10, 900, 80, disabled=ins_unknown)

    row = pd.DataFrame([{
        "Pregnancies": preg, "Glucose": gluc, "BloodPressure": bp,
        "SkinThickness": medians["SkinThickness"] if skin_unknown else skin,
        "Insulin": medians["Insulin"] if ins_unknown else ins,
        "BMI": bmi, "DiabetesPedigreeFunction": dpf, "Age": age}])[FEATURES]
    st.caption("Unknown values are replaced by the dataset median, the same way the model was trained.")

    model = fit_knn(k)
    xs = scaler.transform(row)
    prob = float(model.predict_proba(xs)[0][1])
    dist, idx = model.kneighbors(xs)
    neighbour_outcomes = ytr.iloc[idx[0]].values
    pos = int(neighbour_outcomes.sum())

    st.divider()
    left, right = st.columns([1, 1])
    with left:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%"},
            title={"text": "Similar patients who were diabetic"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#d62728" if prob >= 0.5 else "#2ca02c"},
                   "steps": [{"range": [0, 33], "color": "#e8f5e9"}, {"range": [33, 66], "color": "#fff8e1"},
                             {"range": [66, 100], "color": "#fdecea"}]}))
        fig.update_layout(height=300, margin=dict(t=60, b=10, l=20, r=20))
        st.plotly_chart(fig, width="stretch")
    with right:
        if prob >= 0.5:
            st.error(f"**Model prediction: higher diabetes risk** ({pos} of {k} nearest patients were diabetic)")
        else:
            st.success(f"**Model prediction: lower diabetes risk** ({pos} of {k} nearest patients were diabetic)")
        st.markdown(
            "**How KNN decided:** the model scales the values, finds the "
            f"{k} most similar patients in the training data and takes a vote. "
            "The percentage is the share of those neighbours who were diabetic.")
        st.caption("A model with ~72% accuracy can be wrong. A high or low result is never a diagnosis; "
                   "blood tests and a doctor are needed.")

# ---------------- Model Performance ----------------
with tab2:
    model = fit_knn(k)
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)
    rep = classification_report(yte, pred, output_dict=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.1%}")
    m2.metric("Precision (diabetic)", f"{rep['1']['precision']:.2f}")
    m3.metric("Recall (diabetic)", f"{rep['1']['recall']:.2f}")
    m4.metric("F1 (diabetic)", f"{rep['1']['f1-score']:.2f}")
    st.caption(f"Test set: {len(yte)} patients (20% split, random_state=42) · K = {k}")

    a, b = st.columns(2)
    cm = confusion_matrix(yte, pred)
    figcm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                      x=["Pred: Healthy", "Pred: Diabetic"], y=["Actual: Healthy", "Actual: Diabetic"],
                      title="Confusion Matrix")
    a.plotly_chart(figcm, width="stretch")
    el = pd.DataFrame({"K": range(1, 21), "Error rate": errs})
    fige = px.line(el, x="K", y="Error rate", markers=True, title="Elbow Method — choosing K")
    fige.add_vline(x=k, line_dash="dot", annotation_text=f"selected K={k}")
    b.plotly_chart(fige, width="stretch")

    fn, fp = int(cm[1][0]), int(cm[0][1])
    st.info(f"**Reading the result:** {fn} diabetic patients were missed (false negatives) and "
            f"{fp} healthy patients were flagged (false positives). In healthcare, missing a patient is "
            "usually costlier, so recall for the diabetic class matters most. Improvement ideas: "
            "SMOTE for class balance, feature engineering, trying other models.")

# ---------------- Data ----------------
with tab3:
    st.markdown("**Preprocessing used (same as my notebook)**")
    zeros = {c: int((raw[c] == 0).sum()) for c in ZERO_AS_MISSING}
    st.markdown(
        "1. In Glucose, BloodPressure, SkinThickness, Insulin and BMI a value of **0 is not physically possible**, "
        "so it is treated as missing and replaced with the column median.\n"
        "2. 80/20 train-test split, then features are **standardised** (KNN is distance-based).\n"
        "3. KNN classifier; K chosen with the elbow method.")
    st.dataframe(pd.DataFrame({"Column": list(zeros), "Zeros treated as missing": list(zeros.values())}),
                 hide_index=True, width="stretch")
    dist_df = raw["Outcome"].map({0: "Non-diabetic", 1: "Diabetic"}).value_counts().reset_index()
    dist_df.columns = ["Outcome", "Patients"]
    st.plotly_chart(px.bar(dist_df, x="Outcome", y="Patients", color="Outcome", title="Class balance"),
                    width="stretch")
    with st.expander("Preview data"):
        st.dataframe(raw.head(50), width="stretch")
    st.caption("Dataset: Pima Indians Diabetes Database (public). "
               "Source code: github.com/laxmikantpendam/T-D-Python-Assignment-04-Diabetes-Prediction-using-K-Nearest-Neighbors-KNN-Classification")
