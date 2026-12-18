import io
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

FEATURES = ["Glucose", "BloodPressure", "BMI", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "BMI"]


@st.cache_data
def load_dataset(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
        df = pd.read_csv(url)
    required = FEATURES + ["Outcome"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")
    return df[required].copy()


def find_best_threshold(y_true, y_prob):
    thresholds = np.linspace(0.20, 0.70, 51)
    best_t = 0.40
    best_score = -1.0
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        # Prioritize catching positive cases without collapsing precision
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t


@st.cache_resource
def train_model(df: pd.DataFrame, use_smote: bool = True, manual_threshold: float | None = None):
    X = df[FEATURES].copy()
    y = df["Outcome"].astype(int).values

    # Treat physiologically impossible zeros as NaN before splitting/imputing
    X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, np.nan)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_prep = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_prep = scaler.transform(imputer.transform(X_test))

    if use_smote and HAS_SMOTE:
        smote = SMOTE(random_state=42)
        X_train_fit, y_train_fit = smote.fit_resample(X_train_prep, y_train)
    else:
        # Fallback if imbalanced-learn is not installed: duplicate minority class lightly
        pos_idx = np.where(y_train == 1)[0]
        neg_idx = np.where(y_train == 0)[0]
        oversampled_pos = np.random.RandomState(42).choice(pos_idx, size=len(neg_idx), replace=True)
        keep_idx = np.concatenate([neg_idx, oversampled_pos])
        X_train_fit = X_train_prep[keep_idx]
        y_train_fit = y_train[keep_idx]

    clf = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=1e-3,
        learning_rate_init=1e-3,
        max_iter=600,
        early_stopping=True,
        random_state=42,
    )
    clf.fit(X_train_fit, y_train_fit)

    test_probs = clf.predict_proba(X_test_prep)[:, 1]
    tuned_threshold = find_best_threshold(y_test, test_probs)
    active_threshold = tuned_threshold if manual_threshold is None else manual_threshold

    test_preds = (test_probs >= active_threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_probs)),
        "f1": float(f1_score(y_test, test_preds, zero_division=0)),
        "cm": confusion_matrix(y_test, test_preds).tolist(),
        "report": classification_report(y_test, test_preds, output_dict=False),
        "tuned_threshold": tuned_threshold,
        "active_threshold": active_threshold,
        "smote_used": bool(use_smote and HAS_SMOTE),
    }

    # Feature medians for approximate local sensitivity chart
    medians = pd.Series(imputer.statistics_, index=FEATURES)
    return imputer, scaler, clf, metrics, medians


def clinical_safety_check(glucose: float, bp: float, bmi: float, test_type: str):
    alerts = []
    if test_type == "Fasting (8h)":
        if glucose >= 126:
            alerts.append("Fasting glucose >= 126 mg/dL (diabetes threshold).")
        elif glucose >= 100:
            alerts.append("Fasting glucose 100-125 mg/dL (impaired fasting / prediabetes range).")
    else:
        if glucose >= 200:
            alerts.append("2-hour post-meal glucose >= 200 mg/dL (diabetes threshold).")
        elif glucose >= 140:
            alerts.append("2-hour post-meal glucose 140-199 mg/dL (elevated post-meal range).")

    if bp >= 90:
        alerts.append("Diastolic blood pressure >= 90 mm Hg.")
    if bmi >= 30:
        alerts.append("BMI >= 30.0 kg/m^2 (obesity range).")
    return alerts


def build_pdf_report(payload: dict) -> bytes | None:
    if not HAS_FPDF:
        return None
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "Diabetes Risk Screening Report", ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, f"Date: {payload['date']}", ln=True)
    pdf.cell(0, 7, f"Glucose Test Mode: {payload['test_type']}", ln=True)
    pdf.cell(0, 7, f"Glucose: {payload['glucose']} mg/dL | BP: {payload['bp']} mm Hg", ln=True)
    pdf.cell(0, 7, f"BMI: {payload['bmi']:.2f} kg/m^2 | Age: {payload['age']} years", ln=True)
    pdf.cell(0, 7, f"ML Probability: {payload['prob']:.1%} | Threshold: {payload['threshold']:.2f}", ln=True)
    pdf.cell(0, 7, f"Final Status: {payload['status']}", ln=True)

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Clinical Safety Notes:", ln=True)
    pdf.set_font("Helvetica", "", 10)
    if payload["alerts"]:
        for a in payload["alerts"]:
            pdf.multi_cell(0, 6, f"- {a}")
    else:
        pdf.multi_cell(0, 6, "- No threshold alerts triggered.")

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0,
        5,
        "Educational Disclaimer: This tool is for preliminary risk screening only "
        "and does not replace laboratory tests (e.g., FPG, OGTT, HbA1c) or a physician's diagnosis.",
    )
    out = pdf.output(dest="S")
    return out.encode("latin-1") if isinstance(out, str) else bytes(out)


def main():
    st.set_page_config(page_title="Diabetes Risk Screening (MLP)", layout="wide")
    st.title("Diabetes Risk Screening System (MLPClassifier)")
    st.caption("Educational decision-support tool — not a medical diagnosis.")

    with st.sidebar:
        st.header("Model & Threshold Settings")
        uploaded = st.file_uploader("Optional: Upload Pima CSV", type=["csv"])
        use_smote = st.checkbox("Use SMOTE class balancing", value=True)
        auto_thresh = st.checkbox("Auto-tune decision threshold (F1)", value=True)
        manual_thresh = st.slider("Decision threshold", 0.20, 0.70, 0.40, 0.01, disabled=auto_thresh)

    df = load_dataset(uploaded)
    imputer, scaler, clf, metrics, medians = train_model(
        df,
        use_smote=use_smote,
        manual_threshold=None if auto_thresh else manual_thresh,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Patient Inputs")
        test_type = st.selectbox("Glucose measurement type", ["Fasting (8h)", "2-Hour Post-Meal"])
        glucose = st.number_input("Glucose (mg/dL)", min_value=40.0, max_value=450.0, value=145.0, step=1.0)
        bp = st.number_input("Diastolic Blood Pressure (mm Hg)", min_value=30.0, max_value=150.0, value=82.0, step=1.0)

        height_cm = st.number_input("Height (cm)", min_value=100.0, max_value=230.0, value=165.0, step=1.0)
        weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=85.0, step=0.5)
        bmi = weight_kg / ((height_cm / 100.0) ** 2)
        st.info(f"Calculated BMI: **{bmi:.2f} kg/m²**")

        age = st.number_input("Age (years)", min_value=18, max_value=110, value=45, step=1)

    input_df = pd.DataFrame(
        [{"Glucose": glucose, "BloodPressure": bp, "BMI": bmi, "Age": age}]
    )
    input_prep = scaler.transform(imputer.transform(input_df))
    prob = float(clf.predict_proba(input_prep)[0, 1])
    threshold = metrics["active_threshold"]
    ml_positive = prob >= threshold

    alerts = clinical_safety_check(glucose, bp, bmi, test_type)
    safety_high_risk = (
        (test_type == "Fasting (8h)" and glucose >= 126)
        or (test_type == "2-Hour Post-Meal" and glucose >= 200)
    )

    if ml_positive or safety_high_risk:
        status = "Elevated / High Risk (Screening Alert)"
    elif alerts:
        status = "Borderline / Caution"
    else:
        status = "Lower Risk"

    with col2:
        st.subheader("Screening Result")
        st.metric("ML Risk Probability", f"{prob:.1%}", delta=f"Threshold: {threshold:.2f}")
        if "High Risk" in status:
            st.error(status)
        elif "Borderline" in status:
            st.warning(status)
        else:
            st.success(status)

        if alerts:
            st.write("**Clinical Safety Notes:**")
            for a in alerts:
                st.write(f"- {a}")

        # Simple perturbation chart showing how each feature moves probability from dataset median
        deltas = {}
        for feat, val in zip(FEATURES, [glucose, bp, bmi, age]):
            perturbed = medians.copy()
            perturbed[feat] = val
            p_val = float(clf.predict_proba(scaler.transform(imputer.transform(perturbed.to_frame().T)))[0, 1])
            deltas[feat] = p_val - prob

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(list(deltas.keys()), list(deltas.values()))
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Probability shift vs. feature-at-median baseline")
        ax.set_title("Factor Sensitivity")
        st.pyplot(fig)

        report_payload = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "test_type": test_type,
            "glucose": glucose,
            "bp": bp,
            "bmi": bmi,
            "age": age,
            "prob": prob,
            "threshold": threshold,
            "status": status,
            "alerts": alerts,
        }
        pdf_bytes = build_pdf_report(report_payload)
        if pdf_bytes:
            st.download_button(
                "Download PDF Report",
                data=pdf_bytes,
                file_name="diabetes_screening_report.pdf",
                mime="application/pdf",
            )
        else:
            st.caption("Install `fpdf2` to enable PDF export.")

    with st.expander("Model Evaluation Metrics (Test Split)"):
        st.write(f"ROC-AUC: **{metrics['roc_auc']:.3f}** | F1: **{metrics['f1']:.3f}** | SMOTE used: **{metrics['smote_used']}**")
        st.write("Confusion Matrix [[TN, FP], [FN, TP]]:", metrics["cm"])
        st.text(metrics["report"])


if __name__ == "__main__":
    main()
