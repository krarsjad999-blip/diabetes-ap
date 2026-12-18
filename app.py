from datetime import datetime
import io

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Risk & BMI Assessment",
    page_icon="🩺",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #eef6ff 0%, #f8fbff 55%, #ffffff 100%);
        }
        [data-testid="stSidebar"] {
            background-color: #0f3d6e;
        }
        [data-testid="stSidebar"] * {
            color: #ffffff !important;
        }
        .bmi-box {
            background: linear-gradient(135deg, #155fa0 0%, #0f3d6e 100%);
            color: #ffffff;
            border-radius: 12px;
            padding: 14px 18px;
            margin: 10px 0 14px 0;
        }
        .result-high {
            background-color: #fff1f2;
            border-left: 6px solid #dc2626;
            border-radius: 10px;
            padding: 16px 18px;
            color: #7f1d1d;
            margin-bottom: 14px;
        }
        .result-low {
            background-color: #ecfdf5;
            border-left: 6px solid #059669;
            border-radius: 10px;
            padding: 16px 18px;
            color: #064e3b;
            margin-bottom: 14px;
        }
        div.stButton > button {
            background-color: #155fa0;
            color: #ffffff;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1.2rem;
            font-weight: 600;
        }
        div.stButton > button:hover {
            background-color: #0f3d6e;
            color: #ffffff;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

DATA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/"
    "master/pima-indians-diabetes.data.csv"
)
COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]


def _balanced_fallback_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n_each = 250

    neg = pd.DataFrame(
        {
            "Glucose": rng.normal(93, 11, n_each).clip(65, 130),
            "BloodPressure": rng.normal(72, 9, n_each).clip(55, 110),
            "BMI": rng.normal(23.0, 3.0, n_each).clip(18.0, 30.0),
            "Age": rng.integers(20, 46, n_each),
            "Outcome": np.zeros(n_each, dtype=int),
        }
    )

    pos = pd.DataFrame(
        {
            "Glucose": rng.normal(172, 24, n_each).clip(130, 280),
            "BloodPressure": rng.normal(94, 12, n_each).clip(72, 150),
            "BMI": rng.normal(35.0, 4.8, n_each).clip(27.0, 52.0),
            "Age": rng.integers(44, 78, n_each),
            "Outcome": np.ones(n_each, dtype=int),
        }
    )

    return pd.concat([neg, pos], ignore_index=True).sample(frac=1.0, random_state=42)


@st.cache_resource
def load_and_train_model():
    features = ["Glucose", "BloodPressure", "BMI", "Age"]
    source_label = "Pima Indians Diabetes Dataset"

    try:
        df = pd.read_csv(DATA_URL, names=COLUMNS)
        df = df[
            (df["Glucose"] > 0)
            & (df["BloodPressure"] > 0)
            & (df["BMI"] > 0)
            & (df["Age"] > 0)
        ].copy()
        X = df[features]
        y = df["Outcome"].astype(int)
    except Exception:
        source_label = "Balanced Fallback Dataset"
        df = _balanced_fallback_dataset()
        X = df[features]
        y = df["Outcome"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(24, 12),
            activation="relu",
            alpha=0.5,
            max_iter=1200,
            random_state=42,
        ),
    )
    pipeline.fit(X_train, y_train)
    accuracy = float(accuracy_score(y_test, pipeline.predict(X_test)))
    return pipeline, accuracy, source_label


def classify_bmi(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal"
    if bmi < 30.0:
        return "Overweight"
    return "Obese"


def compute_factor_contributions(
    glucose: float, systolic_bp: float, bmi: float, age: int
) -> pd.DataFrame:
    raw_scores = {
        "Age": max(age / 45.0, 0.1),
        "BMI": max(bmi / 25.0, 0.1),
        "Glucose": max(glucose / 126.0, 0.1),
        "Systolic BP": max(systolic_bp / 120.0, 0.1),
    }
    total = sum(raw_scores.values())
    rows = [
        {"Factor": k, "Relative Share (%)": round((v / total) * 100, 1)}
        for k, v in raw_scores.items()
    ]
    return pd.DataFrame(rows).set_index("Factor")


def generate_pdf(record: dict) -> bytes:
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    y = height - 55
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "Diabetes Risk & BMI Assessment Report")

    y -= 24
    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Generated: {record['timestamp']}")

    y -= 30
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Patient Information & Vitals")

    lines = [
        f"Patient Name: {record['patient_name'] or 'N/A'}",
        f"Sex: {record['sex']}",
        f"Age: {record['age']} years",
        f"Weight: {record['weight']:.1f} kg   |   Height: {record['height']:.1f} cm",
        f"BMI: {record['bmi']:.1f} kg/m^2 ({record['bmi_category']})",
        f"Glucose: {record['glucose']:.1f} mg/dL",
        f"Blood Pressure: {record['systolic_bp']:.0f} / {record['diastolic_bp']:.0f} mmHg",
    ]
    c.setFont("Helvetica", 11)
    for line in lines:
        y -= 20
        c.drawString(60, y, line)

    y -= 30
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Model Assessment")

    y -= 20
    c.setFont("Helvetica", 11)
    c.drawString(60, y, f"Result: {record['risk_label']}")
    y -= 20
    c.drawString(60, y, f"Positive Probability: {record['prob_positive'] * 100:.1f}%")
    y -= 20
    c.drawString(60, y, f"Model Test Accuracy: {record['accuracy'] * 100:.1f}%")

    y -= 38
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(
        50,
        y,
        "Disclaimer: Academic preliminary screening tool only. Not a medical diagnosis.",
    )

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer.getvalue()


pipeline, accuracy, source_label = load_and_train_model()

with st.sidebar:
    st.title("Clinical Navigation")
    page = st.radio(
        "Section",
        ["Patient Assessment", "Model Overview"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    threshold = st.slider("Decision Threshold", 0.30, 0.70, 0.50, 0.05)
    st.caption("Model: Pipeline (StandardScaler + MLPClassifier)")
    st.caption(f"Test Accuracy: {accuracy * 100:.1f}%")
    st.caption(f"Source: {source_label}")

if page == "Model Overview":
    st.title("Model & Pipeline Overview")
    with st.container(border=True):
        st.write(
            "**Architecture:** `StandardScaler` + `MLPClassifier` inside a scikit-learn `Pipeline` "
            "trained on `Glucose`, `BloodPressure`, `BMI`, and `Age`."
        )
        st.write(
            "**Scope:** Academic preliminary screening tool only; not a substitute for clinical diagnosis."
        )
else:
    st.title("Diabetes Risk & BMI Assessment")
    st.caption("Enter clinical measurements with units to evaluate BMI and neural-network risk.")

    col_input, col_output = st.columns([1.15, 1], gap="large")

    with col_input:
        with st.container(border=True):
            st.subheader("Patient Information")

            patient_name = st.text_input("Patient Name (Optional)", value="")
            sex = st.selectbox("Sex", ["Female", "Male"])

            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Age (years)", min_value=18, max_value=100, value=25, step=1)
                weight = st.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=62.0, step=0.5)
                glucose = st.number_input("Glucose (mg/dL)", min_value=40.0, max_value=450.0, value=92.0, step=1.0)
            with c2:
                height = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=165.0, step=0.5)
                systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=60.0, max_value=260.0, value=115.0, step=1.0)
                diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=40.0, max_value=160.0, value=75.0, step=1.0)

            bmi = weight / ((height / 100.0) ** 2)
            bmi_category = classify_bmi(bmi)

            st.markdown(
                f"""
                <div class="bmi-box">
                    <strong>Calculated BMI:</strong> {bmi:.1f} kg/m² &nbsp;|&nbsp; <strong>Category:</strong> {bmi_category}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if systolic_bp <= diastolic_bp:
                st.warning("Systolic BP should be greater than Diastolic BP.")
            elif (systolic_bp - diastolic_bp) < 15:
                st.warning("Pulse pressure (Systolic - Diastolic) is unusually narrow.")

            if glucose < 70 or glucose > 250:
                st.warning("Glucose reading is outside the typical routine range (70–250 mg/dL).")

            analyze_clicked = st.button("Analyze Diabetes Risk", use_container_width=True)

    if analyze_clicked:
        X_user = pd.DataFrame(
            [[glucose, systolic_bp, bmi, age]],
            columns=["Glucose", "BloodPressure", "BMI", "Age"],
        )
        prob_pos = float(pipeline.predict_proba(X_user)[0][1])
        prediction = 1 if prob_pos >= threshold else 0
        risk_label = "Positive / High Risk" if prediction == 1 else "Negative / Low Risk"

        st.session_state.analysis_result = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "patient_name": patient_name.strip(),
            "sex": sex,
            "age": int(age),
            "weight": float(weight),
            "height": float(height),
            "bmi": float(bmi),
            "bmi_category": bmi_category,
            "glucose": float(glucose),
            "systolic_bp": float(systolic_bp),
            "diastolic_bp": float(diastolic_bp),
            "prediction": prediction,
            "prob_positive": prob_pos,
            "risk_label": risk_label,
            "accuracy": accuracy,
        }

    with col_output:
        with st.container(border=True):
            st.subheader("Assessment Output")

            record = st.session_state.analysis_result
            if record is None:
                st.info("Fill in the patient measurements and click **Analyze Diabetes Risk**.")
            else:
                box_class = "result-high" if record["prediction"] == 1 else "result-low"
                st.markdown(
                    f"""
                    <div class="{box_class}">
                        <h4 style="margin:0 0 6px 0;">{record['risk_label']}</h4>
                        <p style="margin:0;">Assessed at: {record['timestamp']} | Probability: {record['prob_positive'] * 100:.1f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("#### Relative Factor Contribution")
                contrib_df = compute_factor_contributions(
                    record["glucose"],
                    record["systolic_bp"],
                    record["bmi"],
                    record["age"],
                )
                st.bar_chart(contrib_df)

                st.markdown("#### Reference Comparison")
                ref_df = pd.DataFrame(
                    {
                        "Patient": [record["glucose"], record["systolic_bp"], record["bmi"]],
                        "Reference": [100.0, 120.0, 22.0],
                    },
                    index=["Glucose (mg/dL)", "Systolic BP (mmHg)", "BMI (kg/m²)"],
                )
                st.bar_chart(ref_df)

                pdf_bytes = generate_pdf(record)
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_bytes,
                    file_name="diabetes_risk_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

                st.caption(
                    "Academic preliminary screening only; not a substitute for clinical diagnosis."
                )
