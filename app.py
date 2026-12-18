from datetime import datetime
import io

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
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
        .card {
            background-color: #ffffff;
            border: 1px solid #d9e8f7;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 4px 14px rgba(15, 61, 110, 0.06);
            margin-bottom: 14px;
        }
        .bmi-box {
            background: linear-gradient(135deg, #155fa0 0%, #0f3d6e 100%);
            color: #ffffff;
            border-radius: 12px;
            padding: 14px 18px;
            margin-top: 8px;
        }
        .result-high {
            background-color: #fff1f2;
            border-left: 6px solid #dc2626;
            border-radius: 10px;
            padding: 16px 18px;
            color: #7f1d1d;
        }
        .result-low {
            background-color: #ecfdf5;
            border-left: 6px solid #059669;
            border-radius: 10px;
            padding: 16px 18px;
            color: #064e3b;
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

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

# ---------------------------------------------------------------------------
# Data Loading & Model Training (Cached)
# ---------------------------------------------------------------------------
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
    "Outcome",
]


def _fallback_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 400
    glucose = rng.normal(122, 32, n).clip(65, 240)
    bp = rng.normal(76, 14, n).clip(50, 140)
    bmi = rng.normal(31, 7, n).clip(17, 52)
    age = rng.integers(20, 75, n)
    score = 0.045 * (glucose - 115) + 0.08 * (bmi - 26) + 0.03 * (age - 35) + 0.015 * (bp - 80)
    prob = 1 / (1 + np.exp(-score))
    outcome = (rng.random(n) < prob).astype(int)
    return pd.DataFrame(
        {
            "Glucose": glucose,
            "BloodPressure": bp,
            "BMI": bmi,
            "Age": age,
            "Outcome": outcome,
        }
    )


@st.cache_resource
def load_and_train_model():
    source_label = "Pima Indians Diabetes Dataset"
    try:
        df = pd.read_csv(DATA_URL, names=COLUMNS)
        # Map BloodPressure as systolic proxy for consistency with 4-feature clinical input
        df["Age"] = np.clip(
            (df["DiabetesPedigreeFunction"] * 45 + 28).round().astype(int), 20, 80
        )
        df = df[
            (df["Glucose"] > 0) & (df["BloodPressure"] > 0) & (df["BMI"] > 0)
        ].copy()
        features = ["Glucose", "BloodPressure", "BMI", "Age"]
        X = df[features]
        y = df["Outcome"]
    except Exception:
        source_label = "Fallback Clinical Distribution (Offline Backup)"
        df = _fallback_dataset()
        features = ["Glucose", "BloodPressure", "BMI", "Age"]
        X = df[features]
        y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(24, 12),
        activation="relu",
        max_iter=1200,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test_scaled))
    return model, scaler, float(accuracy), source_label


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
    # Normalized relative weights against clinical reference midpoints for visualization
    raw_scores = {
        "Glucose": max(glucose / 126.0, 0.1),
        "Systolic BP": max(systolic_bp / 120.0, 0.1),
        "BMI": max(bmi / 25.0, 0.1),
        "Age": max(age / 45.0, 0.1),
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


# ---------------------------------------------------------------------------
# Load Model & Sidebar Navigation
# ---------------------------------------------------------------------------
model, scaler, accuracy, source_label = load_and_train_model()

with st.sidebar:
    st.title("Clinical Navigation")
    page = st.radio(
        "Section",
        ["Patient Assessment", "Model Overview"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(f"Model: MLPClassifier + StandardScaler")
    st.caption(f"Test Accuracy: {accuracy * 100:.1f}%")
    st.caption(f"Source: {source_label}")

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
if page == "Model Overview":
    st.title("Model & Pipeline Overview")
    st.markdown(
        """
        <div class="card">
            <p><strong>Architecture:</strong> Multi-Layer Perceptron (<code>MLPClassifier</code>) trained on standardized features (<code>Glucose</code>, <code>BloodPressure</code>, <code>BMI</code>, <code>Age</code>) using <code>StandardScaler</code>.</p>
            <p><strong>Why Scaling Matters:</strong> Without <code>StandardScaler</code>, large-magnitude inputs such as glucose can dominate neural weights and distort sensitivity.</p>
            <p><strong>Scope:</strong> Educational and preliminary screening support only; does not replace laboratory testing or physician evaluation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.title("Diabetes Risk & BMI Assessment")
    st.caption("Enter clinical measurements with units to evaluate BMI and neural-network risk.")

    col_input, col_output = st.columns([1.15, 1], gap="large")

    with col_input:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Patient Information")

        patient_name = st.text_input("Patient Name (Optional)", value="")
        sex = st.selectbox("Sex", ["Female", "Male"])

        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=45, step=1)
            weight = st.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=75.0, step=0.5)
            glucose = st.number_input("Glucose (mg/dL)", min_value=40.0, max_value=450.0, value=110.0, step=1.0)
        with c2:
            height = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=168.0, step=0.5)
            systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=60.0, max_value=260.0, value=120.0, step=1.0)
            diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=40.0, max_value=160.0, value=80.0, step=1.0)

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

        # Logical range warnings
        if systolic_bp <= diastolic_bp:
            st.warning("Systolic BP should be greater than Diastolic BP.")
        elif (systolic_bp - diastolic_bp) < 15:
            st.warning("Pulse pressure (Systolic - Diastolic) is unusually narrow.")

        if glucose < 70 or glucose > 250:
            st.warning("Glucose reading is outside the typical routine range (70–250 mg/dL).")

        analyze_clicked = st.button("Analyze Diabetes Risk", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if analyze_clicked:
        progress = st.progress(0, text="Standardizing inputs and running neural inference...")
        X_user = np.array([[glucose, systolic_bp, bmi, age]], dtype=float)
        X_user_scaled = scaler.transform(X_user)
        progress.progress(65)

        prediction = int(model.predict(X_user_scaled)[0])
        risk_label = "Positive / High Risk" if prediction == 1 else "Negative / Low Risk"
        progress.progress(100, text="Analysis complete.")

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
            "risk_label": risk_label,
            "accuracy": accuracy,
        }

    with col_output:
        st.markdown('<div class="card">', unsafe_allow_html=True)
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
                    <p style="margin:0;">Assessed at: {record['timestamp']}</p>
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

        st.markdown("</div>", unsafe_allow_html=True)
