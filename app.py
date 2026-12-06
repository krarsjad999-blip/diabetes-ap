from datetime import datetime
import io
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import streamlit as st

st.set_page_config(
    page_title="Intelligent Diabetes Detection System",
    page_icon="🩺",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #eaf3fc;
        color: #0b2545;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #073b7a 0%, #0d5bb5 65%, #1677d2 100%);
    }
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        background-color: rgba(255, 255, 255, 0.08);
        padding: 6px 10px;
        border-radius: 7px;
        margin-bottom: 4px;
    }
    .banner-box {
        background: linear-gradient(90deg, #0b4f9c 0%, #1976d2 55%, #2998e5 100%);
        color: #ffffff;
        padding: 16px 22px;
        border-radius: 10px;
        border: 1px solid #90caf9;
        margin-bottom: 14px;
    }
    .card-box {
        background-color: #ffffff;
        border: 1.5px solid #90caf9;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 14px;
        box-shadow: 0 2px 6px rgba(13, 71, 161, 0.06);
    }
    .bmi-card {
        background-color: #e3f2fd;
        border: 1.5px solid #42a5f5;
        border-radius: 8px;
        padding: 8px 10px;
        text-align: center;
        color: #0b2545;
    }
    .stButton > button {
        background: linear-gradient(90deg, #0b57d0 0%, #1976d2 100%);
        color: #ffffff !important;
        font-weight: 600;
        border-radius: 8px;
        border: none;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #0842a0 0%, #0d47a1 100%);
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_and_train():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    cols = [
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
    df = pd.read_csv(url, names=cols)
    df = df[(df["Glucose"] > 0) & (df["BloodPressure"] > 0) & (df["BMI"] > 0)]

    X = df[["Glucose", "BloodPressure", "BMI", "Age"]]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=600, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test)) * 100
    return model, acc


def generate_pdf(data, timestamp_str):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    _, height = letter

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, height - 50, "Intelligent Diabetes Detection System - Report")

    pdf.setFont("Helvetica", 11)
    pdf.drawString(50, height - 78, f"Date & Time: {timestamp_str}")
    pdf.drawString(50, height - 102, f"Patient Name: {data['name']}")
    pdf.drawString(50, height - 122, f"Age: {data['age']} years | Gender: {data['gender']}")
    pdf.drawString(
        50,
        height - 142,
        f"Weight: {data['weight']} kg | Height: {data['height']} cm | BMI: {data['bmi']:.1f}",
    )
    pdf.drawString(50, height - 162, f"Blood Glucose: {data['glucose']:.1f} mg/dL")
    pdf.drawString(
        50,
        height - 182,
        f"Blood Pressure: {data['systolic']:.0f}/{data['diastolic']:.0f} mmHg",
    )

    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(50, height - 214, f"Prediction: {data['prediction_text']}")
    pdf.drawString(50, height - 234, f"Risk Level: {data['risk_level']}")

    pdf.setFont("Helvetica", 10)
    pdf.drawString(
        50,
        height - 268,
        "Disclaimer: For academic and preliminary screening use only. Consult a physician.",
    )

    pdf.save()
    buffer.seek(0)
    return buffer


model, test_acc = load_and_train()

st.sidebar.markdown("### Shatt Al-Arab University College")
st.sidebar.caption("Medical Device Engineering Technology")
st.sidebar.markdown("---")

nav_page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Patient Data", "Prediction", "Results", "Report (PDF)", "About"],
)

st.sidebar.markdown("---")
st.sidebar.write(f"Test Accuracy: **{test_acc:.1f}%**")

st.markdown(
    """
    <div class="banner-box">
        <h2 style="margin:0;">Intelligent Diabetes Detection System</h2>
        <p style="margin:4px 0 0 0; opacity:0.95;">
            Biomedical Screening &amp; Clinical Decision Support Interface
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "patient_input" not in st.session_state:
    st.session_state["patient_input"] = {
        "name": "Fatima",
        "age": 22,
        "gender": "Female",
        "weight": 72.0,
        "height": 165.0,
        "glucose": 110.0,
        "systolic": 120.0,
        "diastolic": 79.0,
    }

curr = st.session_state["patient_input"]

if nav_page in ["Dashboard", "Patient Data", "Prediction"]:
    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.subheader("Patient Information")

        r1_c1, r1_c2, r1_c3 = st.columns(3)
        with r1_c1:
            name = st.text_input("Patient Name", value=curr["name"])
        with r1_c2:
            age = st.number_input("Age (years)", min_value=1, max_value=110, value=int(curr["age"]))
        with r1_c3:
            gender = st.selectbox(
                "Gender",
                ["Female", "Male"],
                index=0 if curr["gender"] == "Female" else 1,
            )

        r2_c1, r2_c2, r2_c3 = st.columns(3)
        with r2_c1:
            weight = st.number_input(
                "Weight (kg)", min_value=20.0, max_value=250.0, value=float(curr["weight"]), step=0.5
            )
        with r2_c2:
            height = st.number_input(
                "Height (cm)", min_value=90.0, max_value=230.0, value=float(curr["height"]), step=0.5
            )
        bmi = weight / ((height / 100.0) ** 2)
        if bmi < 18.5:
            bmi_status = "Underweight"
        elif bmi < 25.0:
            bmi_status = "Normal"
        elif bmi < 30.0:
            bmi_status = "Overweight"
        else:
            bmi_status = "Obese"
        with r2_c3:
            st.markdown(
                f'<div class="bmi-card"><small>BMI (kg/m²)</small><br><b>{bmi:.1f}</b><br><small>{bmi_status}</small></div>',
                unsafe_allow_html=True,
            )

        r3_c1, r3_c2 = st.columns([1.0, 1.2])
        with r3_c1:
            st.write("Blood Glucose")
            glucose = st.number_input(
                "Glucose (mg/dL)",
                min_value=30.0,
                max_value=450.0,
                value=float(curr["glucose"]),
                step=1.0,
            )
        with r3_c2:
            st.write("Blood Pressure (mmHg)")
            bp_c1, bp_c2 = st.columns(2)
            with bp_c1:
                systolic = st.number_input(
                    "Systolic",
                    min_value=60.0,
                    max_value=240.0,
                    value=float(curr["systolic"]),
                    step=1.0,
                )
            with bp_c2:
                diastolic = st.number_input(
                    "Diastolic",
                    min_value=40.0,
                    max_value=150.0,
                    value=float(curr["diastolic"]),
                    step=1.0,
                )

        if systolic <= diastolic:
            st.warning("Systolic BP should be higher than Diastolic BP.")
        elif (systolic - diastolic) < 15:
            st.warning("Gap between Systolic and Diastolic BP is narrow; check inputs.")

        if glucose < 50 or glucose > 350:
            st.warning("Blood glucose value is outside typical routine screening range.")

        act_c1, act_c2 = st.columns([2, 1])
        with act_c1:
            run_btn = st.button("Analyze Diabetes Risk", use_container_width=True)
        with act_c2:
            clear_btn = st.button("Clear", use_container_width=True)

        if clear_btn:
            st.session_state["patient_input"] = {
                "name": "",
                "age": 25,
                "gender": "Female",
                "weight": 65.0,
                "height": 165.0,
                "glucose": 100.0,
                "systolic": 120.0,
                "diastolic": 80.0,
            }
            st.session_state.pop("analysis_result", None)
            st.rerun()

        if run_btn:
            st.session_state["patient_input"] = {
                "name": name,
                "age": age,
                "gender": gender,
                "weight": weight,
                "height": height,
                "glucose": glucose,
                "systolic": systolic,
                "diastolic": diastolic,
            }
            features = np.array([[glucose, systolic, bmi, age]])
            pred = int(model.predict(features)[0])
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

            risk_score_proxy = (
                max(0.0, (glucose - 70.0) / 130.0) * 0.45
                + max(0.0, (bmi - 18.5) / 20.0) * 0.25
                + max(0.0, (age - 20.0) / 60.0) * 0.15
                + max(0.0, (systolic - 100.0) / 80.0) * 0.15
            )
            total_w = max(risk_score_proxy, 1e-6)
            contrib_df = pd.DataFrame(
                {
                    "Relative Weight": [
                        round(max(0.0, (glucose - 70.0) / 130.0) * 0.45 / total_w * 100, 1),
                        round(max(0.0, (bmi - 18.5) / 20.0) * 0.25 / total_w * 100, 1),
                        round(max(0.0, (age - 20.0) / 60.0) * 0.15 / total_w * 100, 1),
                        round(max(0.0, (systolic - 100.0) / 80.0) * 0.15 / total_w * 100, 1),
                    ]
                },
                index=["Blood Glucose", "BMI", "Age", "Systolic BP"],
            )

            st.session_state["analysis_result"] = {
                "name": name.strip() or "Patient",
                "age": age,
                "gender": gender,
                "weight": weight,
                "height": height,
                "bmi": bmi,
                "glucose": glucose,
                "systolic": systolic,
                "diastolic": diastolic,
                "pred": pred,
                "prediction_text": "Positive (Elevated Risk)" if pred == 1 else "Negative (Lower Risk)",
                "risk_level": "High / Elevated" if pred == 1 else "Low",
                "timestamp": now_str,
                "contrib_df": contrib_df,
            }

        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.subheader("Prediction Result & Key Factors")

        if "analysis_result" in st.session_state:
            res = st.session_state["analysis_result"]
            if res["pred"] == 1:
                st.error(f"Result: {res['prediction_text']} | Risk Level: {res['risk_level']}")
            else:
                st.success(f"Result: {res['prediction_text']} | Risk Level: {res['risk_level']}")

            st.caption(f"Assessed on: {res['timestamp']} for {res['name']}")
            st.write("Key Input Factors (Relative Contribution)")
            st.bar_chart(res["contrib_df"])

            pdf_file = generate_pdf(res, res["timestamp"])
            st.download_button(
                label="Generate Report (PDF)",
                data=pdf_file,
                file_name=f"{res['name']}_diabetes_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.info("Enter patient measurements and click 'Analyze Diabetes Risk' to view results.")

        st.markdown("</div>", unsafe_allow_html=True)

elif nav_page == "Results":
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.subheader("Detailed Results & Readings Comparison")
    if "analysis_result" in st.session_state:
        res = st.session_state["analysis_result"]
        st.write(f"**Patient:** {res['name']} | **Result:** {res['prediction_text']}")
        comp_df = pd.DataFrame(
            {
                "Patient Reading": [res["glucose"], res["systolic"], res["bmi"]],
                "Reference Limit": [140.0, 120.0, 25.0],
            },
            index=["Glucose (mg/dL)", "Systolic BP (mmHg)", "BMI (kg/m²)"],
        )
        st.bar_chart(comp_df)
    else:
        st.info("No analysis run yet.")
    st.markdown("</div>", unsafe_allow_html=True)

elif nav_page == "Report (PDF)":
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.subheader("Clinical Screening Report")
    if "analysis_result" in st.session_state:
        res = st.session_state["analysis_result"]
        st.json(
            {
                "Date & Time": res["timestamp"],
                "Patient Name": res["name"],
                "Age": res["age"],
                "Gender": res["gender"],
                "BMI": round(res["bmi"], 1),
                "Glucose (mg/dL)": res["glucose"],
                "Blood Pressure (mmHg)": f"{res['systolic']:.0f}/{res['diastolic']:.0f}",
                "Result": res["prediction_text"],
            }
        )
        pdf_file = generate_pdf(res, res["timestamp"])
        st.download_button(
            label="Download PDF Report",
            data=pdf_file,
            file_name=f"{res['name']}_diabetes_report.pdf",
            mime="application/pdf",
        )
    else:
        st.info("Run an analysis first to generate a report.")
    st.markdown("</div>", unsafe_allow_html=True)

else:
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.subheader("About This System")
    st.write(
        "This academic prototype uses a Multi-Layer Perceptron (MLP) classifier trained on clinical "
        "features (Glucose, Blood Pressure, BMI, and Age) to support preliminary diabetes risk screening."
    )
    st.write(
        "Note: This application is designed for educational and demonstration purposes and does not "
        "replace laboratory diagnostics or professional medical evaluation."
    )
    st.markdown("</div>", unsafe_allow_html=True)
