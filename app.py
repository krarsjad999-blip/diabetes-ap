"""Academic diabetes classification demo; not a diagnostic or clinical tool."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

HERE = Path(__file__).resolve().parent
DATA_DESCRIPTION_URL = "https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017"
SOURCE = "CDC/NCHS NHANES 2017–2018 (prepared public-use cohort)"
COLUMNS = ["Glucose", "BloodPressure", "BMI", "Age", "SystolicBP", "SexCode", "HbA1c", "ReportedDiabetes", "Outcome"]
FEATURES = ["Glucose", "BloodPressure", "BMI", "Age"]
FEATURE_LABELS = {
    "Glucose": "Fasting plasma glucose (mg/dL)",
    "BloodPressure": "Diastolic BP (mmHg)",
    "BMI": "BMI (kg/m²)",
    "Age": "Age (years)",
}
FIXED_THRESHOLD = 0.50
SEED = 42
FASTING_CONTEXT = "Fasting plasma glucose (8 to under 24 hours)"
TARGET = "Self-reported clinician-diagnosed diabetes OR HbA1c ≥ 6.5% (research surrogate)."
DISCLAIMER = (
    "Academic demonstration only. This is a cross-sectional estimate of a research "
    "label, not a medical diagnosis or a probability of future diabetes. The score "
    "is not calibrated and must not guide treatment. A below-threshold result does "
    "not rule out diabetes; seek appropriate clinical assessment."
)


def load_dataset():
    """Load the prepared official-data CSV and its provenance manifest."""
    raw = (HERE / "nhanes_2017_2018.csv").read_bytes()
    manifest = json.loads((HERE / "dataset_manifest.json").read_text(encoding="utf-8"))
    return raw, manifest


def clean_dataset(raw, manifest):
    """Re-validate the prepared cohort and independent research label."""
    digest = sha256(raw).hexdigest()
    if digest != manifest["csv_sha256"]:
        raise ValueError("Dataset checksum does not match its manifest.")
    df = pd.read_csv(BytesIO(raw))
    if list(df.columns) != COLUMNS or len(df) != manifest["counts"]["cleaned"]:
        raise ValueError("Unexpected prepared NHANES table structure.")
    df = df.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Prepared dataset contains nonfinite records.")
    if (df[FEATURES] <= 0).any().any() or not df.Age.between(20,79).all():
        raise ValueError("Unexpected invalid clinical predictors.")
    if not df.SexCode.isin([1,2]).all() or not df.ReportedDiabetes.isin([1,2,3]).all():
        raise ValueError("Invalid demographic or questionnaire codes.")
    label = ((df.ReportedDiabetes == 1) | (df.HbA1c >= 6.5)).astype(int)
    if not (df.Outcome == label).all() or label.nunique() != 2:
        raise ValueError("Invalid research outcome label.")
    df["Outcome"] = label
    return df, {**manifest["counts"], "sha256": digest}



def make_models():
    return {
        "MLP (proposed)": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(24, 12), activation="relu", alpha=0.5,
                max_iter=1200, random_state=SEED,
            ),
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1200, random_state=SEED),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=1,
        ),
    }


def positive_scores(model, X):
    positive_index = list(model.classes_).index(1)
    return model.predict_proba(X)[:, positive_index]


def evaluate(y_true, scores, threshold=FIXED_THRESHOLD):
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall / sensitivity": recall_score(y_true, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "F1-score": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, scores),
        "Brier score": brier_score_loss(y_true, scores),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def train_models(cleaned, stats):
    """Keep the same stratified 80/20 split for all fixed, pre-specified models."""
    X_train, X_test, y_train, y_test = train_test_split(
        cleaned[FEATURES], cleaned["Outcome"],
        test_size=0.20, random_state=SEED, stratify=cleaned["Outcome"],
    )
    models = make_models()
    weights = compute_sample_weight(class_weight="balanced", y=y_train)
    metrics, roc_data, subgroup = {}, {}, {}
    for name, model in models.items():
        if name == "MLP (proposed)":
            model.fit(X_train, y_train, mlpclassifier__sample_weight=weights)
        elif name == "Logistic Regression":
            model.fit(X_train, y_train, logisticregression__sample_weight=weights)
        else:
            model.fit(X_train, y_train, sample_weight=weights)
        scores = positive_scores(model, X_test)
        metrics[name] = evaluate(y_test, scores)
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_data[name] = (fpr, tpr)
        if name == "MLP (proposed)":
            for code, sex in [(1, "Male"), (2, "Female")]:
                mask = cleaned.loc[X_test.index, "SexCode"].to_numpy() == code
                if mask.sum() and y_test.iloc[np.flatnonzero(mask)].nunique() == 2:
                    subgroup[sex] = {"N": int(mask.sum()), **evaluate(y_test.iloc[np.flatnonzero(mask)], scores[mask])}

    proposed = models["MLP (proposed)"]
    importance = permutation_importance(
        proposed, X_test, y_test, scoring="roc_auc",
        n_repeats=15, random_state=SEED, n_jobs=1,
    )
    importance_df = pd.DataFrame({
        "Feature": [FEATURE_LABELS[k] for k in FEATURES],
        "Mean ROC-AUC decrease": importance.importances_mean,
        "Standard deviation": importance.importances_std,
    }).set_index("Feature")
    return {
        "model": proposed,
        "metrics": metrics,
        "roc_data": roc_data,
        "subgroup": subgroup,
        "majority_accuracy": float((y_test == y_train.mode().iloc[0]).mean()),
        "importance": importance_df,
        "train_median": X_train.median(),
        "train_min": X_train.min(),
        "train_max": X_train.max(),
        "stats": {
            **stats, "training": len(X_train), "testing": len(X_test),
            "training_positive": int(y_train.sum()),
            "testing_positive": int(y_test.sum()),
        },
    }


def classify_bmi(bmi):
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def model_input(glucose, diastolic_bp, bmi, age):
    # NHANES model uses the mean DIASTOLIC readings, not systolic.
    return pd.DataFrame(
        [[glucose, diastolic_bp, bmi, age]], columns=FEATURES, dtype=float
    )


def validate_case(age, sex, context, pregnancy, glucose, systolic_bp, diastolic_bp,
                  bmi, train_min, train_max):
    errors = []
    if not all(np.isfinite([age, glucose, systolic_bp, diastolic_bp, bmi])):
        return ["All measurements must be finite numbers."]
    if min(age, glucose, systolic_bp, diastolic_bp, bmi) <= 0:
        errors.append("All measurements must be positive.")
    if not 20 <= age <= 79 or sex not in ("Female", "Male"):
        errors.append("The analytic cohort covers male and female adults aged 20–79.")
    if sex == "Female" and pregnancy != "No":
        errors.append("Pregnancy-related assessment is outside this demonstration.")
    if context != FASTING_CONTEXT:
        errors.append("The model supports only fasting plasma glucose, not a random, post-meal or OGTT measurement.")
    if systolic_bp <= diastolic_bp:
        errors.append("Systolic pressure must be greater than diastolic pressure.")
    elif systolic_bp - diastolic_bp < 15:
        errors.append("Narrow pulse-pressure consistency flag: recheck the measurements.")
    # These are empirical limits of the training data, not clinical reference intervals.
    observation = model_input(glucose, diastolic_bp, bmi, age).iloc[0]
    for feature in FEATURES:
        low, high = train_min[feature], train_max[feature]
        if not low <= observation[feature] <= high:
            errors.append(
                f"{FEATURE_LABELS[feature]} is outside the training range "
                f"({low:g}–{high:g}); no extrapolated score is shown."
            )
    return errors


def local_sensitivity(model, X, train_median):
    """Change one feature to its training median; not causal attribution."""
    base = float(positive_scores(model, X)[0])
    rows = []
    for feature in FEATURES:
        modified = X.copy()
        modified.loc[:, feature] = float(train_median[feature])
        new_score = float(positive_scores(model, modified)[0])
        rows.append({
            "Feature": FEATURE_LABELS[feature],
            "Score change (percentage points)": 100 * (new_score - base),
        })
    return pd.DataFrame(rows).set_index("Feature")


def generate_pdf(record):
    buffer = BytesIO()
    styles = getSampleStyleSheet()
    document = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=48, leftMargin=48,
        topMargin=48, bottomMargin=48,
    )
    paragraphs = [Paragraph("Diabetes Classification — Academic Report", styles["Title"])]
    paragraphs.append(Paragraph("Research demonstration; NOT a clinical report", styles["Heading2"]))
    lines = [
        ("Assessment time (UTC)", record["timestamp"]),
        ("Case label", record["case_label"] or "Not provided"),
        ("Sex", record["sex"]),
        ("Age", f'{record["age"]} years'),
        ("Height / weight", f'{record["height"]:.1f} cm / {record["weight"]:.1f} kg'),
        ("BMI", f'{record["bmi"]:.1f} kg/m² ({record["bmi_category"]})'),
        ("Glucose context", record["context"]),
        ("Glucose", f'{record["glucose"]:.1f} mg/dL'),
        ("Blood pressure", f'{record["systolic_bp"]:.0f}/{record["diastolic_bp"]:.0f} mmHg'),
        ("BP feature passed to model", "Diastolic pressure"),
        ("Model positive-class score (uncalibrated)", f'{record["score"]:.3f}'),
        ("Experimental decision threshold", f'{record["threshold"]:.2f}'),
        ("Model class relative to threshold", record["label"]),
        ("Holdout accuracy at fixed 0.50 threshold", f'{record["accuracy"]:.1%}'),
        ("Holdout ROC-AUC", f'{record["auc"]:.3f}'),
        ("Dataset", record["source"]),
    ]
    for label, value in lines:
        paragraphs.append(Paragraph(f"<b>{escape(label)}:</b> {escape(str(value))}", styles["BodyText"]))
        paragraphs.append(Spacer(1, 5))
    paragraphs.append(Spacer(1, 10))
    paragraphs.append(Paragraph(
        "Training cohort: NHANES 2017–2018 adults aged 20–79 of both sexes. "
        "External clinical validation is required. Research target: reported diagnosis or HbA1c ≥ 6.5%.", styles["BodyText"]
    ))
    paragraphs.append(Spacer(1, 8))
    paragraphs.append(Paragraph(escape(DISCLAIMER), styles["BodyText"]))
    document.build(paragraphs)
    return buffer.getvalue()


def main():
    import streamlit as st
    import matplotlib.pyplot as plt

    st.set_page_config(page_title="Diabetes Research | Intelligent Detection", page_icon="🩺", layout="wide")
    st.markdown("""
    <style>
    .stApp {background:#f5f8fc;}
    [data-testid="stSidebar"] {background:#eaf1f8;}
    [data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-radius:16px;}
    [data-testid="stMetric"] {background:white;border:1px solid #d8e5f0;border-radius:14px;padding:14px;}
    .stButton > button {background:#116d78;color:white;border:0;border-radius:10px;font-weight:650;}
    .stButton > button:hover {background:#0c5360;color:white;}
    .stButton > button:disabled {background:#e4e9ed;color:#687783;}
    .hero {background:linear-gradient(115deg,#112f48,#135966);border-radius:18px;padding:26px 30px;margin:4px 0 18px;color:white;}
    .hero h1 {font-size:2rem;letter-spacing:-.045em;color:#fff;line-height:1.2;margin:0 0 6px;padding:0;}
    .hero p {color:#d4ebef;font-size:1rem;margin:0;}
    .stMarkdown h2,.stMarkdown h3 {letter-spacing:-.02em;}
    </style>
    """, unsafe_allow_html=True)

    @st.cache_data(ttl=3600, show_spinner=False)
    def cached_dataset():
        return load_dataset()

    @st.cache_resource(show_spinner=False)
    def cached_training(raw, manifest):
        cleaned, stats = clean_dataset(raw, manifest)
        return train_models(cleaned, stats)

    try:
        with st.spinner("Loading real benchmark data and training models…"):
            raw, manifest = cached_dataset()
            source = SOURCE
            result = cached_training(raw, manifest)
    except Exception as error:
        st.title("Diabetes Classification | Research Demo")
        st.error("The genuine benchmark could not be loaded or validated. Prediction is disabled.")
        st.info("Keep nhanes_2017_2018.csv and dataset_manifest.json beside app.py, or run prepare_dataset.py to regenerate them from the CDC source. No artificial fallback is used.")
        st.caption(f"Technical detail: {type(error).__name__}")
        st.markdown(f"[Dataset description]({DATA_DESCRIPTION_URL})")
        st.stop()
        return

    model = result["model"]
    metrics = result["metrics"]["MLP (proposed)"]
    stats = result["stats"]
    with st.sidebar:
        st.title("Research navigation")
        page = st.radio("Section", ["Patient Assessment", "Model Overview"])
        threshold = st.slider("Experimental decision threshold", 0.30, 0.70, 0.50, 0.05)
        st.caption("Demonstration only. Holdout metrics always use the pre-specified 0.50 threshold.")
        st.metric("MLP test accuracy (0.50)", f'{metrics["Accuracy"]:.1%}')
        st.caption(f"Data source: {source}")
        if st.button("Clear assessment"):
            st.session_state.pop("assessment", None)

    st.markdown("""
    <div class="hero">
      <h1>Intelligent Diabetes Detection System</h1>
      <p>NHANES 2017–2018 · Neural network research &amp; model evaluation</p>
    </div>
    """, unsafe_allow_html=True)
    st.warning(DISCLAIMER)

    if page == "Model Overview":
        st.subheader("Data quality and training")
        cols = st.columns(4)
        for col, label, key in zip(cols, ["Survey participants", "Analytic cohort", "Training rows", "Holdout rows"],
                                   ["survey_records", "cleaned", "training", "testing"]):
            col.metric(label, stats[key])
        st.write(f'Eligible cohort: {stats["cleaned"]} adults — male: {stats["male"]}, female: {stats["female"]}; research label negative: {stats["negative"]}, positive: {stats["positive"]}.')
        flow = pd.DataFrame({
            "Preparation stage": ["Survey records","Valid fasting subsample","Age 20–79","After pregnancy-status filter","Complete valid measurements and label"],
            "Records": [stats["survey_records"], stats["valid_fasting_subsample"], stats["adult_20_79"], stats["after_pregnancy_filter"], stats["cleaned"]]
        }).set_index("Preparation stage")
        st.dataframe(flow, width="stretch")
        st.write(f'Training positive cases: {stats["training_positive"]}; holdout positive cases: {stats["testing_positive"]}.')
        st.caption("Stratified 80/20 split, random_state=42. Scaling is fitted only on the training fold. Balanced class sample weights are derived from training data only; holdout data are unchanged.")
        st.caption(f"Prepared CSV SHA-256: {stats['sha256']}")
        st.markdown(f"[NHANES official dataset documentation]({DATA_DESCRIPTION_URL})")
        st.write("**Research outcome:** " + TARGET)
        st.caption("HbA1c and diabetes-questionnaire responses construct the outcome and are deliberately excluded from the input features. No prospective diagnosis or population-prevalence claim is made.")
        st.info("This cohort includes US survey adults of both sexes, aged 20–79. Pregnancy status is publicly available for women aged 20–44; pregnant or unknown status in that group was excluded. Unweighted sample-level metrics are not US population estimates.")
        st.write("Proposed architecture: fasting glucose, diastolic BP, BMI, age → StandardScaler → MLP hidden layers (24, 12; ReLU, alpha=0.5) → binary score.")

        st.subheader("Holdout performance — identical split, fixed threshold 0.50")
        names = ["Accuracy", "Balanced accuracy", "Precision", "Recall / sensitivity", "Specificity", "F1-score", "ROC-AUC", "Brier score"]
        table = pd.DataFrame(result["metrics"]).T[names]
        st.dataframe(table.round(3), width="stretch")
        st.caption("Scores are proportions from 0 to 1. Lower Brier score is better; calibration itself has not been validated. Do not tune settings or thresholds on this holdout.")
        st.caption(f'Always-predict-majority baseline accuracy: {result["majority_accuracy"]:.1%}. Accuracy alone can be misleading on imbalanced data.')
        st.markdown("#### MLP performance by recorded sex")
        st.dataframe(pd.DataFrame(result["subgroup"]).T[["N","Accuracy","Recall / sensitivity","Specificity","ROC-AUC"]].round(3), width="stretch")
        st.caption("Exploratory subgroup estimates on the same holdout; sample sizes are limited and this does not establish fairness.")
        left, right = st.columns(2)
        with left:
            st.markdown("#### MLP confusion matrix")
            cm = pd.DataFrame([[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]],
                              index=["Actual negative", "Actual positive"],
                              columns=["Predicted negative", "Predicted positive"])
            st.dataframe(cm, width="stretch")
            st.caption(f'False negatives: {metrics["FN"]}; false positives: {metrics["FP"]}.')
        with right:
            fig, ax = plt.subplots(figsize=(5, 4))
            for name, (fpr, tpr) in result["roc_data"].items():
                ax.plot(fpr, tpr, label=f'{name} ({result["metrics"][name]["ROC-AUC"]:.3f})')
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0,1), ylim=(0,1), title="ROC curves")
            ax.legend(fontsize=7, loc="lower right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Global model importance")
        st.bar_chart(result["importance"][["Mean ROC-AUC decrease"]])
        st.dataframe(result["importance"].round(4), width="stretch")
        st.caption("Permutation importance measures average holdout performance change after shuffling each feature. It is not individual risk attribution or medical causation; negative values can occur.")
        st.write("Next steps: repeated cross-validation, probability calibration, threshold selection on separate validation data, and external validation on local mixed-gender cohorts.")
        return

    st.subheader("Case assessment — anonymous demonstration")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        with st.container(border=True):
            case_label = st.text_input("Case label (optional, no real patient name)", max_chars=50)
            sex = st.selectbox("Sex", ["Female", "Male", "Other / not specified"])
            pregnancy = st.selectbox("Pregnant?", ["No", "Yes", "Unknown"], help="Pregnancy assessments are outside this demo.") if sex == "Female" else "Not applicable"
            age = st.number_input("Age (years)", min_value=20, max_value=79, value=45, step=1)
            c1, c2 = st.columns(2)
            weight = c1.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=68.0, step=0.5)
            height = c2.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=165.0, step=0.5)
            bmi = weight / (height / 100.0) ** 2
            st.metric("Calculated BMI", f"{bmi:.1f} kg/m²", classify_bmi(bmi), delta_color="off")
            context = st.selectbox("Glucose measurement type", [
                FASTING_CONTEXT, "OGTT", "Random / after ordinary meal", "Unknown"
            ], index=3)
            glucose = st.number_input("Plasma glucose (mg/dL)", min_value=20.0, max_value=600.0, value=110.0)
            c1, c2 = st.columns(2)
            systolic_bp = c1.number_input("Systolic BP (mmHg)", min_value=50.0, max_value=300.0, value=115.0)
            diastolic_bp = c2.number_input("Diastolic BP (mmHg)", min_value=20.0, max_value=180.0, value=75.0)
            st.caption("The model uses diastolic BP. Use the mean of repeated, valid readings when available, matching the dataset preparation.")

            errors = validate_case(
                age, sex, context, pregnancy, glucose, systolic_bp, diastolic_bp,
                bmi, result["train_min"], result["train_max"],
            )
            for error in errors:
                st.warning(error)
            if glucose < 70 or glucose >= 200:
                st.warning("This glucose value requires clinical interpretation. This research tool cannot establish whether it is safe or diagnose diabetes.")
            consent = st.checkbox("I understand this is for academic demonstration, not healthcare.")
            signature = (case_label, sex, pregnancy, age, weight, height, context, glucose, systolic_bp, diastolic_bp, threshold, stats["sha256"], source)
            previous = st.session_state.get("assessment")
            if previous is not None and (previous["signature"] != signature or errors or not consent):
                st.session_state.pop("assessment", None)
            clicked = st.button("Analyze demo case", disabled=bool(errors) or not consent, width="stretch")

    if clicked and not errors and consent:
        X = model_input(glucose, diastolic_bp, bmi, age)
        score = float(positive_scores(model, X)[0])
        label = "Above / at model threshold" if score >= threshold else "Below model threshold"
        st.session_state["assessment"] = {
            "signature": signature, "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "case_label": case_label.strip(), "sex": sex, "age": age, "weight": weight,
            "height": height, "bmi": bmi, "bmi_category": classify_bmi(bmi),
            "context": context, "glucose": glucose, "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp, "score": score, "label": label,
            "threshold": threshold, "accuracy": metrics["Accuracy"], "auc": metrics["ROC-AUC"],
            "source": source,
        }

    with right:
        with st.container(border=True):
            st.subheader("Assessment output")
            record = st.session_state.get("assessment")
            if record is None:
                st.info("Select the correct measurement type, review the validation messages and analyze an eligible demo case.")
            else:
                st.metric("Positive-class model score (uncalibrated)", f'{record["score"]:.3f}')
                st.write(f'**{record["label"]}** · threshold {record["threshold"]:.2f}')
                st.caption(f'Assessed at {record["timestamp"]}. A class score is not personal disease probability.')
                X = model_input(record["glucose"], record["diastolic_bp"], record["bmi"], record["age"])

                st.caption("Research label: " + TARGET)
                st.markdown("#### Case-specific sensitivity")
                st.bar_chart(local_sensitivity(model, X, result["train_median"]))
                st.caption("Change in model score when one input is replaced by its training median. Other inputs are kept fixed. This is not causal or clinical factor attribution.")
                st.markdown("#### Comparison with training records")
                reference = pd.DataFrame({
                    "Case value": X.iloc[0],
                    "Training median": result["train_median"],
                    "Training minimum": result["train_min"],
                    "Training maximum": result["train_max"],
                }).rename(index=FEATURE_LABELS)
                st.dataframe(reference.round(2), width="stretch")
                st.caption("Columns show empirical dataset statistics, not medical normal ranges.")
                st.download_button(
                    "Download academic PDF report", data=generate_pdf(record),
                    file_name="diabetes_research_report.pdf", mime="application/pdf",
                    width="stretch",
                )
                st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
