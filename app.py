"""Academic diabetes classification demo; not a diagnostic or clinical tool."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import base64
import gzip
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


# The original, anonymized CDC-derived research sample is embedded losslessly.
EMBEDDED_DATA = (
    'H4sIAAAAAAACA5V9264lSW7d+3xLoRFkMG6Psg3YfjAsWF9gjRqGABljaEaA/fc+mVUnuRixmLvVTz09tWvnzsyIIB'
    'fX5T//y7/9+S9//f3Hf/iXv/zln/7+X3//61//7V+//td/+68//u5//f7jH/7fX//2l3/55z//h7//8Q+//9//+Jd/'
    '+v3Hf/nHv5M///gfv/+fv/zr337/p//0z//zH3//2+9//fHf/+1vf/7L//79T6L6W7n/+TH6979p/W38/Lfef4g9f0'
    'J/9N/057/WH+VPUsb3/9P7b/36Z/xQ+a3+/G/t67Pl63/d//yQH+37L9Wvzy55Ptq+/4jab+3Xn9AfIvP7r7w+Kv7R'
    'ub4/uspzZc81WvshNftWKfZ87fj+M7X9tn79t/L1Wb8LX59V/Cy75Prb9M+KPnfh67MTfu38/mjzv3781n/929dHy/'
    'JLtu/ruX9tfZ5P+f7b63M/2teNas9vv35twSv2Z/v89fV5ttrvmwyf7fjZft7lr8/+urLx9b3+zK/Ptu+/Rv4k8jyh'
    '/lyzPn9kfP1GnXiXK3yvPN82niek6zfza/ZnqPvTfa756659/97nbvav77WVvRk6YB183+fy/RBbw89e6wB+73geUf'
    'elsr4f0f1iwK3q33/nz1vlL+TzvtfxfWXNvl7Iil+LL6Tg937f5vH9vcPibe7ff+n9vXCr/I18HpF9/SkNrxU8ovk8'
    'oetvOb63fj2iVsgj+vm9z9/a7fnscwXXbdZJXqufj7ecv/frEQ34rOL3wmfXszCG3xJ7HtH6+mhNFuDyRWRwp379Cf'
    'u6TBF/Qu15U6+PrvOd+rrE7y30aw1pSS742hC+H9CE9ff9gL5uci2428ADWgPusf/Y7z8hL0vI99b2PIavO/NrY6h2'
    'f/T51nCf4DSYBT77vfp031sXfbT+a+W5sv71vVZx5eJOVX2HFDhKvl+Lr2crhssvnGCdPNz5/Qzt+r2KryPcKpXnPF'
    'jP3/918ny/UyNe87M+rmWw2CY3vjcG256Q4c/1o6T7fuRvyNddLiN5HaVMssfV7z/S5v1OZU+I3SlfkF+fbeGlgnNo'
    'VXLoPsvgulF4hD0P6LpR1X8aHGHP7mszlidfjwT2ZVh+vl88+3JtWGMch72/kP7CPz/wXvUd90f5cNg/74rpjxV2KX'
    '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'
)
EMBEDDED_MANIFEST = '{\n  "source": "CDC/NCHS NHANES 2017–2018 public-use data",\n  "sources": {\n    "DEMO_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",\n    "BMX_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.htm",\n    "BPX_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPX_J.htm",\n    "GLU_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/GLU_J.htm",\n    "GHB_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/GHB_J.htm",\n    "DIQ_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DIQ_J.htm"\n  },\n  "raw_sha256": {\n    "DEMO_J": "c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec",\n    "BMX_J": "8d675e42d8826ac98714b2c3dd4c5138a5e353fb4424f7eff5e6db4a01ce838a",\n    "BPX_J": "f98f1d9a4c18173e715c749b4294f6f1525140d5ad5751316bb17cc038fb3423",\n    "GLU_J": "5b38897d0d7bfbc69dd9ca74ffdaf2f6a9bed5a91d4a7bf46e07f1332cc3379e",\n    "GHB_J": "35f07094573a0061a03ed609a5a363b34eb1b1c7065d1623b43d72e132a8a654",\n    "DIQ_J": "1ecbf5360dfc331d1efbf32198553dc30e9a1f4cff0a907ed30ca72bac797f89"\n  },\n  "csv_sha256": "8035fda8add802f78f827423a0486395c45948206d360721535e56727c265427",\n  "counts": {\n    "survey_records": 9254,\n    "valid_fasting_subsample": 2711,\n    "adult_20_79": 2138,\n    "after_pregnancy_filter": 2112,\n    "cleaned": 1995,\n    "negative": 1599,\n    "positive": 396,\n    "male": 962,\n    "female": 1033\n  },\n  "label": "DIQ010 == 1 OR HbA1c >= 6.5%; DIQ010 2/3 with HbA1c < 6.5% = negative; 7/9 excluded.",\n  "eligibility": "Adults 20–79, positive fasting subsample weight (valid fasting protocol), complete positive measured predictors and HbA1c, valid diabetes questionnaire. Pregnant or unknown pregnancy status excluded among women 20–44; publicly reported status unavailable for other ages.",\n  "bp": "Mean of valid positive paired systolic/diastolic readings; only diastolic is a model predictor.",\n  "survey_note": "Weights used for fasting eligibility, not weighted estimation. Metrics describe the analytic sample only, not US prevalence or clinical performance."\n}'

def load_dataset():
    """Load the embedded official-data CSV and its provenance manifest."""
    raw = gzip.decompress(base64.b64decode(EMBEDDED_DATA, validate=True))
    manifest = json.loads(EMBEDDED_MANIFEST)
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
        st.info("Check that the complete app.py was uploaded without edits to the embedded dataset. No artificial fallback is used.")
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
