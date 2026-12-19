"""Build an anonymous NHANES 2017–2018 research dataset from CDC public files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen, Request
import numpy as np
import pandas as pd

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
FILES = ["DEMO_J", "BMX_J", "BPX_J", "GLU_J", "GHB_J", "DIQ_J"]
HERE = Path(__file__).resolve().parent
OUT = HERE / "nhanes_2017_2018.csv"
MANIFEST = HERE / "dataset_manifest.json"

def get_file(name, raw_dir=None):
    cached = None if raw_dir is None else Path(raw_dir) / f"{name}.xpt"
    if cached is not None and cached.is_file():
        raw = cached.read_bytes()
    else:
        with urlopen(Request(BASE + name + ".xpt", headers={"User-Agent":"NHANES Academic Research"}), timeout=30) as r:
            raw = r.read()
    data = pd.read_sas(BytesIO(raw), format="xport")
    if data["SEQN"].isna().any() or data["SEQN"].duplicated().any():
        raise ValueError(f"Missing or duplicate SEQN in {name}")
    return name, data, sha256(raw).hexdigest()

def prepare(raw_dir=None):
    with ThreadPoolExecutor(max_workers=6) as executor:
        datasets = list(executor.map(lambda n: get_file(n, raw_dir), FILES))
    tables = {name: df for name, df, _ in datasets}
    hashes = {name: digest for name, _, digest in datasets}
    demo = tables["DEMO_J"][["SEQN","RIDAGEYR","RIAGENDR","RIDEXPRG"]]
    bp = tables["BPX_J"].copy()
    # Mean of valid paired auscultatory readings, including fourth if present.
    sys, dia = [], []
    for i in range(1, 5):
        s, d = bp[f"BPXSY{i}"], bp[f"BPXDI{i}"]
        valid = s.notna() & d.notna() & (s > d) & (d > 1e-6)
        sys.append(s.where(valid)); dia.append(d.where(valid))
    bp["SystolicBP"] = pd.concat(sys,axis=1).mean(axis=1)
    bp["BloodPressure"] = pd.concat(dia,axis=1).mean(axis=1)
    bp = bp[["SEQN","SystolicBP","BloodPressure"]]
    data = demo.merge(tables["GLU_J"][["SEQN","LBXGLU","WTSAF2YR"]], on="SEQN", how="left", validate="one_to_one")
    for tab in [tables["BMX_J"][["SEQN","BMXBMI"]],bp,tables["GHB_J"][["SEQN","LBXGH"]],tables["DIQ_J"][["SEQN","DIQ010"]]]:
        data = data.merge(tab,on="SEQN",how="left",validate="one_to_one")
    counts = {"survey_records":len(data)}
    # Positive official fasting subsample weight means valid fasting protocol and blood specimen.
    data = data[data["WTSAF2YR"] > 1e-6].copy()
    counts["valid_fasting_subsample"] = len(data)
    # Public age is topcoded at 80, so exclude 80+ to keep age interpretable.
    data = data[data["RIDAGEYR"].between(20,79) & data["RIAGENDR"].isin([1,2])].copy()
    counts["adult_20_79"] = len(data)
    # Public pregnancy status is only released for women 20–44.
    # Exclude pregnant or unknown status in that identifiable group.
    pregnancy_group = (data["RIAGENDR"]==2) & data["RIDAGEYR"].between(20,44)
    data = data[(~pregnancy_group) | (data["RIDEXPRG"]==2)].copy()
    counts["after_pregnancy_filter"] = len(data)
    required = ["LBXGLU","BMXBMI","BloodPressure","SystolicBP","LBXGH"]
    valid_values = np.isfinite(data[required]).all(axis=1) & (data[required]>1e-6).all(axis=1)
    label_valid = data["DIQ010"].isin([1,2,3])
    data = data[valid_values & label_valid].copy()
    # Independent target definition: reported provider diagnosis OR elevated HbA1c.
    # Never use HbA1c or the questionnaire answer as model predictors.
    data["Outcome"] = ((data["DIQ010"]==1) | (data["LBXGH"]>=6.5)).astype(int)
    data = data.rename(columns={"RIDAGEYR":"Age","RIAGENDR":"SexCode","LBXGLU":"Glucose",
                                "BMXBMI":"BMI","LBXGH":"HbA1c","DIQ010":"ReportedDiabetes"})
    columns = ["Glucose","BloodPressure","BMI","Age","SystolicBP","SexCode","HbA1c","ReportedDiabetes","Outcome"]
    out = data[columns].copy()
    for key in ["Age","SexCode","ReportedDiabetes","Outcome"]:
        out[key] = out[key].astype(int)
    # Remove respondent IDs; the public-derived analytic dataset contains no identifiers.
    out.to_csv(OUT,index=False,float_format="%.6f")
    counts.update(cleaned=len(out), negative=int((out.Outcome==0).sum()),
                  positive=int((out.Outcome==1).sum()), male=int((out.SexCode==1).sum()),
                  female=int((out.SexCode==2).sum()))
    manifest = {
        "source":"CDC/NCHS NHANES 2017–2018 public-use data",
        "sources":{name:BASE+name+".htm" for name in FILES},
        "raw_sha256":hashes,
        "csv_sha256":sha256(OUT.read_bytes()).hexdigest(),
        "counts":counts,
        "label":"DIQ010 == 1 OR HbA1c >= 6.5%; DIQ010 2/3 with HbA1c < 6.5% = negative; 7/9 excluded.",
        "eligibility":"Adults 20–79, positive fasting subsample weight (valid fasting protocol), complete positive measured predictors and HbA1c, valid diabetes questionnaire. Pregnant or unknown pregnancy status excluded among women 20–44; publicly reported status unavailable for other ages.",
        "bp":"Mean of valid positive paired systolic/diastolic readings; only diastolic is a model predictor.",
        "survey_note":"Weights used for fasting eligibility, not weighted estimation. Metrics describe the analytic sample only, not US prevalence or clinical performance.",
    }
    MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(counts,indent=2))
    return out,manifest

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir",type=Path,default=None,help="Optional local directory with official XPT files")
    options=parser.parse_args()
    prepare(options.raw_dir)
