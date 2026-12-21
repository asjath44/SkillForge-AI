import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import numpy as np, pandas as pd
from skillforge.data import AUDIT_ONLY, feature_columns, load, split
from skillforge.interventions import recommend, GUARDRAILS
from skillforge.model import choose_threshold, candidates
from skillforge.predict import predict_one
from skillforge.cli import DEMO
def test_protected_attrs_excluded():
    df = load(); feats = feature_columns(df)
    assert not set(AUDIT_ONLY) & set(feats)
def test_split_stratified_no_overlap():
    df = load(); a,b,c = split(df)
    assert len(a)+len(b)+len(c) == len(df)
    for part in (a,b,c): assert 0.10 < part["Attrition"].mean() < 0.22
def test_interventions_supportive_and_specific():
    r = recommend(DEMO, 0.8); drivers = {x["driver"] for x in r}
    assert "Overtime" in drivers and all(x["skill_development"] for x in r)
    assert any("never" in g for g in GUARDRAILS)
def test_threshold_respects_capacity():
    y = np.array([0,1]*100); p = np.linspace(0,1,200)
    thr,_ = choose_threshold(y,p,max_flag_rate=0.30)
    assert (p>=thr).mean() <= 0.30
def test_predict_one_contract():
    r = predict_one(DEMO)
    assert 0 <= r["attrition_risk"] <= 1 and r["interventions"] and "fictional" in r["note"]
def test_pipeline_handles_unseen_category():
    df = load(); feats = feature_columns(df); a,b,c = split(df)
    pipe = candidates(a, feats)["logistic_regression"].fit(a[feats], a["Attrition"])
    row = b[feats].iloc[[0]].copy(); row["JobRole"] = "Brand New Role"
    assert 0 <= pipe.predict_proba(row)[0,1] <= 1
def test_no_gemini_dependency():
    import pathlib as pl
    root = pl.Path(__file__).resolve().parents[1]
    for f in list((root/"src").rglob("*.py")) + [root/"requirements.txt"]:
        txt = f.read_text().lower()
        assert "google.generativeai" not in txt and "import google" not in txt, f
