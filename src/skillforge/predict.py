import json, pathlib
import joblib, pandas as pd
from .interventions import GUARDRAILS, recommend
ROOT = pathlib.Path(__file__).resolve().parents[2]
_bundle = None
def load_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(ROOT / "models" / "skillforge_model.joblib")
    return _bundle
def predict_one(emp: dict) -> dict:
    b = load_bundle(); features = b["features"]
    row = {f: emp.get(f) for f in features}
    proba = float(b["model"].predict_proba(pd.DataFrame([row]))[0, 1])
    return {"attrition_risk": round(proba, 4), "threshold": b["threshold"],
            "flag_for_supportive_review": bool(proba >= b["threshold"]),
            "interventions": recommend(emp, proba), "guardrails": GUARDRAILS,
            "note": "Benchmark model on fictional IBM HR data. Not an employment decision tool."}
