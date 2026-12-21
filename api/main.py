import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from fastapi import FastAPI
from pydantic import BaseModel
from skillforge.predict import predict_one
app = FastAPI(title="SkillForge AI", version="2.0.0")
class Employee(BaseModel):
    data: dict
@app.get("/health")
def health(): return {"status": "ok", "model": "calibrated attrition risk + offline interventions", "api_key_required": False}
@app.post("/predict")
def predict(emp: Employee): return predict_one(emp.data)
