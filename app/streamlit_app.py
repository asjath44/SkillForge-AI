import pathlib, sys, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import streamlit as st
from skillforge.cli import DEMO
from skillforge.predict import predict_one
st.title("SkillForge AI - Retention Support")
st.warning("Benchmark on fictional IBM HR data. Supportive conversation prompt only - never an employment decision.")
emp = dict(DEMO)
emp["OverTime"] = st.selectbox("OverTime", ["Yes","No"], index=0)
emp["JobSatisfaction"] = st.slider("Job satisfaction (1-4)",1,4,2)
emp["EnvironmentSatisfaction"] = st.slider("Environment satisfaction (1-4)",1,4,2)
emp["WorkLifeBalance"] = st.slider("Work-life balance (1-4)",1,4,2)
emp["MonthlyIncome"] = st.number_input("Monthly income", 1000, 20000, 2800)
emp["YearsAtCompany"] = st.number_input("Years at company", 0, 40, 2)
emp["TrainingTimesLastYear"] = st.number_input("Training times last year", 0, 10, 1)
if st.button("Assess + suggest supportive actions"):
    r = predict_one(emp); st.metric("Attrition risk", f"{r['attrition_risk']:.1%}")
    st.json(r)
