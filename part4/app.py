# ==========================================================
# 🚀 SkillForge AI
# Part 4 - Step 8
# Professional Prediction Dashboard (FIXED)
# ==========================================================

import os
import sys
from pathlib import Path

import streamlit as st

from prediction import label_encoders, predict

# ----------------------------------------------------------
# Import Part 3 LLM
# ----------------------------------------------------------

PART3_PATH = Path(__file__).resolve().parent.parent / "part3"

if str(PART3_PATH) not in sys.path:
    sys.path.insert(0, str(PART3_PATH))

from llm_service import generate_hr_recommendation
# ----------------------------------------------------------
# Page Configuration
# ----------------------------------------------------------

st.set_page_config(
    page_title="SkillForge AI",
    page_icon="🚀",
    layout="wide"
)
# ==========================================================
# Custom CSS
# ==========================================================

st.markdown("""
<style>

/* Main background */
.stApp{
    background-color:#0E1117;
}

/* Card */
div[data-testid="stVerticalBlock"]{
    border-radius:12px;
}

/* Button */
.stButton>button{
    width:100%;
    border-radius:10px;
    height:3.2em;
    font-size:18px;
    font-weight:bold;
    background:#0E8CF1;
    color:white;
    border:none;
}

.stButton>button:hover{
    background:#1FA2FF;
}

/* Metrics */
div[data-testid="metric-container"]{
    background:#1B1F27;
    padding:15px;
    border-radius:12px;
    border:1px solid #333;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background:#161B22;
}

/* Headers */
h1,h2,h3{
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title("🚀 SkillForge AI")

st.sidebar.markdown("---")

st.sidebar.subheader("📊 Model Information")
st.sidebar.success("Gradient Boosting")

st.sidebar.metric("Accuracy", "78.68%")
st.sidebar.metric("ROC AUC", "79.85%")

st.sidebar.markdown("---")

st.sidebar.subheader("📌 About")
st.sidebar.info(
    """
    This application predicts whether
    a candidate is likely to change jobs
    using Machine Learning.
    """
)

st.sidebar.markdown("---")

st.sidebar.subheader("👨‍💻 Developer")
st.sidebar.write("Asjath Ahamed")
st.sidebar.write("BCA Student")
st.sidebar.write("SkillForge AI Project")

# ----------------------------------------------------------
# Header
# ----------------------------------------------------------

st.title("🚀 SkillForge AI")

st.markdown("""
### AI-Powered Employee Attrition Prediction System

Predict whether an employee is likely to leave using
Machine Learning and AI-generated HR recommendations.
""")

st.markdown("---")

st.success("✅ Machine Learning Model Loaded Successfully")
col1, col2, col3 = st.columns(3)

col1.metric("🎯 Accuracy", "78.68%")
col2.metric("📈 ROC AUC", "79.85%")
col3.metric("🤖 Model", "Gradient Boosting")

# ----------------------------------------------------------
# Input Form
# ----------------------------------------------------------

st.header("📝 Candidate Information")

col1, col2 = st.columns(2)

with col1:

    city = st.selectbox(
        "City",
        label_encoders["city"].classes_
    )

    city_development_index = st.number_input(
        "City Development Index",
        min_value=0.0,
        max_value=1.0,
        value=0.90,
        step=0.001,
        format="%.3f"
    )

    gender = st.selectbox(
        "Gender",
        label_encoders["gender"].classes_
    )

    relevent_experience = st.selectbox(
        "Relevant Experience",
        label_encoders["relevent_experience"].classes_
    )

    enrolled_university = st.selectbox(
        "Enrolled University",
        label_encoders["enrolled_university"].classes_
    )

    education_level = st.selectbox(
        "Education Level",
        label_encoders["education_level"].classes_
    )

with col2:

    major_discipline = st.selectbox(
        "Major Discipline",
        label_encoders["major_discipline"].classes_
    )

    experience = st.selectbox(
        "Experience",
        label_encoders["experience"].classes_
    )

    company_size = st.selectbox(
        "Company Size",
        label_encoders["company_size"].classes_
    )

    company_type = st.selectbox(
        "Company Type",
        label_encoders["company_type"].classes_
    )

    last_new_job = st.selectbox(
        "Last New Job",
        label_encoders["last_new_job"].classes_
    )

    training_hours = st.number_input(
        "Training Hours",
        min_value=1,
        max_value=400,
        value=50
    )

st.markdown("---")

predict_button = st.button(
    "🚀 Predict Job Change",
    width="stretch"
)

# ----------------------------------------------------------
# Prediction
# EVERYTHING that should only appear AFTER clicking the
# button lives inside this single if-block, indented by
# 4 spaces. Nothing about results sits at column 0 below
# this line.
# ----------------------------------------------------------

if predict_button:

    user_data = {
        "city": city,
        "city_development_index": city_development_index,
        "gender": gender,
        "relevent_experience": relevent_experience,
        "enrolled_university": enrolled_university,
        "education_level": education_level,
        "major_discipline": major_discipline,
        "experience": experience,
        "company_size": company_size,
        "company_type": company_type,
        "last_new_job": last_new_job,
        "training_hours": training_hours
    }

    prediction, stay_prob, change_prob = predict(user_data)

    ai_result = generate_hr_recommendation({
    "prediction": "Likely to Leave" if prediction == 1 else "Likely to Stay",
    "model_probability": change_prob,
    **user_data
    })

    st.markdown("---")

    st.header("📊 Prediction Result")

    if prediction == 1:
        st.error("🔴 Candidate is likely to change jobs.")
    else:
        st.success("🟢 Candidate is likely to stay in the current job.")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "🟢 Stay Probability",
            f"{stay_prob}%"
        )
        st.progress(stay_prob / 100)

    with col2:
        st.metric(
            "🔴 Change Job Probability",
            f"{change_prob}%"
        )
        st.progress(change_prob / 100)
    st.markdown("---")

    st.header("🤖 AI Recommendation")

    st.info(ai_result["summary"])

    st.subheader("Risk Level")
    st.write(ai_result["risk_level"])

    st.subheader("Top Reasons")
    for reason in ai_result["top_reasons"]:
        st.write(f"• {reason}")

    st.subheader("HR Recommendations")
    for rec in ai_result["hr_recommendations"]:
        st.write(f"• {rec}")

    # ------------------------------------------------------
    # Model Performance (Feature Importance + Confusion
    # Matrix) — grouped inside an expander so the prediction
    # result stays the visual focus. Collapsed by default.
    # ------------------------------------------------------

    st.markdown("---")

    with st.expander("📊 View Model Performance Details"):

        st.caption(
            "ℹ️ These charts describe how the model behaves "
            "**in general**, across all candidates — they are "
            "not a per-candidate explanation for the result above."
        )

        # --- Feature Importance ---
        st.subheader("📈 Feature Importance")

        image_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "outputs",
            "plots",
            "feature_importance.png"
        )

        if os.path.exists(image_path):
            st.image(
                image_path,
                caption="Feature Importance - Gradient Boosting",
                width="stretch"
            )
        else:
            st.warning(
                "Feature importance image not found.\n\n"
                "Please generate feature_importance.png first."
            )

        # --- Confusion Matrix ---
        st.subheader("📉 Confusion Matrix")

        confusion_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "outputs",
            "plots",
            "confusion_matrix.png"
        )

        if os.path.exists(confusion_path):
            st.image(
                confusion_path,
                caption="Confusion Matrix",
                width="stretch"
            )
        else:
            st.warning("Confusion Matrix image not found.")

# ----------------------------------------------------------
# Footer
# This stays OUTSIDE the if-block on purpose — the footer
# should always be visible, prediction or not.
# ----------------------------------------------------------

st.markdown("---")

st.markdown("---")

st.markdown(
"""
<div style="text-align:center;color:gray">

### 🚀 SkillForge AI

Developed by **Asjath Ahamed**

2026

</div>
""",
unsafe_allow_html=True
)