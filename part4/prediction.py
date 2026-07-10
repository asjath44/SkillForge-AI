# ==========================================================
# 🚀 SkillForge AI
# Part 4 - Step 7
# Prediction Module
# ==========================================================

import os
import joblib
import pandas as pd

# ----------------------------------------------------------
# Paths
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoders.pkl")

# ----------------------------------------------------------
# Load Model
# ----------------------------------------------------------

model = joblib.load(MODEL_PATH)

# ----------------------------------------------------------
# Load Label Encoders
# ----------------------------------------------------------

label_encoders = joblib.load(ENCODER_PATH)

print("✅ Best Model Loaded")
print("✅ Label Encoders Loaded")

# ----------------------------------------------------------
# Feature Order
# ----------------------------------------------------------

FEATURES = [
    "city",
    "city_development_index",
    "gender",
    "relevent_experience",
    "enrolled_university",
    "education_level",
    "major_discipline",
    "experience",
    "company_size",
    "company_type",
    "last_new_job",
    "training_hours"
]

# ----------------------------------------------------------
# Prediction Function
# ----------------------------------------------------------

def predict(data):

    encoded_data = {}

    for feature in FEATURES:

        value = data[feature]

        if feature in label_encoders:
            value = label_encoders[feature].transform([value])[0]

        encoded_data[feature] = value

    input_df = pd.DataFrame(
        [encoded_data],
        columns=FEATURES
    )

    # Prediction
    prediction = model.predict(input_df)[0]

    # Probability
    probability = model.predict_proba(input_df)[0]

    stay_probability = round(probability[0] * 100, 2)
    change_probability = round(probability[1] * 100, 2)

    return prediction, stay_probability, change_probability