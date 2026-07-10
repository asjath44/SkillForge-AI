"""
==========================================================
SkillForge AI
Part 3
Gemini LLM Service
==========================================================
"""

import os
import json
import logging

from dotenv import load_dotenv
from google import genai
from tenacity import retry, stop_after_attempt, wait_fixed

from schema import validate_json

# ==========================================================
# Load Environment Variables
# ==========================================================

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found.")

# ==========================================================
# Gemini Client
# ==========================================================

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-2.0-flash"

# ==========================================================
# Logging
# ==========================================================

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "llm.log"),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ==========================================================
# Prompt Builder
# ==========================================================

def build_prompt(employee_data):

    return f"""
You are an HR AI assistant.

You MUST return ONLY valid JSON.

Do NOT use markdown.

Do NOT explain outside JSON.

Employee Data:

{json.dumps(employee_data, indent=2)}

Return exactly this format:

{{
    "summary":"",

    "risk_level":"Low",

    "top_reasons":[
        "",
        ""
    ],

    "hr_recommendations":[
        "",
        ""
    ]
}}
"""

# ==========================================================
# Retry Logic
# ==========================================================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(2)
)
def generate_hr_recommendation(employee_data):
    try:

        prompt = build_prompt(employee_data)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        response_text = response.text.strip()

        logging.info("Gemini response received.")

        response_json = json.loads(response_text)

        if not validate_json(response_json):
            raise ValueError("JSON validation failed.")

        return response_json

    except json.JSONDecodeError as e:

        logging.error(f"JSON Decode Error: {e}")

        return {
            "summary": "Unable to parse Gemini response.",
            "risk_level": "Unknown",
            "top_reasons": [
                "Invalid JSON returned by model."
            ],
            "hr_recommendations": [
                "Retry the request."
            ]
        }

    except Exception as e:

        logging.exception("Gemini API Error")

        return {
            "summary": "AI recommendations are temporarily unavailable because the Gemini API quota has been exceeded.",

            "risk_level": "Unavailable",

            "top_reasons": [
                "Gemini API quota exceeded."
            ],

            "hr_recommendations": [
                "Review the machine learning prediction above.",
                "Retry later when API quota becomes available."
            ]
        }

# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    employee = {

        "prediction": "Likely to Leave",
        "model_probability": 84.52,
        "city": "city_1",
        "experience": "5",
        "training_hours": 120

    }

    result = generate_hr_recommendation(employee)

    print(json.dumps(result, indent=4))