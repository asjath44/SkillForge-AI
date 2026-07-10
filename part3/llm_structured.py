"""
==========================================================
SkillForge AI
Part 3 - LLM Structured Output
==========================================================
"""

import os
import json
import logging

import google.generativeai as genai

from dotenv import load_dotenv

from tenacity import retry
from tenacity import stop_after_attempt
from tenacity import wait_fixed

from schema import validate_response


# ==========================================================
# Load Environment Variables
# ==========================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

genai.configure(api_key=API_KEY)


# ==========================================================
# Logging
# ==========================================================

logging.basicConfig(

    filename="logs/llm.log",

    level=logging.INFO,

    format="%(asctime)s - %(levelname)s - %(message)s"

)


# ==========================================================
# Gemini Model
# ==========================================================

model = genai.GenerativeModel("gemini-2.5-flash")


# ==========================================================
# Retry Logic
# ==========================================================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(2)
)
def call_llm(user_input):

    prompt = f"""

You are an HR Decision Support AI.

Return ONLY valid JSON.

No markdown.

No explanation.

Required JSON:

{{
    "summary":"",

    "top_reasons":[
        "",
        ""
    ],

    "hr_recommendations":[
        "",
        ""
    ]
}}

Employee Information:

{user_input}

"""

    response = model.generate_content(

        prompt,

        generation_config={

            "temperature":0.2,

            "response_mime_type":"application/json"

        }

    )

    response_json = json.loads(response.text)

    if not validate_response(response_json):

        raise ValueError("Invalid JSON received.")

    logging.info("Successful response.")

    return response_json


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    employee = {

        "city":"city_1",

        "education":"Graduate",

        "experience":"5",

        "training_hours":120,

        "prediction":"Likely to Leave",

        "probability":84.52

    }

    result = call_llm(employee)

    print(json.dumps(result, indent=4))