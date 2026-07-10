from google import genai
from dotenv import load_dotenv
import os

load_dotenv("part3/.env")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

for model in client.models.list():
    print("=" * 50)
    print("Name:", model.name)

    if hasattr(model, "supported_actions"):
        print("Actions:", model.supported_actions)

    if hasattr(model, "description"):
        print("Description:", model.description)