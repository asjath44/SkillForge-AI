# 📘 Part 3 – Gemini AI Integration

## Overview

Part 3 integrates Google's Gemini API to generate HR recommendations based on machine learning predictions.

---

## Features

- Prompt Engineering
- JSON Response Validation
- Retry Mechanism
- Logging
- Error Handling
- Structured Output

---

## Files

- llm_service.py
- llm_structured.py
- schema.py
- list_models.py
- test_env.py

---

## Environment Variable

Create a `.env` file with:

```text
GEMINI_API_KEY=YOUR_API_KEY
```

---

## Error Handling

If the Gemini API is unavailable or quota is exceeded, the application returns a graceful fallback response.

---

## Technologies Used

- Google Gemini API
- google-genai
- Tenacity
- JSON
- Python Dotenv