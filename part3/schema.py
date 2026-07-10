"""
==========================================================
SkillForge AI
Part 3 - JSON Schema Validation
==========================================================
"""

from jsonschema import validate, ValidationError

# ==========================================================
# Expected Response Schema
# ==========================================================

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string"
        },
        "risk_level": {
            "type": "string",
            "enum": [
                "Low",
                "Medium",
                "High"
            ]
        },
        "top_reasons": {
            "type": "array",
            "items": {
                "type": "string"
            },
            "minItems": 1
        },
        "hr_recommendations": {
            "type": "array",
            "items": {
                "type": "string"
            },
            "minItems": 1
        }
    },
    "required": [
        "summary",
        "risk_level",
        "top_reasons",
        "hr_recommendations"
    ]
}


# ==========================================================
# Validation Function
# ==========================================================

def validate_json(data):
    """
    Validate Gemini JSON response.

    Parameters
    ----------
    data : dict

    Returns
    -------
    bool
    """

    try:

        validate(
            instance=data,
            schema=RESPONSE_SCHEMA
        )

        return True

    except ValidationError as e:

        print("\n❌ JSON Validation Error")
        print(e.message)

        return False