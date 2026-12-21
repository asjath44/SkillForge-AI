"""OPTIONAL, not used by default and NOT required. The original project depended on
Gemini 2.0 Flash, which Google shut down. SkillForge now works fully offline.
If you later add an LLM, keep it behind this interface, pin a current model,
add timeouts/fallback to the deterministic engine, and never send identifiable
employee data to a third party without a lawful basis and DPA."""
def summarise(interventions: list[dict]) -> str:
    return "\n".join(f"- {i['driver']}: {i['action']}" for i in interventions)
