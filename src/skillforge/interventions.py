"""Offline, deterministic retention-intervention engine.

Replaces the original shut-down Gemini dependency: no API key, no network,
fully testable. Recommendations are SUPPORTIVE offers for a human manager/HR
conversation - never punitive, never an automated employment decision.
"""
def recommend(emp: dict, risk: float) -> list[dict]:
    out = []
    def add(driver, action, skill=None):
        out.append({"driver": driver, "action": action, "skill_development": skill})
    if str(emp.get("OverTime", "")).lower() == "yes":
        add("Overtime", "Manager reviews workload and overtime pattern with the employee; agree a sustainable schedule or extra staffing.", "Time-management / delegation coaching")
    if float(emp.get("JobSatisfaction", 4)) <= 2:
        add("Low job satisfaction", "Confidential stay-interview: what would make the role better in the next 90 days?", "Role-crafting workshop; internal project marketplace")
    if float(emp.get("EnvironmentSatisfaction", 4)) <= 2:
        add("Low environment satisfaction", "Check team, tools and workspace blockers; fix one visible friction point quickly.", "Team collaboration / tooling training")
    if float(emp.get("WorkLifeBalance", 4)) <= 2:
        add("Work-life balance", "Discuss flexible hours / remote days where the role allows; protect leave usage.", "Wellbeing and boundary-setting resources")
    if float(emp.get("YearsSinceLastPromotion", 0)) >= 3:
        add("No recent promotion", "Transparent career-path conversation with written next-level criteria and a timeline.", "Targeted skill plan for next level (technical + leadership)")
    if float(emp.get("TrainingTimesLastYear", 99)) <= 1:
        add("Little recent training", "Offer a funded training slot this quarter, chosen by the employee.", "Certification / course aligned to their career goal")
    if float(emp.get("JobInvolvement", 4)) <= 2:
        add("Low job involvement", "Offer a stretch assignment or mentoring role matched to their interests.", "Mentoring skills; cross-functional project")
    if str(emp.get("BusinessTravel", "")) == "Travel_Frequently":
        add("Frequent travel", "Review travel load and recovery time; rotate trips where possible.", "Remote-collaboration skills")
    if float(emp.get("DistanceFromHome", 0)) >= 20:
        add("Long commute", "Discuss hybrid days, shift timing or transport support.", "Async-work skills")
    if float(emp.get("YearsAtCompany", 99)) <= 2:
        add("Early tenure", "Buddy/mentor check-in and 30-60-90 day goals review.", "Onboarding skill ramp + mentor pairing")
    if float(emp.get("StockOptionLevel", 1)) == 0:
        add("No stock options", "Explain total-rewards and any long-term incentive eligibility clearly.", "Financial-literacy session (optional)")
    if not out:
        add("No single dominant driver", "Routine stay-interview and career-goal check-in; no action on score alone.", "Employee-chosen development goal")
    band = "high" if risk >= 0.6 else "medium" if risk >= 0.35 else "low"
    for o in out: o["risk_band"] = band
    return out
GUARDRAILS = [
    "Human review required: a score is a prompt for a supportive conversation, never an automated decision.",
    "Never use risk scores for dismissal, demotion, pay cuts, or blocking promotion/transfer.",
    "Protected attributes (gender, age, marital status) are excluded from the model and used only to audit fairness.",
    "Tell employees what data is used; allow correction; keep access restricted to authorised HR/managers.",
    "Measure interventions with a controlled rollout (A/B or stepped-wedge) before claiming impact.",
]
