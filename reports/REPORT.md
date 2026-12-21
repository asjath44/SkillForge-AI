# SkillForge AI — Report

## Problem
Employee attrition is expensive; early, supportive action (workload fix, stay-interview, training, career path) can help — but a risk score used punitively destroys trust and may discriminate. SkillForge predicts risk and maps drivers to supportive interventions + skill development, with human review.

## Data (honest)
IBM HR Analytics Employee Attrition & Performance: **fictional**, created by IBM data scientists, 1,470 rows, 16.1% attrition, ODbL/DbCL via IBM's GitHub repo. No real employees, no regional data. Regional examples in README are adaptation ideas only.

## Method
Stratified 60/20/20 train/val/test (882/294/294). Preprocessing inside sklearn Pipeline (median/mode impute, one-hot, scaling for logistic). Gender, Age, MaritalStatus excluded from model (fairness audit only); IDs/constants dropped. Candidates: dummy prior, class-weighted logistic, random forest, HistGB. Winner by validation PR-AUC: logistic (0.568 vs RF 0.485, HistGB 0.456). Platt calibration (5-fold CV on train). Threshold 0.195 chosen on validation minimising 10*FN+FP subject to flagging at most 30% (HR capacity).

## Results (test n=294, 47 leavers)
PR-AUC 0.605 (prevalence baseline 0.160), ROC-AUC 0.793, precision 0.372, recall 0.745, F1 0.496, balanced accuracy 0.753, Brier 0.099, ECE 0.060. Confusion TP35 FP59 FN12 TN188.
Interpretation: ranking is useful, precision is low — most flagged employees would have stayed. That is tolerable only for low-cost supportive actions. Anyone claiming this "predicts who will quit" is overselling.

## Drivers, fairness, failures
Permutation importance (validation): overtime dominates, then total working years, income, job satisfaction, role. Association, not causation.
Fairness (test): gender selection F34.5%/M30.4%, TPR F78.9%/M71.4%; single and under-30 employees flagged far more (49%/54%) — partly prevalence, partly proxies. Small slices = wide uncertainty; real deployment needs ongoing audit and legal review.
Failures: false negatives are long-tenure (15.4y), higher-income, apparently satisfied — model misses quiet senior leavers. Leave-one-department-out PR-AUC HR 0.742 / Sales 0.650 / R&D 0.378: transfer to a new department is uneven.

## Interventions & ethics
Deterministic offline engine (replaces shut-down Gemini): overtime->workload review, low satisfaction->stay-interview, no promotion->career path, little training->funded course, etc., each with a skill-development offer. Guardrails: human review, never punitive, transparency, restricted access, measure with A/B or stepped-wedge rollout (primary outcome: 6-month retention + trust survey; guardrail outcomes: complaints, subgroup flag rates).

## Limitations & next steps
Fictional data; no time dimension; small sample; low precision; sensitive satisfaction features; proxy bias remains. Next: consented local HR data with temporal split, survival analysis (time-to-leave), uplift modelling for interventions, manager-training evaluation.

## Interview line
"I rebuilt SkillForge to be honest and usable: calibrated logistic regression beat fancier models on validation, protected attributes are audit-only, the threshold respects HR capacity, and recommendations are offline supportive actions — because a 37%-precision flag must never be a punishment."
