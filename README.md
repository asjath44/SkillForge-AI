# SkillForge AI — Employee Attrition Risk & Retention Support

Predicts attrition risk and turns drivers into **supportive, human-reviewed retention actions and skill-development offers** — fully offline, **no API key, no external LLM**.

> **Honest headline:** benchmarked on the **fictional** IBM HR dataset (1,470 invented employees). Test PR-AUC **0.605**, ROC-AUC **0.793**, recall **74.5%** at precision **37.2%** (test n=294, 47 leavers). This proves the method, not real-world impact. Not an employment decision tool.

![Architecture](reports/figures/architecture.png)

## What was fixed from the original project
| Original problem | Fix |
|---|---|
| Depended on Gemini 2.0 Flash (shut down by Google) for recommendations | Deterministic offline intervention engine; optional LLM only behind an interface (`examples/`), never required |
| Notebook-only, duplicated `part1/`–`part4/` folders, loose pickles | Clean `src/` package, one model bundle + model card, API + UI + CLI + Docker + CI + tests |
| Accuracy headline (78.7%) on imbalanced data, unclear split/leakage | Stratified train/val/test, preprocessing inside pipeline, PR-AUC primary, dummy baseline, calibration, cost+capacity threshold chosen on validation only |
| Gender/age etc. usable as predictors | Protected attributes excluded from model, used only for fairness audit |
| "AI recommendations" with no guardrails | Supportive-only actions, explicit guardrails, human review, A/B measurement plan |
| No licence / data provenance | Data card with source + ODbL/DbCL licence, MIT code licence |

## Results (held-out test, threshold 0.20)
![PR and ROC](reports/figures/pr_roc_curves.png)
![Calibration](reports/figures/calibration.png)
![Confusion and cost](reports/figures/confusion_and_cost.png)

- Selected model by validation PR-AUC: **logistic regression** (val 0.568) beat random forest (0.485) and HistGB (0.456); dummy prior = prevalence. Simpler model won on small data — shipped it.
- Calibrated (Platt, CV on train): Brier 0.099, ECE 0.060. Confusion TP 35 / FP 59 / FN 12 / TN 188 — flags ~32% for a supportive review, catches 74% of leavers. Precision 37% means most flags are false alarms: acceptable only because the action is a kind conversation + training offer, never a penalty.
- Top drivers (permutation, validation): overtime, total working years, monthly income, job satisfaction, job role.
![Importance](reports/figures/permutation_importance.png)
- Fairness audit (test): gender selection rate F 34.5% vs M 30.4%, TPR F 78.9% vs M 71.4% (small n, wide uncertainty). Age/marital slices differ more (single & under-30 flagged most, reflecting higher prevalence + proxies) — monitor in any real deployment; see report.
![Fairness](reports/figures/fairness_gender.png)
- Harder test — leave-one-department-out PR-AUC: HR 0.742, Sales 0.650, R&D 0.378. Generalisation to a new department is uneven.
- Failure analysis: missed leavers are long-tenure (mean 15.4 yrs), higher-income, satisfied-on-paper employees — a different segment the model under-serves.

## Quickstart
```bash
pip install -r requirements-dev.txt
python scripts/download_data.py   # fictional IBM HR data (ODbL)
python scripts/train.py           # trains, calibrates, evaluates, writes figures/metrics
python scripts/demo.py            # offline demo prediction + interventions
pytest -q
uvicorn api.main:app --reload     # API: GET /health, POST /predict {"data": {...}}
streamlit run app/streamlit_app.py
docker compose up --build
```

## Real-world use (adaptation examples, not evidence)
Garment/tech employers in Sri Lanka & India (overtime + commute drivers), Middle East hospitality/retail (travel + shift patterns), Singapore/Japan/China/Turkey manufacturing & services (training, promotion-path, workload) — each needs its own consented local data, local labour-law review, works-council/HR governance, and a controlled rollout measuring retention and employee trust, not just AUC.

## Limitations
Fictional small dataset; no temporal validation possible; precision is low; satisfaction features are sensitive to collect; proxies can encode bias despite excluding protected attributes; intervention effectiveness is unmeasured until an A/B or stepped-wedge trial. Full report: `reports/REPORT.md` / PDF.

## Structure
`src/skillforge/` package · `scripts/` download/train/demo · `api/` FastAPI · `app/` Streamlit · `tests/` · `reports/` metrics, figures, report · `data/` data card + sample · `models/` bundle + card
