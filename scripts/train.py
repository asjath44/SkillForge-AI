"""Train, calibrate, choose threshold on validation, evaluate once on test. Writes reports/metrics.json + figures + model."""
import json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, average_precision_score
from skillforge.data import ROOT, TARGET, feature_columns, load, split
from skillforge.evaluate import bootstrap_pr_auc_diff, fairness_slices, metrics
from skillforge.model import candidates, choose_threshold
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", dpi=180); fig.savefig(FIG / f"{name}.svg"); plt.close(fig)
def main():
    df = load(); feats = feature_columns(df); train, val, test = split(df)
    print(f"rows={len(df)} prevalence={df[TARGET].mean():.3f} train={len(train)} val={len(val)} test={len(test)} features={len(feats)}")
    results = {}
    dummy = DummyClassifier(strategy="prior").fit(train[feats], train[TARGET])
    results["dummy_prior"] = {"val_pr_auc": float(average_precision_score(val[TARGET], dummy.predict_proba(val[feats])[:,1]))}
    fitted = {}
    for name, pipe in candidates(train, feats).items():
        pipe.fit(train[feats], train[TARGET]); fitted[name] = pipe
        pv = pipe.predict_proba(val[feats])[:, 1]
        results[name] = {"val_pr_auc": float(average_precision_score(val[TARGET], pv))}
        print(name, "val PR-AUC", round(results[name]["val_pr_auc"], 4))
    best = max(fitted, key=lambda k: results[k]["val_pr_auc"])
    # Calibrate winner with sigmoid (Platt) CV on train only - small data, isotonic would overfit.
    cal = CalibratedClassifierCV(fitted[best], method="sigmoid", cv=5)
    # CalibratedClassifierCV refits clones on train folds; fit on train:
    cal.fit(train[feats], train[TARGET])
    pv = cal.predict_proba(val[feats])[:, 1]; pt = cal.predict_proba(test[feats])[:, 1]
    threshold, val_cost = choose_threshold(val[TARGET].values, pv, fn_cost=10, fp_cost=1)
    sens = {str(c): choose_threshold(val[TARGET].values, pv, fn_cost=c)[0] for c in (5, 10, 20)}
    test_m = metrics(test[TARGET].values, pt, threshold)
    val_m = metrics(val[TARGET].values, pv, threshold)
    # Bootstrap vs logistic baseline on test
    p_log = fitted["logistic_regression"].predict_proba(test[feats])[:, 1]
    boot = bootstrap_pr_auc_diff(test[TARGET].values, pt, p_log)
    # Permutation importance on validation (not test, to avoid test peeking for explanations)
    perm = permutation_importance(cal, val[feats], val[TARGET], n_repeats=10, random_state=42, scoring="average_precision")
    imp = sorted(zip(feats, perm.importances_mean), key=lambda x: -x[1])
    # Fairness + failure analysis on test
    fair = fairness_slices(test, test[TARGET].values, pt, threshold)
    pred = (pt >= threshold).astype(int)
    fail = {}
    for label, mask in [("false_negatives", (pred==0)&(test[TARGET].values==1)), ("false_positives", (pred==1)&(test[TARGET].values==0)), ("true_positives", (pred==1)&(test[TARGET].values==1))]:
        sub = test[mask]
        fail[label] = {"n": int(mask.sum()),
          "overtime_rate": float((sub["OverTime"]=="Yes").mean()) if len(sub) else None,
          "mean_job_satisfaction": float(sub["JobSatisfaction"].mean()) if len(sub) else None,
          "mean_monthly_income": float(sub["MonthlyIncome"].mean()) if len(sub) else None,
          "mean_years_at_company": float(sub["YearsAtCompany"].mean()) if len(sub) else None}
    # Leave-one-department-out robustness (harder generalisation test)
    lodo = {}
    for dept in sorted(df["Department"].unique()):
        tr, te = df[df.Department != dept], df[df.Department == dept]
        pipe = candidates(tr, feats)[best]; pipe.fit(tr[feats], tr[TARGET])
        lodo[dept] = {"n_test": int(len(te)), "prevalence": float(te[TARGET].mean()),
                      "pr_auc": float(average_precision_score(te[TARGET], pipe.predict_proba(te[feats])[:,1]))}
    # Latency
    t0=time.perf_counter()
    for _ in range(50): cal.predict_proba(test[feats].iloc[[0]])
    latency_ms = (time.perf_counter()-t0)/50*1000
    out = {"dataset": "IBM HR Analytics Employee Attrition & Performance (FICTIONAL, IBM data scientists; ODbL/DbCL)",
      "rows": int(len(df)), "prevalence": float(df[TARGET].mean()), "features_used": feats,
      "excluded_audit_only": ["Gender","Age","MaritalStatus"], "split": {"train": len(train), "val": len(val), "test": len(test)},
      "validation_pr_auc_by_model": results, "selected_model": best, "calibration": "sigmoid (Platt), 5-fold CV on train",
      "threshold": threshold, "threshold_rule": "minimise 10*FN + 1*FP on validation, flag at most 30% (HR review capacity)", "threshold_sensitivity_fn_cost": sens,
      "validation_metrics": val_m, "test_metrics": test_m, "bootstrap_pr_auc_vs_logistic": boot,
      "permutation_importance_val": [{"feature": f, "pr_auc_drop": float(v)} for f, v in imp],
      "fairness_slices_test": fair, "failure_analysis_test": fail, "leave_one_department_out": lodo,
      "single_row_latency_ms_local": latency_ms}
    (ROOT/"reports"/"metrics.json").write_text(json.dumps(out, indent=2))
    joblib.dump({"model": cal, "features": feats, "threshold": threshold, "model_name": best}, ROOT/"models"/"skillforge_model.joblib")
    test.head(50).to_csv(ROOT/"data"/"sample_employees.csv", index=False)
    # Figures
    fig, ax = plt.subplots(1,2,figsize=(10,4))
    PrecisionRecallDisplay.from_predictions(test[TARGET], pt, ax=ax[0]); ax[0].set_title(f"PR curve (test) AP={test_m['pr_auc']:.3f}")
    RocCurveDisplay.from_predictions(test[TARGET], pt, ax=ax[1]); ax[1].set_title(f"ROC curve (test) AUC={test_m['roc_auc']:.3f}"); save(fig,"pr_roc_curves")
    frac, meanp = calibration_curve(test[TARGET], pt, n_bins=8)
    fig, ax = plt.subplots(figsize=(5,4)); ax.plot([0,1],[0,1],"--",label="perfect"); ax.plot(meanp, frac, "o-", label="model")
    ax.set_xlabel("predicted risk"); ax.set_ylabel("observed attrition rate"); ax.set_title(f"Calibration (test) ECE={test_m['ece']:.3f}"); ax.legend(); save(fig,"calibration")
    cm = test_m["confusion"]; fig, ax = plt.subplots(1,2,figsize=(10,4))
    ax[0].imshow([[cm["tn"],cm["fp"]],[cm["fn"],cm["tp"]]], cmap="Blues")
    for i,row in enumerate([[cm["tn"],cm["fp"]],[cm["fn"],cm["tp"]]]):
        for j,v in enumerate(row): ax[0].text(j,i,str(v),ha="center",va="center",fontsize=14)
    ax[0].set_xticks([0,1],["pred stay","pred review"]); ax[0].set_yticks([0,1],["stayed","left"]); ax[0].set_title(f"Confusion @ threshold {threshold:.2f}")
    ts=np.linspace(0.05,0.95,181); costs=[10*((pv<t)&(val[TARGET].values==1)).sum()+((pv>=t)&(val[TARGET].values==0)).sum() for t in ts]
    ax[1].plot(ts,costs); ax[1].axvline(threshold,color="r",ls="--",label=f"chosen {threshold:.2f}"); ax[1].set_xlabel("threshold"); ax[1].set_ylabel("validation cost 10*FN+FP"); ax[1].set_title("Cost-based threshold (validation)"); ax[1].legend(); save(fig,"confusion_and_cost")
    top=imp[:12][::-1]; fig,ax=plt.subplots(figsize=(7,5)); ax.barh([f for f,_ in top],[v for _,v in top]); ax.set_xlabel("PR-AUC drop when shuffled (validation)"); ax.set_title("Permutation importance"); save(fig,"permutation_importance")
    g=[r for r in fair if r["attribute"]=="Gender"]; fig,ax=plt.subplots(figsize=(6,4))
    x=np.arange(len(g)); ax.bar(x-0.2,[r["selection_rate"] for r in g],0.4,label="selection rate"); ax.bar(x+0.2,[r["tpr"] or 0 for r in g],0.4,label="TPR")
    ax.set_xticks(x,[f"{r['group']} (n={r['n']})" for r in g]); ax.set_ylim(0,1); ax.legend(); ax.set_title("Fairness audit by gender (test, audit-only attribute)"); save(fig,"fairness_gender")
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    df.groupby("OverTime")[TARGET].mean().plot(kind="bar",ax=ax[0]); ax[0].set_ylabel("attrition rate"); ax[0].set_title("Attrition by overtime (fictional data)")
    df.groupby("JobSatisfaction")[TARGET].mean().plot(kind="bar",ax=ax[1]); ax[1].set_ylabel("attrition rate"); ax[1].set_title("Attrition by job satisfaction"); save(fig,"attrition_drivers")
    fig,ax=plt.subplots(figsize=(8,3.2)); ax.axis("off")
    ax.text(0.5,0.92,"SkillForge AI - architecture",ha="center",fontsize=15,weight="bold")
    boxes=[(0.02,"HR data\n(consented,\nminimised)"),(0.22,"Leakage-safe\npipeline\n(preprocessing\nin-pipeline)"),(0.42,f"Calibrated\n{best}\n(no gender/age/\nmarital status)"),(0.62,"Cost-based\nthreshold\n(validation)"),(0.82,"Offline intervention\nengine -> human\nstay-interview +\nskill plan")]
    for x,t in boxes:
        ax.add_patch(plt.Rectangle((x,0.25),0.16,0.5,fill=False,lw=1.5)); ax.text(x+0.08,0.5,t,ha="center",va="center",fontsize=8)
        if x<0.8: ax.annotate("",xy=(x+0.20,0.5),xytext=(x+0.16,0.5),arrowprops=dict(arrowstyle="->"))
    ax.text(0.5,0.08,"Fairness audit (gender/age/marital) + calibration + failure analysis on held-out test  |  No API key, no external LLM required",ha="center",fontsize=8)
    save(fig,"architecture")
    print(json.dumps({"selected":best,"threshold":threshold,"test":test_m},indent=2))
if __name__=="__main__": main()
