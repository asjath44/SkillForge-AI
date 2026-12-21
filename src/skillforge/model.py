"""Leakage-safe pipelines: all preprocessing is fit inside the pipeline on train only."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
def make_pipeline(df, features, estimator, scale=False):
    num = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in features if c not in num]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale: num_steps.append(("scale", StandardScaler()))
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    return Pipeline([("pre", pre), ("clf", estimator)])
def candidates(df, features, seed=42):
    return {
      "logistic_regression": make_pipeline(df, features, LogisticRegression(max_iter=2000, class_weight="balanced"), scale=True),
      "random_forest": make_pipeline(df, features, RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", min_samples_leaf=2, random_state=seed, n_jobs=-1)),
      "hist_gradient_boosting": make_pipeline(df, features, HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, class_weight="balanced", random_state=seed)),
    }
def choose_threshold(y_true, proba, fn_cost=10.0, fp_cost=1.0, max_flag_rate=0.30):
    """Threshold minimising stated cost on VALIDATION, subject to HR review capacity
    (flag at most max_flag_rate of employees - flagging half the company helps nobody)."""
    best = (np.inf, 0.5)
    for t in np.linspace(0.05, 0.95, 181):
        pred = (proba >= t).astype(int)
        fn = int(((pred == 0) & (y_true == 1)).sum()); fp = int(((pred == 1) & (y_true == 0)).sum())
        if pred.mean() > max_flag_rate: continue
        cost = fn_cost * fn + fp_cost * fp
        if cost < best[0]: best = (cost, float(t))
    return best[1], float(best[0])
