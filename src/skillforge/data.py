"""Data loading and schema. IBM HR data is fictional (see data/README.md)."""
import pathlib
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_URL = "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv"
TARGET = "Attrition"
DROP = ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]
# Protected / sensitive attributes: excluded from the model, used ONLY for fairness audit.
AUDIT_ONLY = ["Gender", "Age", "MaritalStatus"]
def load(path=None):
    p = pathlib.Path(path) if path else ROOT / "storage" / "ibm_hr_attrition.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing. Run: python scripts/download_data.py")
    df = pd.read_csv(p, encoding="utf-8-sig")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df
def feature_columns(df):
    return [c for c in df.columns if c not in DROP + AUDIT_ONLY + [TARGET]]
def split(df, seed=42):
    from sklearn.model_selection import train_test_split
    train, rest = train_test_split(df, test_size=0.40, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest[TARGET], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
