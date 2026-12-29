"""Reproducible, UI-independent logistic-regression workflow."""
from dataclasses import dataclass, asdict
import io
import csv
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "loan_status"
CATEGORICAL = ["person_gender", "person_education", "person_home_ownership", "loan_intent",
               "previous_loan_defaults_on_file"]
NUMERIC = ["person_age", "person_income", "person_emp_exp", "loan_amnt", "loan_int_rate",
           "loan_percent_income", "cb_person_cred_hist_length", "credit_score"]
FEATURES = ["person_age", "person_gender", "person_education", "person_income", "person_emp_exp",
            "person_home_ownership", "loan_amnt", "loan_intent", "loan_int_rate",
            "loan_percent_income", "cb_person_cred_hist_length", "credit_score",
            "previous_loan_defaults_on_file"]
LABELS = dict(zip(FEATURES, ["Age", "Gender", "Education", "Annual income", "Employment experience",
    "Home ownership", "Loan amount", "Loan purpose", "Interest rate (%)", "Loan / income ratio",
    "Credit history length", "Credit score", "Previous loan default"]))
LABELS[TARGET] = "Loan status (encoded)"
SENSITIVE = {"person_age", "person_gender"}

@dataclass(frozen=True)
class Config:
    max_age: int = 80
    exclude_age_gender: bool = True
    test_size: float = .40
    seed: int = 42
    stratify: bool = True
    c: float = 1.0
    balanced: bool = False
    max_iter: int = 1000

def notebook_config():
    return Config(exclude_age_gender=False, stratify=False, max_iter=100)

def _normalize(frame, features):
    """Validate and align feature columns; accept unknown nonempty categories."""
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names.")
    missing = [c for c in features if c not in frame]
    if missing:
        raise ValueError("Required columns missing: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("No records supplied.")
    x = frame[features].copy()
    for col in x:
        if col in NUMERIC:
            x[col] = pd.to_numeric(x[col], errors="coerce")
            if not np.isfinite(x[col]).all():
                raise ValueError(f"{col}: values must be finite numbers.")
            if (x[col] < 0).any() or (col in {"person_income", "loan_amnt", "person_age"} and (x[col] <= 0).any()):
                raise ValueError(f"{col}: values outside valid nonnegative/positive domain.")
        else:
            if x[col].isna().any():
                raise ValueError(f"{col}: category is missing or blank.")
            x[col] = x[col].astype(str).str.strip()
            if x[col].eq("").any():
                raise ValueError(f"{col}: category is missing or blank.")
    return x


def validate_dataset(frame):
    """Reject malformed inputs and duplicate feature vectors pre-split."""
    x = _normalize(frame, FEATURES)
    if TARGET not in frame:
        raise ValueError(f"Required column missing: {TARGET}")
    y = pd.to_numeric(frame[TARGET], errors="coerce")
    if set(y.unique()) != {0, 1} or y.isna().any():
        raise ValueError("Target must contain both encoded classes 0 and 1 only.")
    if x.duplicated().any():
        raise ValueError("Duplicate feature vectors; resolve duplicates before splitting.")
    x[TARGET] = y.astype(int)
    return x.reset_index(drop=True)


def read_csv_frame(source, **kwargs):
    """Reject duplicate CSV headers before pandas silently mangles them."""
    if isinstance(source, (str, Path)):
        with open(source, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
    else:
        start = source.tell()
        try:
            line = source.readline()
            header = next(csv.reader([line.decode("utf-8-sig") if isinstance(line, bytes) else line]), [])
        finally:
            source.seek(start)
    if not header or len(header) != len(set(header)):
        raise ValueError("CSV header is empty or contains duplicate column names.")
    return pd.read_csv(source, **kwargs)


def read_dataset(path):
    return validate_dataset(read_csv_frame(path))


def clean_dataset(df, max_age=80):
    return df.loc[df.person_age <= max_age].copy()

def train_model(raw, config=Config()):
    if not 0 < config.test_size < 1 or config.c <= 0 or config.max_iter < 1:
        raise ValueError("Invalid training configuration.")
    df = clean_dataset(validate_dataset(raw), config.max_age)
    if df[TARGET].nunique() != 2 or df[TARGET].value_counts().min() < 2:
        raise ValueError("Cleaning must retain at least two rows of each encoded class.")
    features = [f for f in FEATURES if not config.exclude_age_gender or f not in SENSITIVE]
    num = [f for f in features if f in NUMERIC]
    cat = [f for f in features if f in CATEGORICAL]
    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.seed,
        stratify=y if config.stratify else None)
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Both splits must contain both classes; adjust split or seed.")
    # Excluding demographic columns can introduce duplicate *model* feature
    # vectors; reject cross-boundary duplicates rather than inflate evaluation.
    if pd.MultiIndex.from_frame(X_train).isin(pd.MultiIndex.from_frame(X_test)).any():
        raise ValueError("Identical model feature vectors span the split.")
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("numeric", StandardScaler(), num)
    ])
    pipeline = Pipeline([("preprocessing", prep),
        ("model", LogisticRegression(C=config.c, max_iter=config.max_iter,
           class_weight="balanced" if config.balanced else None, solver="lbfgs"))])
    with warnings.catch_warnings(record=True) as warning_list:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X_train, y_train)
    p = pipeline.predict_proba(X_test)[:, list(pipeline.classes_).index(1)]
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_pred = dummy.predict(X_test)
    baseline_p = dummy.predict_proba(X_test)[:, list(dummy.classes_).index(1)]
    return {"baseline": {"Accuracy": float(accuracy_score(y_test, baseline_pred)),
                         "Balanced accuracy": float(balanced_accuracy_score(y_test, baseline_pred)),
                         "F1 (class 1)": float(f1_score(y_test, baseline_pred, zero_division=0)),
                         "ROC-AUC": float(roc_auc_score(y_test, baseline_p))},
            "pipeline": pipeline, "config": config, "features": features,
            "df": df, "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test, "probability": p,
            "warnings": [str(w.message) for w in warning_list
                         if issubclass(w.category, ConvergenceWarning)]}

def _check_threshold(threshold):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must lie between 0 and 1.")


def evaluate(run, threshold=.5):
    _check_threshold(threshold)
    y, p = run["y_test"], run["probability"]
    pred = (p >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred), "Balanced accuracy": balanced_accuracy_score(y, pred),
        "Precision (class 1)": precision_score(y, pred, zero_division=0),
        "Recall (class 1)": recall_score(y, pred, zero_division=0),
        "F1 (class 1)": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, p),
        "Average precision": average_precision_score(y, p),
        "Brier score": brier_score_loss(y, p),
        "Predicted class 1 rate": pred.mean(),
    }

def classification(run, threshold=.5):
    _check_threshold(threshold)
    return pd.DataFrame(classification_report(run["y_test"],
        (run["probability"] >= threshold).astype(int), labels=[0, 1],
        output_dict=True, zero_division=0)).T

def matrix(run, threshold=.5):
    _check_threshold(threshold)
    return confusion_matrix(run["y_test"], (run["probability"] >= threshold).astype(int),
                            labels=[0, 1])

def coefficients(run):
    pipeline = run["pipeline"]
    names = pipeline["preprocessing"].get_feature_names_out()
    vals = pipeline["model"].coef_[0]
    return pd.DataFrame({"term": [s.split("__", 1)[-1] for s in names],
                         "coefficient": vals, "odds_ratio": np.exp(vals)
                         }).sort_values("coefficient", ascending=False)

def check_inputs(frame, run):
    x = _normalize(frame, run["features"])
    notes = []
    for col in x:
        train = run["X_train"][col]
        if col in NUMERIC:
            outside = ((x[col] < train.min()) | (x[col] > train.max())).sum()
            if outside:
                notes.append(f"{LABELS[col]}: {outside:,} record(s) outside training range.")
        else:
            unknown = ~x[col].isin(train.unique())
            if unknown.any():
                notes.append(f"{LABELS[col]}: {unknown.sum():,} unseen category value(s); "
                             "encoder ignores these levels.")
    return x, notes

def predict(frame, run, threshold=.5):
    _check_threshold(threshold)
    x, notes = check_inputs(frame, run)
    p = run["pipeline"].predict_proba(x)[:, list(run["pipeline"].classes_).index(1)]
    result = pd.DataFrame({"probability_class_1": p, "probability_class_0": 1-p,
                           "predicted_class": (p >= threshold).astype(int)}, index=frame.index)
    return result, notes

def subgroup_metrics(run, group, threshold=.5):
    _check_threshold(threshold)
    if group not in SENSITIVE:
        raise ValueError("Audit group must be age or gender.")
    # Sensitive attributes are used here only for retrospective audit.
    y = run["y_test"].to_numpy()
    p = run["probability"]
    groups = run["df"].loc[run["X_test"].index, group]
    if group == "person_age":
        groups = pd.cut(groups, bins=[0, 25, 35, 50, 65, 1000],
            labels=["≤25", "26–35", "36–50", "51–65", "66+"], include_lowest=True)
    table = []
    for level in groups.dropna().unique():
        mask = np.asarray(groups == level)
        yg, pg = y[mask], p[mask]
        pred = (pg >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yg, pred, labels=[0, 1]).ravel()
        table.append({"Group": str(level), "n": int(mask.sum()),
            "Observed class 1 rate": yg.mean(), "Predicted class 1 rate": pred.mean(),
            "Recall": tp/(tp+fn) if tp+fn else np.nan,
            "False positive rate": fp/(fp+tn) if fp+tn else np.nan,
            "Accuracy": accuracy_score(yg, pred)})
    return pd.DataFrame(table).sort_values("Group")

def export_model(run, threshold=.5):
    _check_threshold(threshold)
    buffer = io.BytesIO()
    joblib.dump({"pipeline": run["pipeline"], "features": run["features"],
        "threshold": threshold, "config": asdict(run["config"]),
        "sklearn_version": sklearn.__version__, "target": TARGET,
        "target_meaning": "Unknown; encoded class labels only. Research use, not lending decisions."}, buffer)
    return buffer.getvalue()
