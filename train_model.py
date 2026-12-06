from pathlib import Path
import json
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "diabetes.csv"
MODEL_DIR = ROOT / "model"
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
COLUMNS = FEATURES + ["Outcome"]
DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"


def ensure_dataset():
    if DATA_PATH.exists():
        return
    print("diabetes.csv not found. Downloading the public PIMA dataset...")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    except Exception as exc:
        raise SystemExit(
            "Could not download diabetes.csv. Download the PIMA CSV from:\n"
            + DATA_URL + "\nSave it as diabetes.csv in this folder.\n"
            + f"Download error: {exc}"
        )


def main():
    ensure_dataset()
    df = pd.read_csv(DATA_PATH, header=None)
    if df.shape[1] == 9:
        df.columns = COLUMNS
    else:
        df = pd.read_csv(DATA_PATH)
        df.columns = [str(c).strip() for c in df.columns]
        if not set(COLUMNS).issubset(df.columns):
            raise ValueError("Dataset must contain the eight PIMA features and Outcome column.")
        df = df[COLUMNS]

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Outcome"])
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Outcome"])
    df = df[df["Outcome"].isin([0, 1])]
    X = df[FEATURES].copy()
    y = df["Outcome"].astype(int)

    # Physiologically impossible zeros are missing in these five PIMA fields.
    # Imputation is inside each pipeline, so medians are learned on training data only.
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        X.loc[X[col] == 0, col] = np.nan

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    algorithms = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced",
            random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=5, class_weight="balanced", random_state=42
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=42
        )
    }

    results = {}
    fitted = {}
    for name, estimator in algorithms.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", estimator)
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
            "classification_report": classification_report(
                y_test, pred, target_names=["Non-Diabetic", "Diabetic"],
                zero_division=0, output_dict=True
            )
        }
        results[name] = metrics
        fitted[name] = pipeline
        print(f"\n{name}: {metrics}")

    # Select using F1 (positive class) first, then recall, then accuracy.
    selected_name = max(
        results,
        key=lambda n: (results[n]["f1_score"], results[n]["recall"], results[n]["accuracy"])
    )
    selected = fitted[selected_name]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected, MODEL_DIR / "diabetes_model.pkl")
    # Also persist the fitted scaler separately for inspection/reproducibility.
    joblib.dump(selected.named_steps["scaler"], MODEL_DIR / "scaler.pkl")

    info = {
        "model_name": selected_name,
        "selection_metric": "F1-score (positive class), tie-break by recall then accuracy",
        "dataset": "PIMA Indians Diabetes Dataset",
        "dataset_rows_used": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": FEATURES,
        "zero_as_missing": ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
        "preprocessing": "Median imputation + StandardScaler in a scikit-learn Pipeline; fit on training split only",
        "evaluation": results,
        "selected_model_metrics": results[selected_name]
    }
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nSelected model: {selected_name}")
    print(f"Saved pipeline to: {MODEL_DIR / 'diabetes_model.pkl'}")
    print(f"Saved evaluation report to: {MODEL_DIR / 'model_info.json'}")


if __name__ == "__main__":
    main()
