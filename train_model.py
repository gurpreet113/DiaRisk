from pathlib import Path
import json
import urllib.request
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "diabetes.csv"
MODEL_DIR = ROOT / "model"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
COLUMNS = FEATURES + ["Outcome"]
DATA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/"
    "master/pima-indians-diabetes.data.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5
SEARCH_ITERATIONS = 12


def ensure_dataset():
    """Download the public PIMA dataset if it is not already present."""
    if DATA_PATH.exists():
        return

    print("diabetes.csv not found. Downloading the public PIMA dataset...")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    except Exception as exc:
        raise SystemExit(
            "Could not download diabetes.csv. Download the PIMA CSV from:\n"
            f"{DATA_URL}\n"
            "Save it as diabetes.csv in this folder.\n"
            f"Download error: {exc}"
        )


def load_dataset():
    """Load either the original headerless PIMA CSV or a named-column CSV."""
    ensure_dataset()

    df = pd.read_csv(DATA_PATH, header=None)
    if df.shape[1] == 9:
        df.columns = COLUMNS
    else:
        df = pd.read_csv(DATA_PATH)
        df.columns = [str(column).strip() for column in df.columns]
        if not set(COLUMNS).issubset(df.columns):
            raise ValueError(
                "Dataset must contain the eight PIMA features and Outcome column."
            )
        df = df[COLUMNS]

    df = df.replace([np.inf, -np.inf], np.nan)
    for column in COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Outcome"])
    df = df[df["Outcome"].isin([0, 1])]

    X = df[FEATURES].copy()
    y = df["Outcome"].astype(int)

    # In the PIMA dataset, zero is not a physiologically valid measurement
    # for these fields. Convert those entries to missing values so that the
    # imputer learns replacement values from each training fold only.
    zero_as_missing = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]
    for column in zero_as_missing:
        X.loc[X[column] == 0, column] = np.nan

    return X, y, zero_as_missing


def build_searches():
    """
    Return compact randomized-search spaces for several model families.
    All preprocessing is inside the pipeline to prevent data leakage.
    """
    common_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]

    return {
        "Logistic Regression": (
            Pipeline(
                common_steps
                + [
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=3000,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    )
                ]
            ),
            {
                "classifier__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
                "classifier__solver": ["liblinear", "lbfgs"],
            },
        ),
        "Support Vector Machine": (
            Pipeline(
                common_steps
                + [
                    (
                        "classifier",
                        SVC(
                            probability=True,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    )
                ]
            ),
            {
                "classifier__C": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__gamma": ["scale", "auto"],
            },
        ),
        "Random Forest": (
            Pipeline(
                common_steps
                + [
                    (
                        "classifier",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    )
                ]
            ),
            {
                "classifier__n_estimators": [200, 400, 600],
                "classifier__max_depth": [None, 3, 5, 7, 10],
                "classifier__min_samples_leaf": [1, 2, 4, 6],
                "classifier__max_features": ["sqrt", 0.7, 1.0],
            },
        ),
        "Extra Trees": (
            Pipeline(
                common_steps
                + [
                    (
                        "classifier",
                        ExtraTreesClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    )
                ]
            ),
            {
                "classifier__n_estimators": [200, 400, 600],
                "classifier__max_depth": [None, 3, 5, 7, 10],
                "classifier__min_samples_leaf": [1, 2, 4, 6],
                "classifier__max_features": ["sqrt", 0.7, 1.0],
            },
        ),
        "Gradient Boosting": (
            Pipeline(
                common_steps
                + [
                    (
                        "classifier",
                        GradientBoostingClassifier(random_state=RANDOM_STATE),
                    )
                ]
            ),
            {
                "classifier__n_estimators": [50, 100, 150, 200],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "classifier__max_depth": [1, 2, 3],
                "classifier__min_samples_leaf": [2, 4, 6],
            },
        ),
        "Hist Gradient Boosting": (
            Pipeline(
                common_steps
                + [
                    (
                        "classifier",
                        HistGradientBoostingClassifier(
                            random_state=RANDOM_STATE,
                            early_stopping=True,
                        ),
                    )
                ]
            ),
            {
                "classifier__learning_rate": [0.02, 0.05, 0.08, 0.1],
                "classifier__max_iter": [100, 150, 200],
                "classifier__max_leaf_nodes": [7, 15, 31],
                "classifier__l2_regularization": [0.0, 0.1, 1.0],
            },
        ),
        "Decision Tree": (
            Pipeline(
                common_steps
                + [
                    (
                        "classifier",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    )
                ]
            ),
            {
                "classifier__max_depth": [2, 3, 4, 5, 6, 8, None],
                "classifier__min_samples_split": [2, 5, 10, 15],
                "classifier__min_samples_leaf": [2, 4, 6, 8],
                "classifier__criterion": ["gini", "entropy", "log_loss"],
            },
        ),
    }


def evaluate_model(model, X_test, y_test):
    """Create the same evaluation fields used by the existing DiaRisk app."""
    predictions = model.predict(X_test)
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-Diabetic", "Diabetic"],
        zero_division=0,
        output_dict=True,
    )

    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(
            float(precision_score(y_test, predictions, zero_division=0)), 4
        ),
        "recall": round(
            float(recall_score(y_test, predictions, zero_division=0)), 4
        ),
        "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": report,
    }


def main():
    X, y, zero_as_missing = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    searches = build_searches()
    fitted_models = {}
    cv_results = {}
    evaluation = {}

    print(f"Dataset rows: {len(X)}")
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(
        f"Starting {CV_SPLITS}-fold stratified cross-validation and "
        f"hyperparameter tuning for {len(searches)} model families..."
    )

    for model_name, (pipeline, parameter_space) in searches.items():
        print(f"\nTuning {model_name}...")

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameter_space,
            n_iter=SEARCH_ITERATIONS,
            scoring="f1",
            cv=cv,
            refit=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
            error_score="raise",
        )

        # Only the training split is used during model selection.
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        fitted_models[model_name] = best_model

        cv_results[model_name] = {
            "best_cv_f1": round(float(search.best_score_), 4),
            "best_parameters": {
                key: (value.item() if hasattr(value, "item") else value)
                for key, value in search.best_params_.items()
            },
        }

        evaluation[model_name] = evaluate_model(best_model, X_test, y_test)

        print(f"Best CV F1: {search.best_score_:.4f}")
        print(f"Test metrics: {evaluation[model_name]}")

    # Choose by cross-validation F1, not by test-set results. This keeps the
    # held-out test set out of model selection.
    selected_name = max(
        cv_results,
        key=lambda name: cv_results[name]["best_cv_f1"],
    )

    selected_model = fitted_models[selected_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, MODEL_DIR / "diabetes_model.pkl")

    # Keep this compatibility artifact because the existing project may use it.
    joblib.dump(
        selected_model.named_steps["scaler"],
        MODEL_DIR / "scaler.pkl",
    )

    selected_metrics = evaluation[selected_name]
    info = {
        "model_name": selected_name,
        "selection_metric": (
            f"Mean {CV_SPLITS}-fold stratified cross-validation F1-score "
            "(positive class); held-out test results are not used for selection"
        ),
        "selected_model_cv_f1": cv_results[selected_name]["best_cv_f1"],
        "best_parameters": cv_results[selected_name]["best_parameters"],
        "dataset": "PIMA Indians Diabetes Dataset",
        "dataset_rows_used": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": FEATURES,
        "zero_as_missing": zero_as_missing,
        "preprocessing": (
            "Median imputation + StandardScaler in a scikit-learn Pipeline; "
            "fitted separately within each cross-validation training fold"
        ),
        "cross_validation": {
            "method": "StratifiedKFold",
            "folds": CV_SPLITS,
            "search_iterations_per_model": SEARCH_ITERATIONS,
            "scoring": "F1-score for positive (Diabetic) class",
            "results": cv_results,
        },
        "evaluation": evaluation,
        "selected_model_metrics": selected_metrics,
        "test_set_note": (
            "The held-out test set is used for final reporting only; "
            "model selection is based on cross-validation F1."
        ),
    }

    (MODEL_DIR / "model_info.json").write_text(
        json.dumps(info, indent=2),
        encoding="utf-8",
    )

    print("\nTraining and tuning complete.")
    print(f"Selected model: {selected_name}")
    print(f"Cross-validation F1: {cv_results[selected_name]['best_cv_f1']}")
    print(f"Held-out test accuracy: {selected_metrics['accuracy']}")
    print(f"Saved pipeline: {MODEL_DIR / 'diabetes_model.pkl'}")
    print(f"Saved report: {MODEL_DIR / 'model_info.json'}")


if __name__ == "__main__":
    # Keep console output readable if a library emits non-critical warnings.
    warnings.filterwarnings("default")
    main()
