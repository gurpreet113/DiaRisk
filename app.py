from pathlib import Path
from datetime import datetime, timezone
import json
import sqlite3

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "diabetes_model.pkl"
INFO_PATH = BASE_DIR / "model" / "model_info.json"
DB_PATH = BASE_DIR / "database" / "predictions.db"

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
# Conservative input sanity bounds for this academic dataset interface.
BOUNDS = {
    "Pregnancies": (0, 30), "Glucose": (1, 400), "BloodPressure": (1, 250),
    "SkinThickness": (0, 120), "Insulin": (0, 3000), "BMI": (1, 100),
    "DiabetesPedigreeFunction": (0, 5), "Age": (1, 120)
}

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


def connect_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                age INTEGER NOT NULL,
                glucose REAL NOT NULL,
                blood_pressure REAL NOT NULL,
                bmi REAL NOT NULL,
                insulin REAL NOT NULL,
                pregnancies INTEGER NOT NULL,
                pedigree REAL NOT NULL,
                skin_thickness REAL NOT NULL,
                predicted_class INTEGER NOT NULL,
                probability REAL NOT NULL,
                risk_category TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def load_artifacts():
    if not MODEL_PATH.exists() or not INFO_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), json.loads(INFO_PATH.read_text(encoding="utf-8"))


def validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    missing = [name for name in FEATURES if name not in payload or payload[name] in (None, "")]
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))
    values = {}
    for name in FEATURES:
        try:
            value = float(payload[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number.")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        low, high = BOUNDS[name]
        if value < low or value > high:
            raise ValueError(f"{name} must be between {low} and {high}.")
        if name in ("Pregnancies", "Age") and not value.is_integer():
            raise ValueError(f"{name} must be a whole number.")
        values[name] = int(value) if name in ("Pregnancies", "Age") else value
    # Zero measurements are treated as missing by the fitted imputer for these
    # PIMA columns. They remain valid input values for the model pipeline.
    return values


def risk_category(probability):
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Moderate"
    return "High"


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/predict")
def predict():
    try:
        values = validate_payload(request.get_json(silent=True))
        model, _ = load_artifacts()
        if model is None:
            return jsonify({"error": "The ML model is not trained yet. Run python train_model.py first."}), 503
        row = np.array([[values[k] for k in FEATURES]], dtype=float)
        predicted_class = int(model.predict(row)[0])
        probabilities = model.predict_proba(row)[0]
        positive_index = list(model.classes_).index(1)
        probability = float(probabilities[positive_index])
        category = risk_category(probability)
        message = {
            "Low": "The model estimates a lower probability in this dataset-based assessment. This does not rule out diabetes.",
            "Moderate": "The model estimates an intermediate probability. Discuss appropriate screening with a qualified healthcare professional.",
            "High": "The model estimates a higher probability. Seek assessment from a qualified healthcare professional; this is not a diagnosis."
        }[category]
        created_at = datetime.now(timezone.utc).isoformat()
        with connect_db() as conn:
            cur = conn.execute("""
                INSERT INTO predictions
                (age, glucose, blood_pressure, bmi, insulin, pregnancies, pedigree,
                 skin_thickness, predicted_class, probability, risk_category, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                values["Age"], values["Glucose"], values["BloodPressure"], values["BMI"],
                values["Insulin"], values["Pregnancies"], values["DiabetesPedigreeFunction"],
                values["SkinThickness"], predicted_class, probability, category, created_at
            ))
            record_id = cur.lastrowid
            conn.commit()
        return jsonify({
            "record_id": record_id,
            "prediction": "Diabetic" if predicted_class == 1 else "Non-Diabetic",
            "predicted_class": predicted_class,
            "probability": round(probability, 4),
            "probability_percent": round(probability * 100, 1),
            "risk_category": category,
            "message": message,
            "timestamp": created_at
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction could not be completed. Check the server model setup and try again."}), 500


@app.get("/history")
def history():
    with connect_db() as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return jsonify([dict(row) for row in rows])


@app.delete("/history")
def clear_history():
    """Delete saved screening records; model artifacts are not affected."""
    with connect_db() as conn:
        conn.execute("DELETE FROM predictions")
        # Keep record IDs tidy after an explicit full-history reset.
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'predictions'")
        conn.commit()
    return jsonify({"message": "Screening history cleared."})


@app.get("/analytics")
def analytics():
    with connect_db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        distribution = {row["risk_category"]: row["count"] for row in conn.execute(
            "SELECT risk_category, COUNT(*) AS count FROM predictions GROUP BY risk_category"
        ).fetchall()}
        averages = conn.execute("""
            SELECT AVG(glucose) AS mean_glucose, AVG(bmi) AS mean_bmi,
                   AVG(age) AS mean_age, AVG(probability) AS mean_probability
            FROM predictions
        """).fetchone()
        last_week = conn.execute("""
            SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS count
            FROM predictions
            WHERE created_at >= datetime('now', '-6 days')
            GROUP BY day ORDER BY day
        """).fetchall()
    return jsonify({
        "total_predictions": total,
        "risk_distribution": {k: distribution.get(k, 0) for k in ("Low", "Moderate", "High")},
        "averages": {k: (round(v, 2) if v is not None else None) for k, v in dict(averages).items()},
        "daily_activity": [dict(r) for r in last_week]
    })


@app.get("/health")
def health():
    model_ready = MODEL_PATH.exists() and INFO_PATH.exists()
    return jsonify({"status": "ok", "model_ready": model_ready})


@app.get("/model-info")
def model_info():
    _, info = load_artifacts()
    if info is None:
        return jsonify({"error": "Model information is unavailable. Run python train_model.py first."}), 503
    return jsonify(info)


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Endpoint not found."}), 404


init_db()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
