from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "appointments.csv"
MODEL_DIR = ROOT / "models"
OUT = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

TARGET = "no_show"
FEATURES = [
    "age", "weekday", "sms_received",
    "days_between_scheduling_and_appointment",
    "previous_no_shows", "scholarship"
]
NUMERIC = ["age", "days_between_scheduling_and_appointment", "previous_no_shows"]
CATEGORICAL = ["weekday", "sms_received", "scholarship"]

def main():
    df = pd.read_csv(DATA)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.dropna(subset=required).copy()
    df[TARGET] = df[TARGET].astype(int)

    X, y = df[FEATURES], df[TARGET]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
        ]
    )
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, class_weight="balanced",
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    metrics = {
        "test_rows": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "note": "Metrics are from synthetic demonstration data; not evidence of real-world performance."
    }
    joblib.dump(pipeline, MODEL_DIR / "no_show_pipeline.joblib")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUT / "classification_report.txt").write_text(
        classification_report(y_test, pred, zero_division=0), encoding="utf-8"
    )

    test_output = X_test.copy()
    test_output["actual_no_show"] = y_test.values
    test_output["predicted_no_show"] = pred
    test_output["predicted_probability"] = pipeline.predict_proba(X_test)[:, 1].round(4)
    test_output.to_csv(OUT / "test_predictions.csv", index=False)

    ConfusionMatrixDisplay.from_predictions(y_test, pred)
    plt.title("Decision Tree - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close()

    summary = df.groupby("weekday", as_index=False).agg(
        appointments=("appointment_id", "count"),
        no_shows=(TARGET, "sum")
    )
    summary["no_show_rate"] = (summary["no_shows"] / summary["appointments"]).round(4)
    summary.to_csv(OUT / "weekday_summary.csv", index=False)

    print("Training complete.")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {MODEL_DIR / 'no_show_pipeline.joblib'}")
    print(f"Generated outputs in: {OUT}")

if __name__ == "__main__":
    main()
