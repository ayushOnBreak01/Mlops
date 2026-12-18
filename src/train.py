from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "iris.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "iris_model.joblib"
METRICS_PATH = ROOT / "metrics.json"

def main():
    df = pd.read_csv(DATA_PATH)
    X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metrics = {
        "accuracy": round(float(accuracy), 4),
        "test_rows": int(len(y_test)),
        "model": "RandomForestClassifier",
        "random_state": 42
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions))

if __name__ == "__main__":
    main()
