import argparse
import hashlib
import importlib.metadata
import json
import pickle
import platform

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from config import DATA_PATH, FEATURES, MODEL_PATH, OUTPUT_DIR, random_state
from data import load_data
from eda import run_eda, save_evaluation_plots
from train import train_and_compare


def main():
    frame = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        frame[FEATURES], frame.Outcome.astype(int), test_size=0.2,
        stratify=frame.Outcome, random_state=random_state,
    )
    run_eda(X_train.assign(Outcome=y_train))
    name, model, comparison = train_and_compare(X_train, y_train)
    prediction = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]
    report = {
        "selected_model": name,
        "accuracy": accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "f1": f1_score(y_test, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_test, scores),
        "confusion_matrix": confusion_matrix(y_test, prediction, labels=[0, 1]).tolist(),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "seed": random_state, "features": FEATURES,
        "train_indices": X_train.index.tolist(), "test_indices": X_test.index.tolist(),
        "dataset_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in
                     ["numpy", "pandas", "scikit-learn", "xgboost"]},
    }
    print(f"\nSelected model: {name}")
    print(classification_report(y_test, prediction, zero_division=0))
    save_evaluation_plots(name, model, X_test, y_test)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    # Save preprocessing with the classifier so teammates cannot omit a step.
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)
    with MODEL_PATH.open("rb") as file:
        saved = pickle.load(file)
    np.testing.assert_allclose(saved.predict_proba(X_test), model.predict_proba(X_test))
    np.testing.assert_array_equal(saved.predict(X_test), prediction)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved trained pipeline: {MODEL_PATH}")


def predict_example():
    # Load only trusted team pickle files; pickle can execute code.
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    patient = pd.DataFrame([{
        "Pregnancies": 2, "Glucose": 120, "BloodPressure": 70,
        "SkinThickness": 25, "Insulin": 80, "BMI": 28.5,
        "DiabetesPedigreeFunction": 0.4, "Age": 35,
    }])
    print("Prediction:", int(model.predict(patient)[0]))
    print("Positive-class score:", float(model.predict_proba(patient)[0, 1]))
    print("Educational model output, not a diagnosis or calibrated clinical risk.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", action="store_true", help="Predict the example without training")
    args = parser.parse_args()
    predict_example() if args.predict else main()
