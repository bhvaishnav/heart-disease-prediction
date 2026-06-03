"""
predict.py
----------
Load a saved model and make predictions on new patient data.
"""

import argparse
import joblib
import numpy as np
import pandas as pd


def load_model(model_path: str):
    """Load serialized model from disk."""
    model = joblib.load(model_path)
    print(f"[LOAD] Model loaded from {model_path}")
    return model


def load_scaler(scaler_path: str):
    """Load saved StandardScaler."""
    scaler = joblib.load(scaler_path)
    print(f"[LOAD] Scaler loaded from {scaler_path}")
    return scaler


def predict_single(model, scaler, features: list) -> dict:
    """
    Predict for a single patient.

    features: list of 13 values in order:
        [age, sex, cp, trestbps, chol, fbs, restecg,
         thalach, exang, oldpeak, slope, ca, thal]

    Returns dict with prediction and probability.
    """
    x = np.array(features).reshape(1, -1)
    x_scaled = scaler.transform(x)
    pred = model.predict(x_scaled)[0]
    prob = model.predict_proba(x_scaled)[0] if hasattr(model, "predict_proba") else None

    result = {
        "prediction": int(pred),
        "label": "Heart Disease Detected" if pred == 1 else "No Heart Disease",
        "confidence": round(float(prob[pred]), 4) if prob is not None else None
    }

    print(f"\n[RESULT] Prediction  : {result['label']}")
    if result['confidence']:
        print(f"[RESULT] Confidence  : {result['confidence'] * 100:.1f}%")

    return result


def predict_batch(model, scaler, df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict for a batch of patients from a DataFrame.
    Returns DataFrame with added 'prediction' and 'probability' columns.
    """
    X = df.values
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1] if hasattr(model, "predict_proba") else None

    df = df.copy()
    df['prediction'] = preds
    df['label'] = df['prediction'].map({0: "No Heart Disease", 1: "Heart Disease Detected"})
    if probs is not None:
        df['probability'] = np.round(probs, 4)

    print(f"[INFO] Predicted {len(df)} patients.")
    print(f"       Disease detected  : {(df['prediction'] == 1).sum()}")
    print(f"       No disease        : {(df['prediction'] == 0).sum()}")

    return df


def predict_from_csv(model_path: str, scaler_path: str, input_csv: str, output_csv: str = None):
    """End-to-end batch prediction from a CSV file."""
    model = load_model(model_path)
    scaler = load_scaler(scaler_path)
    df = pd.read_csv(input_csv)
    print(f"[INFO] Loaded {len(df)} records from {input_csv}")

    results = predict_batch(model, scaler, df)

    if output_csv:
        results.to_csv(output_csv, index=False)
        print(f"[SAVE] Results saved to {output_csv}")

    return results


# ---------------------------------------------------------------------------
# Example patient data (for demo / testing)
# ---------------------------------------------------------------------------

EXAMPLE_PATIENTS = {
    "High risk": [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1],
    "Low risk":  [37, 1, 2, 130, 250, 0, 1, 187, 0, 3.5, 0, 0, 2],
    "Moderate":  [56, 0, 1, 140, 294, 0, 0, 153, 0, 1.3, 1, 0, 2],
}

FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heart disease prediction on new data")
    parser.add_argument("--model",  type=str, default="../models/random_forest.pkl")
    parser.add_argument("--scaler", type=str, default="../models/scaler.pkl")
    parser.add_argument("--input",  type=str, default=None, help="CSV file of patients")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    args = parser.parse_args()

    if args.input:
        predict_from_csv(args.model, args.scaler, args.input, args.output)
    else:
        # Run demo on example patients
        print("[DEMO] Running predictions on example patients...\n")
        try:
            model = load_model(args.model)
            scaler = load_scaler(args.scaler)
            for label, features in EXAMPLE_PATIENTS.items():
                print(f"Patient profile: {label}")
                predict_single(model, scaler, features)
                print()
        except FileNotFoundError:
            print("[WARN] No saved model found. Run main.py first to train models.")
