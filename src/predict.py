"""
predict.py
----------
CLI tool to predict iris species from command-line measurements.

Usage:
    python src/predict.py --sepal_length 5.1 --sepal_width 3.5 --petal_length 1.4 --petal_width 0.2
"""

import argparse
import joblib
import numpy as np
import os
import sys


SPECIES_MAP = {0: "🌸 Setosa", 1: "🌼 Versicolor", 2: "🌺 Virginica"}
MODEL_PATH = os.path.join("models", "best_model.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")


def predict_species(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float) -> str:
    """
    Loads the saved model and scaler, and predicts the Iris species.

    Args:
        sepal_length, sepal_width, petal_length, petal_width: Flower measurements in cm.

    Returns:
        str: Predicted species name.
    """
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at '{MODEL_PATH}'. Run 'python main.py' first.")
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]

    print("\n" + "=" * 45)
    print("        🌿 IRIS SPECIES PREDICTOR")
    print("=" * 45)
    print(f"  Sepal Length : {sepal_length} cm")
    print(f"  Sepal Width  : {sepal_width} cm")
    print(f"  Petal Length : {petal_length} cm")
    print(f"  Petal Width  : {petal_width} cm")
    print("-" * 45)
    print(f"  Prediction   : {SPECIES_MAP[prediction]}")
    print("\n  Confidence Scores:")
    for idx, prob in enumerate(probabilities):
        bar = "█" * int(prob * 20)
        print(f"    {SPECIES_MAP[idx]:<20} {prob:.2%}  {bar}")
    print("=" * 45 + "\n")

    return SPECIES_MAP[prediction]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Iris flower species from measurements.")
    parser.add_argument("--sepal_length", type=float, required=True, help="Sepal length in cm")
    parser.add_argument("--sepal_width", type=float, required=True, help="Sepal width in cm")
    parser.add_argument("--petal_length", type=float, required=True, help="Petal length in cm")
    parser.add_argument("--petal_width", type=float, required=True, help="Petal width in cm")

    args = parser.parse_args()
    predict_species(args.sepal_length, args.sepal_width, args.petal_length, args.petal_width)
