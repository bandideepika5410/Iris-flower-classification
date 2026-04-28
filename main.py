"""
main.py
-------
Entry point for the Iris Flower Classification pipeline.

Run:
    python main.py
"""

import os
import sys
import joblib

# Allow imports from src/
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_iris_dataset, explore_dataset
from src.preprocessing import split_features_target, split_train_test, scale_features
from src.train import get_models, train_all_models
from src.evaluate import (
    evaluate_models,
    get_best_model,
    plot_feature_distributions,
    plot_scatter_matrix,
    plot_confusion_matrix,
    plot_model_comparison,
)


def main():
    print("\n🌸 IRIS FLOWER CLASSIFICATION — ML PIPELINE")
    print("=" * 55)

    # ── STEP 1: Load & Explore ──────────────────────────────
    print("\n[STEP 1] Loading and exploring the dataset...")
    df = load_iris_dataset(save_csv=True, data_dir="data")
    explore_dataset(df)

    # ── STEP 2: Visualize EDA ────────────────────────────────
    print("[STEP 2] Generating EDA visualizations...")
    plot_feature_distributions(df)
    plot_scatter_matrix(df)

    # ── STEP 3: Preprocess ──────────────────────────────────
    print("\n[STEP 3] Preprocessing...")
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # ── STEP 4: Train ────────────────────────────────────────
    print("\n[STEP 4] Training classifiers...")
    models = get_models()
    trained_models = train_all_models(models, X_train_scaled, y_train)

    # ── STEP 5: Evaluate ─────────────────────────────────────
    print("\n[STEP 5] Evaluating models...")
    results_df = evaluate_models(trained_models, X_test_scaled, y_test)
    best_name, best_model = get_best_model(trained_models, results_df, X_test_scaled, y_test)

    # ── STEP 6: Visualize Results ────────────────────────────
    print("[STEP 6] Generating result visualizations...")
    plot_confusion_matrix(best_model, X_test_scaled, y_test, best_name)
    plot_model_comparison(results_df)

    # ── STEP 7: Save Best Model ──────────────────────────────
    print("\n[STEP 7] Saving best model...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, os.path.join("models", "best_model.pkl"))
    joblib.dump(scaler, os.path.join("models", "scaler.pkl"))
    print(f"  ✅ Model saved to 'models/best_model.pkl'")
    print(f"  ✅ Scaler saved to 'models/scaler.pkl'")

    print("\n" + "=" * 55)
    print("  ✅ PIPELINE COMPLETE!")
    print("  📂 Reports saved in:   ./reports/")
    print("  💾 Model saved in:     ./models/")
    print("  📊 Prediction CLI:     python src/predict.py --help")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
