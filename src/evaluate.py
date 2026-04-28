"""
evaluate.py
-----------
Evaluates trained models and generates visualizations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from typing import Dict, Any, Tuple

SPECIES_NAMES = ["Setosa", "Versicolor", "Virginica"]
REPORTS_DIR = "reports"


def evaluate_models(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """
    Evaluates all models and returns a comparison DataFrame.

    Args:
        models: Fitted model dictionary.
        X_test: Test features.
        y_test: True labels.

    Returns:
        pd.DataFrame: Metrics table for all models.
    """
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, average="weighted"), 4),
            "Recall": round(recall_score(y_test, y_pred, average="weighted"), 4),
            "F1 Score": round(f1_score(y_test, y_pred, average="weighted"), 4),
        })

    df_results = pd.DataFrame(results).sort_values("Accuracy", ascending=False)

    print("\n" + "=" * 65)
    print("                   MODEL COMPARISON RESULTS")
    print("=" * 65)
    print(df_results.to_string(index=False))
    print("=" * 65)

    return df_results


def get_best_model(
    models: Dict[str, Any],
    results_df: pd.DataFrame,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[str, Any]:
    """
    Returns the name and fitted object of the best-performing model.
    """
    best_name = results_df.iloc[0]["Model"]
    best_model = models[best_name]
    print(f"\n🏆 Best Model: {best_name} (Accuracy: {results_df.iloc[0]['Accuracy']:.2%})")
    print("\n📋 Detailed Classification Report:")
    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=SPECIES_NAMES))
    return best_name, best_model


# ──────────────────────────────────────────────
#  VISUALIZATION FUNCTIONS
# ──────────────────────────────────────────────

def plot_feature_distributions(df: pd.DataFrame) -> None:
    """Saves histogram + KDE plots for all 4 features."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    feature_cols = [c for c in df.columns if "(cm)" in c]
    palette = {"setosa": "#4e9af1", "versicolor": "#f97316", "virginica": "#22c55e"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Iris — Feature Distributions by Species", fontsize=16, fontweight="bold", y=1.01)
    axes = axes.flatten()

    for i, col in enumerate(feature_cols):
        ax = axes[i]
        for species, color in palette.items():
            subset = df[df["species_name"] == species][col]
            ax.hist(subset, bins=12, alpha=0.45, color=color, label=species.capitalize(), edgecolor="white")
            subset.plot.kde(ax=ax, color=color, linewidth=2)
        ax.set_title(col.replace(" (cm)", "").title(), fontsize=13)
        ax.set_xlabel("cm")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "feature_distributions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {path}")


def plot_scatter_matrix(df: pd.DataFrame) -> None:
    """Saves pairplot of all features."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    feature_cols = [c for c in df.columns if "(cm)" in c]
    palette = {"setosa": "#4e9af1", "versicolor": "#f97316", "virginica": "#22c55e"}

    plot_df = df[feature_cols + ["species_name"]].copy()
    plot_df.columns = [c.replace(" (cm)", "").replace("sepal ", "Sep-").replace("petal ", "Pet-").title() for c in plot_df.columns[:-1]] + ["Species"]

    g = sns.pairplot(
        plot_df,
        hue="Species",
        palette=palette,
        diag_kind="kde",
        plot_kws={"alpha": 0.7, "s": 40},
        height=2.2,
    )
    g.figure.suptitle("Iris — Pairwise Feature Scatter Matrix", fontsize=14, y=1.02, fontweight="bold")

    path = os.path.join(REPORTS_DIR, "scatter_matrix.png")
    g.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {path}")


def plot_confusion_matrix(model: Any, X_test: np.ndarray, y_test: np.ndarray, model_name: str) -> None:
    """Saves a styled confusion matrix heatmap."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SPECIES_NAMES,
        yticklabels=SPECIES_NAMES,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()

    path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {path}")


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    """Saves a grouped bar chart comparing all model metrics."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    colors = ["#4e9af1", "#f97316", "#22c55e", "#a855f7"]

    x = np.arange(len(results_df))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, results_df[metric], width, label=metric, color=color, alpha=0.85, edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df["Model"], fontsize=10)
    ax.set_ylim(0.85, 1.05)
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()

    path = os.path.join(REPORTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {path}")
