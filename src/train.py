"""
train.py
--------
Trains multiple classifiers and returns trained model objects.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, Any


def get_models() -> Dict[str, Any]:
    """
    Returns a dictionary of classifier instances to evaluate.

    Returns:
        Dict[str, estimator]: Named sklearn estimators.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=200, random_state=42
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=4, random_state=42
        ),
    }


def train_all_models(
    models: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Dict[str, Any]:
    """
    Trains all provided models on the training data.

    Args:
        models: Dictionary of {name: estimator}.
        X_train: Training feature matrix.
        y_train: Training labels.

    Returns:
        Dict[str, estimator]: The same dictionary with fitted models.
    """
    print("\n[INFO] Training models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"  ✅ {name} — trained.")
    return models
