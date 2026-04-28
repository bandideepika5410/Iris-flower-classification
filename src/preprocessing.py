"""
preprocessing.py
----------------
Handles feature/target splitting, train/test split, and feature scaling.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple


FEATURE_COLS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
TARGET_COL = "species"


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Splits the DataFrame into features (X) and target (y).

    Args:
        df (pd.DataFrame): Full Iris DataFrame.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: (X, y)
    """
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits data into stratified train and test sets.

    Args:
        X: Feature matrix.
        y: Target labels.
        test_size (float): Fraction for test set. Default 0.2 (80/20 split).
        random_state (int): Seed for reproducibility.

    Returns:
        Tuple: X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[INFO] Train size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Applies StandardScaler (fit on train, transform both).

    Args:
        X_train: Training features.
        X_test: Test features.

    Returns:
        Tuple: (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("[INFO] Feature scaling applied (StandardScaler).")
    return X_train_scaled, X_test_scaled, scaler
