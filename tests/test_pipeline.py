"""
test_pipeline.py
----------------
Unit tests for the Iris Classification pipeline.

Run:
    pytest tests/ -v
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_iris_dataset
from src.preprocessing import split_features_target, split_train_test, scale_features
from src.train import get_models, train_all_models


# ── Fixtures ────────────────────────────────────────────────

@pytest.fixture(scope="module")
def iris_df():
    return load_iris_dataset(save_csv=False)


@pytest.fixture(scope="module")
def split_data(iris_df):
    X, y = split_features_target(iris_df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    return X_train_s, X_test_s, y_train, y_test, scaler


# ── Data Tests ───────────────────────────────────────────────

def test_dataset_shape(iris_df):
    assert iris_df.shape == (150, 6), "Expected 150 rows and 6 columns."


def test_no_missing_values(iris_df):
    assert iris_df.isnull().sum().sum() == 0, "Dataset should have no missing values."


def test_class_balance(iris_df):
    counts = iris_df["species"].value_counts()
    assert all(counts == 50), "Each class should have exactly 50 samples."


def test_feature_columns(iris_df):
    expected = {"sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"}
    assert expected.issubset(set(iris_df.columns))


# ── Preprocessing Tests ──────────────────────────────────────

def test_train_test_split_sizes(split_data):
    X_train, X_test, y_train, y_test, _ = split_data
    assert len(X_train) == 120, "Train set should have 120 samples."
    assert len(X_test) == 30, "Test set should have 30 samples."


def test_scaling_mean_near_zero(split_data):
    X_train_s, _, _, _, _ = split_data
    means = np.abs(X_train_s.mean(axis=0))
    assert all(means < 0.1), "Scaled train features should have near-zero mean."


def test_scaling_std_near_one(split_data):
    X_train_s, _, _, _, _ = split_data
    stds = X_train_s.std(axis=0)
    assert all(np.abs(stds - 1.0) < 0.1), "Scaled train features should have std near 1."


# ── Model Tests ──────────────────────────────────────────────

def test_models_train_and_predict(split_data):
    X_train, X_test, y_train, y_test, _ = split_data
    models = get_models()
    trained = train_all_models(models, X_train, y_train)

    for name, model in trained.items():
        preds = model.predict(X_test)
        assert len(preds) == len(y_test), f"{name}: prediction length mismatch."
        assert set(preds).issubset({0, 1, 2}), f"{name}: unexpected class labels."


def test_model_accuracy_above_threshold(split_data):
    from sklearn.metrics import accuracy_score
    X_train, X_test, y_train, y_test, _ = split_data
    models = get_models()
    trained = train_all_models(models, X_train, y_train)

    for name, model in trained.items():
        acc = accuracy_score(y_test, model.predict(X_test))
        assert acc >= 0.90, f"{name} accuracy {acc:.2%} is below the 90% threshold."
