"""
data_loader.py
--------------
Handles loading the Iris dataset and saving it as a CSV for reproducibility.
"""

import pandas as pd
from sklearn.datasets import load_iris
import os


def load_iris_dataset(save_csv: bool = True, data_dir: str = "data") -> pd.DataFrame:
    """
    Loads the Iris dataset from scikit-learn and returns it as a DataFrame.

    Args:
        save_csv (bool): If True, saves the dataset to data/iris.csv.
        data_dir (str): Directory to save the CSV file.

    Returns:
        pd.DataFrame: The full Iris dataset with feature columns and target.
    """
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    df["species_name"] = df["species"].map(
        {0: "setosa", 1: "versicolor", 2: "virginica"}
    )

    if save_csv:
        os.makedirs(data_dir, exist_ok=True)
        csv_path = os.path.join(data_dir, "iris.csv")
        df.to_csv(csv_path, index=False)
        print(f"[INFO] Dataset saved to '{csv_path}'")

    return df


def explore_dataset(df: pd.DataFrame) -> None:
    """
    Prints a comprehensive overview of the dataset.

    Args:
        df (pd.DataFrame): The Iris DataFrame.
    """
    print("\n" + "=" * 55)
    print("         IRIS DATASET — EXPLORATORY SUMMARY")
    print("=" * 55)

    print(f"\n📐 Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    print("\n📋 First 5 Rows:")
    print(df.head().to_string(index=False))

    print("\n📊 Basic Statistics:")
    print(df.describe().round(2).to_string())

    print("\n🔍 Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  ✅ No missing values found.")
    else:
        print(missing[missing > 0])

    print("\n🌸 Class Distribution:")
    counts = df["species_name"].value_counts()
    for name, count in counts.items():
        print(f"  {name.capitalize():<15} → {count} samples")

    print("=" * 55 + "\n")
