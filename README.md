# 🌸 Iris Flower Classification

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen)]()

> A production-grade machine learning project to classify Iris flowers into three species — *Setosa*, *Versicolor*, and *Virginica* — using classical ML algorithms.

---

## 📌 Project Overview

This project is part of a machine learning internship and demonstrates the full ML pipeline:
- Exploratory Data Analysis (EDA)
- Data preprocessing and splitting
- Model training with multiple classifiers
- Model evaluation with metrics and visualizations
- Model serialization for deployment

**Dataset:** [UCI Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris) (also available via `scikit-learn`)

---

## 🗂️ Project Structure

```
iris-flower-classification/
├── data/                    # Raw and processed data
│   └── iris.csv
├── models/                  # Saved trained models
│   └── best_model.pkl
├── notebooks/               # Jupyter notebooks for EDA
│   └── 01_eda_and_modeling.ipynb
├── reports/                 # Output charts and metrics
│   ├── confusion_matrix.png
│   ├── feature_distributions.png
│   └── model_comparison.png
├── src/                     # Source code (modular)
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/                   # Unit tests
│   └── test_pipeline.py
├── main.py                  # Entry point — runs full pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/iris-flower-classification.git
cd iris-flower-classification
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Project

### Run the Full ML Pipeline
```bash
python main.py
```

This will:
1. Load and explore the dataset
2. Generate EDA visualizations → saved in `reports/`
3. Train 4 classifiers (Logistic Regression, KNN, Decision Tree, Random Forest)
4. Evaluate all models and print a comparison table
5. Save the best model to `models/best_model.pkl`

### Run Unit Tests
```bash
python -m pytest tests/ -v
```

### Predict on New Data
```bash
python src/predict.py --sepal_length 5.1 --sepal_width 3.5 --petal_length 1.4 --petal_width 0.2
```

---

## 📊 Results

| Model               | Accuracy | Precision | Recall | F1 Score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | ~96%     | ~96%      | ~96%   | ~96%     |
| K-Nearest Neighbors | ~97%     | ~97%      | ~97%   | ~97%     |
| Decision Tree       | ~95%     | ~95%      | ~95%   | ~95%     |
| Random Forest       | ~97%     | ~97%      | ~97%   | ~97%     |

> Results may vary slightly due to random state in train/test split.

---

## 📈 Visualizations

All plots are saved to the `reports/` directory after running `main.py`:
- **Feature Distributions** — histograms and KDE for all 4 features
- **Scatter Plot Matrix** — pairwise feature relationships by class
- **Confusion Matrix** — for the best model
- **Model Comparison** — bar chart of accuracy across models

---

## 🧠 Key Concepts Demonstrated

- Exploratory Data Analysis (EDA)
- Train/Test Split (80/20 stratified)
- Feature Scaling with `StandardScaler`
- Multi-class Classification
- Evaluation: Accuracy, Precision, Recall, F1, Confusion Matrix
- Model Persistence with `joblib`

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **scikit-learn** — ML models and evaluation
- **pandas / numpy** — Data manipulation
- **matplotlib / seaborn** — Visualization
- **joblib** — Model saving
- **pytest** — Unit testing

---

## 👤 Author

**[Your Name]**  
Machine Learning Internship Project  
📧 your.email@example.com  
🔗 [LinkedIn](https://linkedin.com/in/yourprofile)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
