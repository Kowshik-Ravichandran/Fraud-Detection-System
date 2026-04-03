# 💳 Financial Fraud Detection System

A complete Machine Learning project that detects fraudulent credit card transactions using **Logistic Regression** and **Random Forest** classifiers.

---

## 📖 Overview

Credit card fraud is a critical problem in the financial industry. This project uses the publicly available **Credit Card Fraud Detection Dataset** from Kaggle to build, train, and evaluate ML models that can classify transactions as **Normal (0)** or **Fraudulent (1)**.

The dataset contains **284,807 transactions**, of which only **492 (0.17%)** are fraudulent — making this a highly imbalanced classification problem.

---

## 📁 Project Structure

```
fraud_detection_project/
│
├── data/
│   └── creditcard.csv          # Dataset (download from Kaggle)
│
├── notebook/
│   └── fraud_detection.ipynb   # Interactive Jupyter Notebook
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Data loading, EDA, scaling, SMOTE
│   ├── train_model.py          # Model training (LR + RF)
│   └── evaluate_model.py       # Metrics, visualizations, comparison
│
├── models/                     # Saved trained models (auto-created)
├── outputs/                    # Saved charts & figures (auto-created)
├── requirements.txt            # Python dependencies
└── README.md                   # You are here!
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Name** | Credit Card Fraud Detection |
| **Source** | [Kaggle — mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| **Rows** | 284,807 |
| **Features** | 30 (V1–V28 from PCA, Time, Amount) |
| **Target** | `Class` (0 = Normal, 1 = Fraud) |
| **Imbalance** | Only 0.17% are fraud |

> **Note:** Due to confidentiality, the original features have been transformed using PCA. Only `Time` and `Amount` are in their original form.

---

## 🧠 Models Used

| Model | Description |
|---|---|
| **Logistic Regression** | A fast, interpretable linear model used as a strong baseline |
| **Random Forest** | An ensemble of decision trees providing higher accuracy and feature importance |

**Class imbalance** is handled using **SMOTE** (Synthetic Minority Over-sampling Technique) on the training set only.

---

## 📈 Evaluation Metrics

Each model is evaluated using:

- **Accuracy** — Overall correctness
- **Precision** — Of all predicted frauds, how many are actually fraud?
- **Recall** — Of all actual frauds, how many did we catch?
- **F1 Score** — Harmonic mean of Precision and Recall
- **Confusion Matrix** — Visual breakdown of TP, TN, FP, FN

---

## 📉 Visualizations Generated

| Chart | File |
|---|---|
| Fraud vs Non-Fraud distribution | `outputs/class_distribution.png` |
| Confusion Matrix (Logistic Regression) | `outputs/confusion_matrix_logistic_regression.png` |
| Confusion Matrix (Random Forest) | `outputs/confusion_matrix_random_forest.png` |
| Top 15 Feature Importances (RF) | `outputs/feature_importance.png` |
| Model Comparison (side-by-side) | `outputs/model_comparison.png` |

---

## 🚀 How to Run

### 1. Clone or Download This Project

```bash
git clone <your-repo-url>
cd fraud_detection_project
```

### 2. Install Dependencies

Make sure you have Python 3.8+ installed, then run:

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

1. Go to [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Download `creditcard.csv`
3. Place it inside the `data/` folder

### 4. Run the Full Pipeline

**Option A — Run from the command line:**

```bash
# Run only preprocessing
python src/data_preprocessing.py

# Run training (includes preprocessing)
python src/train_model.py

# Run full evaluation (includes training + visualizations)
python src/evaluate_model.py
```

**Option B — Use the Jupyter Notebook:**

```bash
jupyter notebook notebook/fraud_detection.ipynb
```

The notebook contains all steps in an interactive format with inline visualizations.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | ML models & metrics |
| `imbalanced-learn` | SMOTE for handling class imbalance |
| `matplotlib` | Plotting & visualization |
| `seaborn` | Statistical data visualization |
| `joblib` | Model serialization |
| `jupyter` | Interactive notebook environment |

---

## 🤝 Credits

- **Dataset**: [Machine Learning Group — ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Libraries**: Scikit-learn, Pandas, Matplotlib, Seaborn, Imbalanced-Learn

---

## 📝 License

This project is for educational purposes. The dataset is provided by the Machine Learning Group of Université Libre de Bruxelles (ULB) under the [Database Contents License (DbCL)](https://opendatacommons.org/licenses/dbcl/1-0/).
