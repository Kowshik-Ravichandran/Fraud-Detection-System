"""
=============================================================================
Model Training Module
=============================================================================
This module trains machine learning models for fraud detection:
    1. Logistic Regression
    2. Random Forest Classifier

Both models are trained on the preprocessed (scaled & SMOTE-balanced)
training data and saved to disk for later evaluation.
=============================================================================
"""

import os
import time
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Local imports
from data_preprocessing import preprocess_pipeline


# ---------------------------------------------------------------------------
# 1. TRAIN LOGISTIC REGRESSION
# ---------------------------------------------------------------------------
def train_logistic_regression(X_train: np.ndarray, y_train: np.ndarray):
    """
    Train a Logistic Regression classifier.

    Logistic Regression is a simple yet effective linear model that works
    well as a baseline for binary classification problems.

    Parameters
    ----------
    X_train : np.ndarray
        Training features (scaled & balanced).
    y_train : np.ndarray
        Training labels.

    Returns
    -------
    LogisticRegression
        The trained model.
    """
    print("\n" + "=" * 60)
    print("  TRAINING: Logistic Regression")
    print("=" * 60)

    model = LogisticRegression(
        max_iter=1000,      # increase iterations for convergence
        random_state=42,
        solver="lbfgs",     # good default solver for binary classification
        n_jobs=-1           # use all CPU cores
    )

    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"✅ Logistic Regression trained in {elapsed:.2f}s")
    return model


# ---------------------------------------------------------------------------
# 2. TRAIN RANDOM FOREST
# ---------------------------------------------------------------------------
def train_random_forest(X_train: np.ndarray, y_train: np.ndarray):
    """
    Train a Random Forest classifier.

    Random Forest is an ensemble of decision trees that typically provides
    higher accuracy and also exposes feature importance scores.

    Parameters
    ----------
    X_train : np.ndarray
        Training features (scaled & balanced).
    y_train : np.ndarray
        Training labels.

    Returns
    -------
    RandomForestClassifier
        The trained model.
    """
    print("\n" + "=" * 60)
    print("  TRAINING: Random Forest")
    print("=" * 60)

    model = RandomForestClassifier(
        n_estimators=100,    # number of trees in the forest
        max_depth=20,        # limit tree depth to reduce overfitting
        min_samples_split=5, # minimum samples to split a node
        random_state=42,
        n_jobs=-1            # use all CPU cores
    )

    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"✅ Random Forest trained in {elapsed:.2f}s")
    return model


from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# 3. TRAIN XGBOOST
# ---------------------------------------------------------------------------
def train_xgboost(X_train: np.ndarray, y_train: np.ndarray):
    """
    Train an XGBoost classifier.

    XGBoost (Extreme Gradient Boosting) is a powerful tree-based ensemble 
    that often outperforms Random Forest on tabular datasets.

    Parameters
    ----------
    X_train : np.ndarray
        Training features (scaled & balanced).
    y_train : np.ndarray
        Training labels.

    Returns
    -------
    XGBClassifier
        The trained model.
    """
    print("\n" + "=" * 60)
    print("  TRAINING: XGBoost")
    print("=" * 60)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss',
        n_jobs=-1
    )

    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"✅ XGBoost trained in {elapsed:.2f}s")
    return model


# ---------------------------------------------------------------------------
# 4. SAVE MODELS TO DISK
# ---------------------------------------------------------------------------
def save_model(model, filename: str, models_dir: str = None):
    """
    Serialize a trained model to disk using joblib.

    Parameters
    ----------
    model : sklearn estimator
        The trained model to save.
    filename : str
        Name of the output file (e.g., "logistic_regression.pkl").
    models_dir : str, optional
        Directory to save models. Defaults to ../models relative to this file.
    """
    if models_dir is None:
        models_dir = os.path.join(os.path.dirname(__file__), "..", "models")

    os.makedirs(models_dir, exist_ok=True)
    filepath = os.path.join(models_dir, filename)
    joblib.dump(model, filepath)
    print(f"💾 Model saved to: {filepath}")


# ---------------------------------------------------------------------------
# 5. FULL TRAINING PIPELINE
# ---------------------------------------------------------------------------
def training_pipeline(data_path: str, dataset_prefix: str = ""):
    """
    Execute the end-to-end training pipeline:
        preprocess → train LR → train RF → train XGB → save all

    Parameters
    ----------
    data_path : str
        Path to the dataset.
    dataset_prefix: str
        Prefix for saving models, e.g. "creditcard" or "paysim".

    Returns
    -------
    dict
        Dictionary containing the trained models and processed data:
        {
            "logistic_regression": model,
            "random_forest": model,
            "xgboost": model,
            "X_train": ndarray,
            "X_test": ndarray,
            "y_train": ndarray,
            "y_test": ndarray,
            "scaler": StandardScaler,
        }
    """
    print("\n" + "🚀" * 20)
    print("  FINANCIAL FRAUD DETECTION — TRAINING PIPELINE")
    print("🚀" * 20)

    # ----- Preprocessing -----
    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(data_path)

    # ----- Train models -----
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    # ----- Save models -----
    prefix = f"{dataset_prefix}_" if dataset_prefix else ""
    save_model(lr_model, f"{prefix}logistic_regression.pkl")
    save_model(rf_model, f"{prefix}random_forest.pkl")
    save_model(xgb_model, f"{prefix}xgboost.pkl")
    save_model(scaler, f"{prefix}scaler.pkl")

    print("\n✅ Training pipeline complete!")

    return {
        "logistic_regression": lr_model,
        "random_forest": rf_model,
        "xgboost": xgb_model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
    }


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
    results = training_pipeline(DATA_PATH)

    print("\n📝 Summary:")
    print(f"   Logistic Regression — type: {type(results['logistic_regression']).__name__}")
    print(f"   Random Forest       — type: {type(results['random_forest']).__name__}")
    print(f"   XGBoost             — type: {type(results['xgboost']).__name__}")
    print(f"   Training samples    : {results['X_train'].shape[0]:,}")
    print(f"   Testing samples     : {results['X_test'].shape[0]:,}")
