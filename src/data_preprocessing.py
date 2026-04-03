"""
=============================================================================
Data Preprocessing Module
=============================================================================
This module handles all data loading, cleaning, and preparation steps
for the Financial Fraud Detection System.

Steps performed:
    1. Load the Credit Card Fraud Detection dataset
    2. Inspect the data for missing values and basic statistics
    3. Handle class imbalance using SMOTE (Synthetic Minority Over-sampling)
    4. Scale/normalize numerical features
    5. Split the data into training and testing sets
=============================================================================
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


# ---------------------------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------------------------
def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the specified fraud detection CSV file into a Pandas DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the CSV file (e.g., "data/creditcard.csv" or "data/paysim.csv").

    Returns
    -------
    pd.DataFrame
        The loaded dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'."
        )

    df = pd.read_csv(filepath)
    
    # Specific preprocessing for PaySim dataset
    if "isFraud" in df.columns:
        print("\n🔧 Processing PaySim dataset specifically...")
        cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
        
        if 'type' in df.columns:
            df = pd.get_dummies(df, columns=['type'], drop_first=True)
            
        df = df.rename(columns={'isFraud': 'Class', 'amount': 'Amount', 'step': 'Time'})
        
        # Downsample normal transactions for local performance
        fraud_df = df[df['Class'] == 1]
        normal_df = df[df['Class'] == 0].sample(n=len(fraud_df) * 10, random_state=42)
        df = pd.concat([fraud_df, normal_df]).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"✅ Dataset loaded successfully — shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------------------------
def perform_eda(df: pd.DataFrame) -> None:
    """
    Print useful summary statistics and information about the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        The loaded dataset.
    """
    print("\n" + "=" * 60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Basic shape
    print(f"\n📊 Number of rows    : {df.shape[0]:,}")
    print(f"📊 Number of columns : {df.shape[1]}")

    # Data types
    print(f"\n📋 Data types:\n{df.dtypes.value_counts()}")

    # Missing values
    missing = df.isnull().sum().sum()
    print(f"\n🔍 Total missing values: {missing}")
    if missing > 0:
        print(df.isnull().sum()[df.isnull().sum() > 0])
    else:
        print("   ✅ No missing values found!")

    # Class distribution
    print("\n📈 Target class distribution:")
    class_counts = df["Class"].value_counts()
    for cls, count in class_counts.items():
        label = "Normal" if cls == 0 else "Fraud"
        pct = count / len(df) * 100
        print(f"   Class {cls} ({label}): {count:,}  ({pct:.3f}%)")

    # Quick statistical summary of 'Amount' and 'Time'
    print("\n💰 Transaction Amount summary:")
    print(df["Amount"].describe().to_string())

    print("\n⏱️  Time feature summary:")
    print(df["Time"].describe().to_string())
    print()


# ---------------------------------------------------------------------------
# 3. CHECK AND HANDLE MISSING VALUES
# ---------------------------------------------------------------------------
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check for missing values and fill or drop as appropriate.
    For this dataset, there are typically no missing values, but this
    function is included for completeness and best practice.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset.

    Returns
    -------
    pd.DataFrame
        The cleaned dataset with no missing values.
    """
    before = len(df)
    df = df.dropna()
    after = len(df)

    if before != after:
        print(f"⚠️  Dropped {before - after} rows containing missing values.")
    else:
        print("✅ No missing values — no rows dropped.")

    return df


# ---------------------------------------------------------------------------
# 4. FEATURE SCALING
# ---------------------------------------------------------------------------
def scale_features(X_train: np.ndarray, X_test: np.ndarray):
    """
    Standardize features by removing the mean and scaling to unit variance.
    The scaler is fitted ONLY on the training set and then applied to
    both training and testing sets (to avoid data leakage).

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix.
    X_test : np.ndarray
        Testing feature matrix.

    Returns
    -------
    tuple
        (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()

    # Fit on training data only, then transform both sets
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("✅ Feature scaling complete (StandardScaler).")
    return X_train_scaled, X_test_scaled, scaler


# ---------------------------------------------------------------------------
# 5. HANDLE CLASS IMBALANCE WITH SMOTE
# ---------------------------------------------------------------------------
def handle_class_imbalance(X_train: np.ndarray, y_train: np.ndarray):
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique) to balance
    the training data.  This creates synthetic samples of the minority
    class (fraud) so the model is not biased towards the majority class.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix.
    y_train : np.ndarray
        Training target labels.

    Returns
    -------
    tuple
        (X_resampled, y_resampled)
    """
    print(f"\n⚖️  Class distribution BEFORE SMOTE:")
    unique, counts = np.unique(y_train, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"   Class {int(cls)}: {cnt:,}")

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"\n⚖️  Class distribution AFTER SMOTE:")
    unique, counts = np.unique(y_resampled, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"   Class {int(cls)}: {cnt:,}")

    return X_resampled, y_resampled


# ---------------------------------------------------------------------------
# 6. SPLIT DATA INTO TRAIN / TEST SETS
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Separate features and target, then split into training and testing sets.

    Parameters
    ----------
    df : pd.DataFrame
        The full dataset.
    test_size : float
        Proportion of data to use for testing (default 20%).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    # Separate features (X) and target (y)
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Perform the split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # keep the same fraud ratio in both sets
    )

    print(f"\n✅ Data split complete:")
    print(f"   Training set : {X_train.shape[0]:,} samples")
    print(f"   Testing set  : {X_test.shape[0]:,} samples")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 7. FULL PREPROCESSING PIPELINE
# ---------------------------------------------------------------------------
def preprocess_pipeline(filepath: str):
    """
    Execute the full preprocessing pipeline end-to-end:
        load → EDA → clean → split → scale → balance

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test, scaler)
        where X_train / y_train have been SMOTE-resampled.
    """
    # Step 1 — Load
    df = load_dataset(filepath)

    # Step 2 — EDA
    perform_eda(df)

    # Step 3 — Handle missing values
    df = handle_missing_values(df)

    # Step 4 — Train / Test split
    X_train, X_test, y_train, y_test = split_data(df)

    # Step 5 — Feature scaling
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train.values, X_test.values
    )

    # Step 6 — Handle class imbalance (only on training set!)
    X_train_balanced, y_train_balanced = handle_class_imbalance(
        X_train_scaled, y_train.values
    )

    return X_train_balanced, X_test_scaled, y_train_balanced, y_test.values, scaler


# ---------------------------------------------------------------------------
# MAIN (run standalone for quick testing)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(DATA_PATH)
    print(f"\n🎯 Final training set shape: {X_train.shape}")
    print(f"🎯 Final testing set shape : {X_test.shape}")
