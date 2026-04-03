"""
=============================================================================
Model Evaluation Module
=============================================================================
This module evaluates trained models and produces:
    • Classification metrics (Accuracy, Precision, Recall, F1 Score)
    • Confusion Matrix visualizations
    • Fraud vs Non-Fraud distribution plot
    • Feature Importance chart (Random Forest)

All visualizations are saved to the 'outputs/' directory.
=============================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Local imports
from train_model import training_pipeline


# ---------------------------------------------------------------------------
# GLOBAL STYLE SETTINGS
# ---------------------------------------------------------------------------
# Use a modern dark style for all plots
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("viridis")

# Output directory for saved figures
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. COMPUTE CLASSIFICATION METRICS
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict:
    """
    Compute and print classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels.
    y_pred : np.ndarray
        Predicted labels.
    model_name : str
        Name of the model (for display purposes).

    Returns
    -------
    dict
        Dictionary of metric names → values.
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
    }

    print(f"\n{'=' * 60}")
    print(f"  EVALUATION: {model_name}")
    print(f"{'=' * 60}")
    for name, value in metrics.items():
        print(f"   {name:<12}: {value:.4f}")

    # Also print the full classification report
    print(f"\n📋 Classification Report ({model_name}):")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Fraud"]))

    return metrics


# ---------------------------------------------------------------------------
# 2. PLOT CONFUSION MATRIX
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, save: bool = True, dataset_prefix: str = ""
):
    """
    Plot a styled confusion matrix heatmap.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels.
    y_pred : np.ndarray
        Predicted labels.
    model_name : str
        Name of the model.
    save : bool
        Whether to save the figure to disk.
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Normal", "Fraud"],
        yticklabels=["Normal", "Fraud"],
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save:
        prefix = f"{dataset_prefix}_" if dataset_prefix else ""
        filename = f"{prefix}confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(filepath, dpi=150)
        print(f"📊 Confusion matrix saved to: {filepath}")

    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. PLOT FRAUD VS NON-FRAUD DISTRIBUTION
# ---------------------------------------------------------------------------
def plot_class_distribution(y: np.ndarray, title: str = "Class Distribution", save: bool = True, dataset_prefix: str = ""):
    """
    Bar chart showing the distribution of Normal vs Fraud transactions.

    Parameters
    ----------
    y : np.ndarray
        Target labels (0 = Normal, 1 = Fraud).
    title : str
        Title for the plot.
    save : bool
        Whether to save the figure.
    """
    unique, counts = np.unique(y, return_counts=True)
    labels = ["Normal (0)", "Fraud (1)"]
    colors = ["#2ecc71", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts, color=colors, edgecolor="black", linewidth=0.8)

    # Add count annotations on top of each bar
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_ylabel("Number of Transactions", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()

    if save:
        prefix = f"{dataset_prefix}_" if dataset_prefix else ""
        filepath = os.path.join(OUTPUT_DIR, f"{prefix}class_distribution.png")
        fig.savefig(filepath, dpi=150)
        print(f"📊 Class distribution plot saved to: {filepath}")

    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. PLOT FEATURE IMPORTANCE (RANDOM FOREST)
# ---------------------------------------------------------------------------
def plot_feature_importance(model, feature_names: list, top_n: int = 15, save: bool = True, dataset_prefix: str = ""):
    """
    Horizontal bar chart of the top-N most important features from
    a Random Forest model.

    Parameters
    ----------
    model : RandomForestClassifier
        A fitted Random Forest model.
    feature_names : list
        List of feature column names.
    top_n : int
        Number of top features to display.
    save : bool
        Whether to save the figure.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]  # top N indices

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(
        range(len(indices)),
        importances[indices],
        color=sns.color_palette("viridis", len(indices)),
        edgecolor="black",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title(
        f"Top {top_n} Feature Importances (Random Forest)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()

    if save:
        prefix = f"{dataset_prefix}_" if dataset_prefix else ""
        filepath = os.path.join(OUTPUT_DIR, f"{prefix}feature_importance.png")
        fig.savefig(filepath, dpi=150)
        print(f"📊 Feature importance plot saved to: {filepath}")

    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. COMPARE MODELS SIDE-BY-SIDE
# ---------------------------------------------------------------------------
def plot_model_comparison(metrics_dict: dict, save: bool = True, dataset_prefix: str = ""):
    """
    Grouped bar chart comparing all metric scores for each model.

    Parameters
    ----------
    metrics_dict : dict
        {model_name: {metric_name: value, ...}, ...}
    save : bool
        Whether to save the figure.
    """
    model_names = list(metrics_dict.keys())
    metric_names = list(next(iter(metrics_dict.values())).keys())
    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#3498db", "#e67e22", "#2ecc71"]

    for i, (model_name, metrics) in enumerate(metrics_dict.items()):
        values = [metrics[m] for m in metric_names]
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=model_name, color=colors[i],
                       edgecolor="black", linewidth=0.5)

        # Annotate each bar with its value
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=11)
    plt.tight_layout()

    if save:
        prefix = f"{dataset_prefix}_" if dataset_prefix else ""
        filepath = os.path.join(OUTPUT_DIR, f"{prefix}model_comparison.png")
        fig.savefig(filepath, dpi=150)
        print(f"📊 Model comparison chart saved to: {filepath}")

    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. FULL EVALUATION PIPELINE
# ---------------------------------------------------------------------------
def evaluation_pipeline(data_path: str, dataset_prefix: str = ""):
    """
    End-to-end evaluation pipeline:
        train both models → evaluate on test set → generate all visualizations

    Parameters
    ----------
    data_path : str
        Path to the creditcard.csv dataset.
    """
    # ----- Train models -----
    results = training_pipeline(data_path, dataset_prefix)

    X_test = results["X_test"]
    y_test = results["y_test"]
    lr_model = results["logistic_regression"]
    rf_model = results["random_forest"]
    xgb_model = results["xgboost"]

    # ----- Get feature names for importance plot -----
    # The original features are V1-V28, Time, Amount
    # After scaling they keep the same order
    df_temp = pd.read_csv(data_path)
    feature_names = [c for c in df_temp.columns if c != "Class"]

    # ----- Predictions -----
    lr_preds = lr_model.predict(X_test)
    rf_preds = rf_model.predict(X_test)
    xgb_preds = xgb_model.predict(X_test)

    # ----- Metrics -----
    lr_metrics = compute_metrics(y_test, lr_preds, "Logistic Regression")
    rf_metrics = compute_metrics(y_test, rf_preds, "Random Forest")
    xgb_metrics = compute_metrics(y_test, xgb_preds, "XGBoost")

    # ----- Visualizations -----
    print("\n" + "=" * 60)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 60)

    # 1. Fraud vs Non-Fraud distribution (full dataset)
    plot_class_distribution(
        df_temp["Class"].values,
        title="Fraud vs Non-Fraud Distribution (Full Dataset)",
        dataset_prefix=dataset_prefix
    )

    # 2. Confusion matrices
    plot_confusion_matrix(y_test, lr_preds, "Logistic Regression", dataset_prefix=dataset_prefix)
    plot_confusion_matrix(y_test, rf_preds, "Random Forest", dataset_prefix=dataset_prefix)
    plot_confusion_matrix(y_test, xgb_preds, "XGBoost", dataset_prefix=dataset_prefix)

    # 3. Feature importance (Random Forest)
    plot_feature_importance(rf_model, feature_names, top_n=15, dataset_prefix=dataset_prefix)

    # 4. Side-by-side model comparison
    all_metrics = {
        "Logistic Regression": lr_metrics,
        "Random Forest": rf_metrics,
        "XGBoost": xgb_metrics,
    }
    plot_model_comparison(all_metrics, dataset_prefix=dataset_prefix)

    print("\n" + "🏁" * 20)
    print("  EVALUATION COMPLETE — all figures saved to 'outputs/' folder.")
    print("🏁" * 20)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
    evaluation_pipeline(DATA_PATH)
