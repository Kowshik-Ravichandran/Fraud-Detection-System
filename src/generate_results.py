import os
import json
import sys
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))
from evaluate_model import evaluation_pipeline, compute_metrics
from train_model import training_pipeline

def generate_results_for_dataset(dataset_filename, prefix):
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", dataset_filename)
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    results_file = os.path.join(output_dir, f"results_{prefix}.json")

    if not os.path.exists(data_path):
        print(f"⚠️  Skipping {dataset_filename} - file not found.")
        return

    print(f"\n🚀 Processing dataset: {dataset_filename} (Prefix: {prefix})")
    
    results = training_pipeline(data_path, dataset_prefix=prefix)
    X_test = results["X_test"]
    y_test = results["y_test"]
    lr_model = results["logistic_regression"]
    rf_model = results["random_forest"]
    xgb_model = results["xgboost"]

    lr_preds = lr_model.predict(X_test)
    rf_preds = rf_model.predict(X_test)
    xgb_preds = xgb_model.predict(X_test)

    lr_metrics = compute_metrics(y_test, lr_preds, f"Logistic Regression ({prefix})")
    rf_metrics = compute_metrics(y_test, rf_preds, f"Random Forest ({prefix})")
    xgb_metrics = compute_metrics(y_test, xgb_preds, f"XGBoost ({prefix})")

    # Pick a random sample transaction for simulation
    random_idx = np.random.randint(0, len(X_test))
    sample_transaction = X_test[random_idx].tolist()
    sample_label = int(y_test[random_idx])
    
    # Try to find a fraud sample specifically for better demo
    fraud_indices = np.where(y_test == 1)[0]
    if len(fraud_indices) > 0:
        f_idx = np.random.choice(fraud_indices)
        fraud_sample = X_test[f_idx].tolist()
    else:
        fraud_sample = sample_transaction

    # Generate charts (prefix is passed down)
    # We call evaluation_pipeline to generate the PNGs with the right prefix
    # Wait, we already did training, evaluate_model re-does it.
    # Instead of evaluate_model.evaluation_pipeline, we just generate charts here or edit evaluate_model.
    # Actually, let's just use the functions from evaluate_model directly here to avoid retraining!
    from evaluate_model import plot_class_distribution, plot_confusion_matrix, plot_feature_importance, plot_model_comparison
    
    # Feature names
    df_temp = pd.read_csv(data_path)
    # If paysim, we drop and encode
    if "isFraud" in df_temp.columns:
        cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
        df_temp = df_temp.drop(columns=[c for c in cols_to_drop if c in df_temp.columns], errors='ignore')
        if 'type' in df_temp.columns:
            df_temp = pd.get_dummies(df_temp, columns=['type'], drop_first=True)
        df_temp = df_temp.rename(columns={'isFraud': 'Class', 'amount': 'Amount', 'step': 'Time'})
        
    feature_names = [c for c in df_temp.columns if c != "Class"]

    # 1. Distribution
    plot_class_distribution(
        df_temp["Class"].values,
        title=f"Fraud vs Non-Fraud Distribution ({prefix})",
        dataset_prefix=prefix
    )

    # 2. Confusion Matrices
    plot_confusion_matrix(y_test, lr_preds, "Logistic Regression", dataset_prefix=prefix)
    plot_confusion_matrix(y_test, rf_preds, "Random Forest", dataset_prefix=prefix)
    plot_confusion_matrix(y_test, xgb_preds, "XGBoost", dataset_prefix=prefix)

    # 3. Feature Importance
    plot_feature_importance(rf_model, feature_names, top_n=15, dataset_prefix=prefix)

    # 4. Model Comparison
    all_metrics = {
        "Logistic Regression": lr_metrics,
        "Random Forest": rf_metrics,
        "XGBoost": xgb_metrics,
    }
    plot_model_comparison(all_metrics, dataset_prefix=prefix)

    pfx = f"{prefix}_" if prefix else ""
    # Final JSON structure
    data = {
        "dataset_name": "Credit Card Fraud" if prefix == "creditcard" else "PaySim Mobile Transactions",
        "models": {
            "logistic_regression": {
                "name": "Logistic Regression",
                "metrics": lr_metrics,
                "confusion_matrix": f"{pfx}confusion_matrix_logistic_regression.png"
            },
            "random_forest": {
                "name": "Random Forest",
                "metrics": rf_metrics,
                "confusion_matrix": f"{pfx}confusion_matrix_random_forest.png",
                "feature_importance": f"{pfx}feature_importance.png"
            },
            "xgboost": {
                "name": "XGBoost",
                "metrics": xgb_metrics,
                "confusion_matrix": f"{pfx}confusion_matrix_xgboost.png"
            }
        },
        "general": {
            "class_distribution": f"{pfx}class_distribution.png",
            "model_comparison": f"{pfx}model_comparison.png",
            "total_samples": int(len(df_temp)),
            "test_samples": int(len(y_test)),
            "fraud_count": int(np.sum(df_temp['Class'] == 1))
        },
        "samples": {
            "normal": sample_transaction,
            "normal_label": sample_label,
            "fraud": fraud_sample,
            "fraud_label": 1
        },
        "feature_names": feature_names
    }

    with open(results_file, "w") as f:
        json.dump(data, f, indent=4)

    print(f"✅ Results saved to {results_file}")

def generate_all():
    generate_results_for_dataset("creditcard.csv", "creditcard")
    generate_results_for_dataset("paysim.csv", "paysim")

if __name__ == "__main__":
    generate_all()
