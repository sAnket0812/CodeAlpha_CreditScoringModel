import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "splits"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "optimization"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_df.drop(columns=["DEFAULT"])
y_train = train_df["DEFAULT"]

X_val = val_df.drop(columns=["DEFAULT"])
y_val = val_df["DEFAULT"]

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

class_weight = negative_count / positive_count

print("=" * 60)
print("CREDITRISK AI - MODEL OPTIMIZATION")
print("=" * 60)

print("\nNon-Default Training Records:", negative_count)
print("Default Training Records:", positive_count)
print("Calculated Class Weight:", round(class_weight, 4))

# Baseline model

baseline_model = joblib.load(
    MODEL_DIR / "xgboost.joblib"
)

candidates = {
    "Baseline XGBoost": baseline_model
}

# Optimization configurations

configurations = {
    "Balanced XGBoost": {
        "n_estimators": 250,
        "max_depth": 5,
        "learning_rate": 0.05,
        "scale_pos_weight": class_weight,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },

    "Regularized XGBoost": {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.05,
        "scale_pos_weight": np.sqrt(class_weight),
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 5
    },

    "Advanced XGBoost": {
        "n_estimators": 350,
        "max_depth": 4,
        "learning_rate": 0.03,
        "scale_pos_weight": class_weight,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 3
    }
}

# Train optimized models

for name, params in configurations.items():

    print("\nTraining:", name)

    model = XGBClassifier(
        **params,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2
    )

    model.fit(X_train, y_train)

    candidates[name] = model

    print("Training Completed")

# Evaluation function

def evaluate_model(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": float(threshold),
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            y_true, probabilities
        ),
        "Average Precision": average_precision_score(
            y_true, probabilities
        ),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp),
        "True Negatives": int(tn)
    }

# Compare all model configurations

comparison = []

for name, model in candidates.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    metrics = evaluate_model(
        y_val,
        probabilities,
        threshold=0.5
    )

    comparison.append({
        "Model": name,
        **metrics
    })

comparison_df = pd.DataFrame(comparison)

comparison_df = comparison_df.sort_values(
    by=["ROC AUC", "Average Precision"],
    ascending=False
)

comparison_df.to_csv(
    REPORT_DIR / "optimization_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("OPTIMIZED MODEL COMPARISON")
print("=" * 60)

print(comparison_df.round(4).to_string(index=False))

# Select the best model

best_model_name = comparison_df.iloc[0]["Model"]

best_model = candidates[best_model_name]

best_probabilities = best_model.predict_proba(X_val)[:, 1]

print("\nSelected Model:", best_model_name)

# Threshold optimization

precision, recall, thresholds = precision_recall_curve(
    y_val,
    best_probabilities
)

f1_scores = np.divide(
    2 * precision[:-1] * recall[:-1],
    precision[:-1] + recall[:-1],
    out=np.zeros_like(thresholds, dtype=float),
    where=(precision[:-1] + recall[:-1]) != 0
)

best_index = np.argmax(f1_scores)

optimal_threshold = float(thresholds[best_index])

print("\nOptimal Threshold:", round(optimal_threshold, 4))

# Compare before and after optimization

baseline_probabilities = baseline_model.predict_proba(
    X_val
)[:, 1]

baseline_metrics = evaluate_model(
    y_val,
    baseline_probabilities,
    0.5
)

selected_default_metrics = evaluate_model(
    y_val,
    best_probabilities,
    0.5
)

optimized_metrics = evaluate_model(
    y_val,
    best_probabilities,
    optimal_threshold
)

final_comparison = pd.DataFrame([
    {
        "Stage": "Original Baseline",
        **baseline_metrics
    },
    {
        "Stage": "Selected Model at 0.5",
        **selected_default_metrics
    },
    {
        "Stage": "Threshold Optimized",
        **optimized_metrics
    }
])

final_comparison.to_csv(
    REPORT_DIR / "before_after_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("BEFORE AND AFTER OPTIMIZATION")
print("=" * 60)

print(final_comparison.round(4).to_string(index=False))

# Generate threshold analysis graph

plt.figure(figsize=(10, 6))

plt.plot(
    thresholds,
    precision[:-1],
    label="Precision"
)

plt.plot(
    thresholds,
    recall[:-1],
    label="Recall"
)

plt.plot(
    thresholds,
    f1_scores,
    label="F1 Score",
    linewidth=2
)

plt.axvline(
    optimal_threshold,
    color="black",
    linestyle="--",
    label=f"Optimal Threshold = {optimal_threshold:.3f}"
)

plt.title("Classification Threshold Optimization")
plt.xlabel("Decision Threshold")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "threshold_optimization.png",
    dpi=300
)

plt.close()

# Save selected model

joblib.dump(
    best_model,
    MODEL_DIR / "optimized_model.joblib"
)

# Save model configuration

metadata = {
    "model_name": best_model_name,
    "threshold": optimal_threshold,
    "selection_metric": "ROC AUC",
    "threshold_metric": "F1 Score",
    "input_features": X_train.columns.tolist(),
    "validation_metrics": optimized_metrics,
    "probability_calibrated": False,
    "test_evaluated": False
}

with open(
    MODEL_DIR / "model_metadata.json",
    "w"
) as file:

    json.dump(metadata, file, indent=4)

# Improvement analysis

print("\nRecall Improvement:",
      round(
          (optimized_metrics["Recall"]
           - baseline_metrics["Recall"]) * 100, 2
      ),
      "percentage points")

print("F1 Score Improvement:",
      round(
          optimized_metrics["F1 Score"]
          - baseline_metrics["F1 Score"], 4
      ))

print("Reduction in Missed Defaults:",
      baseline_metrics["False Negatives"]
      - optimized_metrics["False Negatives"])

print("\nOptimized Model Saved")
print("Model Metadata Saved")
print("Optimization Reports Saved")

print("\nTesting Dataset Remains Unused")

print("\n" + "=" * 60)
print("MODEL OPTIMIZATION COMPLETED SUCCESSFULLY")
print("=" * 60)