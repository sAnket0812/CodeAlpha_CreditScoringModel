import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "splits"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "final_testing"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CREDITRISK AI - FINAL MODEL TESTING")
print("=" * 60)

# Load model and metadata

model = joblib.load(
    MODEL_DIR / "optimized_model.joblib"
)

with open(
    MODEL_DIR / "model_metadata.json",
    "r"
) as file:
    metadata = json.load(file)

threshold = metadata["threshold"]
feature_names = metadata["input_features"]

print("\nSelected Model:", metadata["model_name"])
print("Decision Threshold:", round(threshold, 4))

# Load test dataset

test_df = pd.read_csv(DATA_DIR / "test.csv")

X_test = test_df.drop(columns=["DEFAULT"])
X_test = X_test[feature_names]

y_test = test_df["DEFAULT"]

print("\nTesting Records:", len(X_test))
print("Input Features:", X_test.shape[1])

print("\nTest Target Distribution:")
print(y_test.value_counts())

# Generate predictions

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

# Confusion matrix

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

# Calculate final metrics

metrics = {
    "Accuracy": float(
        accuracy_score(y_test, predictions)
    ),
    "Precision": float(
        precision_score(
            y_test, predictions, zero_division=0
        )
    ),
    "Recall": float(
        recall_score(
            y_test, predictions, zero_division=0
        )
    ),
    "F1 Score": float(
        f1_score(
            y_test, predictions, zero_division=0
        )
    ),
    "ROC AUC": float(
        roc_auc_score(y_test, probabilities)
    ),
    "Average Precision": float(
        average_precision_score(y_test, probabilities)
    ),
    "Specificity": float(tn / (tn + fp)),
    "False Negative Rate": float(fn / (fn + tp)),
    "True Positives": int(tp),
    "True Negatives": int(tn),
    "False Positives": int(fp),
    "False Negatives": int(fn)
}

print("\n" + "=" * 60)
print("FINAL TEST PERFORMANCE")
print("=" * 60)

for name, value in metrics.items():

    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Non-Default", "Default"],
    zero_division=0
))

# Save confusion matrix graph

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Non-Default", "Default"],
    yticklabels=["Non-Default", "Default"]
)

plt.title("Final Model - Test Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "final_confusion_matrix.png",
    dpi=300
)

plt.close()

# Generate ROC curve

fpr, tpr, _ = roc_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"ROC AUC = {metrics['ROC AUC']:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.title("Final Model - Test ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "final_roc_curve.png",
    dpi=300
)

plt.close()

# Generate precision-recall curve

precision, recall, _ = precision_recall_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    linewidth=2,
    label=f"AP = {metrics['Average Precision']:.4f}"
)

plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    color="gray",
    label="No-Skill Baseline"
)

plt.title("Final Model - Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "final_precision_recall_curve.png",
    dpi=300
)

plt.close()

# Compare validation and testing performance

validation_metrics = metadata["validation_metrics"]

comparison_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC",
    "Average Precision"
]

comparison = pd.DataFrame({
    "Metric": comparison_metrics,
    "Validation": [
        validation_metrics[m]
        for m in comparison_metrics
    ],
    "Testing": [
        metrics[m]
        for m in comparison_metrics
    ]
})

comparison["Difference"] = (
    comparison["Testing"]
    - comparison["Validation"]
)

print("\n" + "=" * 60)
print("VALIDATION VS TESTING PERFORMANCE")
print("=" * 60)

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    REPORT_DIR / "validation_test_comparison.csv",
    index=False
)

comparison.set_index("Metric")[
    ["Validation", "Testing"]
].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Validation vs Testing Performance")
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "validation_test_comparison.png",
    dpi=300
)

plt.close()

# Save classification report

report = classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Non-Default", "Default"],
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).T.to_csv(
    REPORT_DIR / "final_classification_report.csv"
)

# Save test predictions

prediction_results = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": predictions,
    "Default_Model_Score": probabilities
})

prediction_results.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

# Save final test metrics

with open(
    REPORT_DIR / "final_test_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# Update model metadata

metadata["test_evaluated"] = True
metadata["test_metrics"] = metrics

with open(
    MODEL_DIR / "model_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\nFinal Test Reports Saved")
print("Model Metadata Updated")
print("Reports Location:", REPORT_DIR)

print("\n" + "=" * 60)
print("FINAL MODEL TESTING COMPLETED SUCCESSFULLY")
print("=" * 60)