import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "splits" / "validation.csv"

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports" / "evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X_val = df.drop(columns=["DEFAULT"])
y_val = df["DEFAULT"]

sns.set_theme(style="whitegrid")

model_files = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib"
}

results = []
roc_results = {}
pr_results = {}

print("=" * 60)
print("CREDITRISK AI - MODEL EVALUATION")
print("=" * 60)

print("\nValidation Records:", len(X_val))

for name, filename in model_files.items():

    print("\n" + "-" * 60)
    print("Evaluating:", name)

    model = joblib.load(MODEL_DIR / filename)

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]

    cm = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(cm)

    print("\nTrue Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    print("\nClassification Report:")

    print(classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Non-Default", "Default"],
        zero_division=0
    ))

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Default", "Default"],
        yticklabels=["Non-Default", "Default"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    safe_name = name.lower().replace(" ", "_")

    plt.savefig(
        REPORT_DIR / f"{safe_name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    fpr, tpr, _ = roc_curve(y_val, probabilities)

    auc = roc_auc_score(y_val, probabilities)

    roc_results[name] = (fpr, tpr, auc)

    precision, recall, _ = precision_recall_curve(
        y_val, probabilities
    )

    ap = average_precision_score(
        y_val, probabilities
    )

    pr_results[name] = (precision, recall, ap)

    specificity = tn / (tn + fp)

    false_negative_rate = fn / (fn + tp)

    results.append({
        "Model": name,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp,
        "Specificity": specificity,
        "False Negative Rate": false_negative_rate,
        "ROC AUC": auc,
        "Average Precision": ap
    })

    report = classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Non-Default", "Default"],
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        REPORT_DIR / f"{safe_name}_classification_report.csv"
    )

    print("ROC AUC:", round(auc, 4))
    print("Average Precision:", round(ap, 4))

# ROC Curve Comparison

plt.figure(figsize=(10, 7))

for name, values in roc_results.items():

    fpr, tpr, auc = values

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC = {auc:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.title("ROC Curve - Model Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "roc_curve_comparison.png",
    dpi=300
)

plt.close()

print("\nROC Curve Comparison Saved")

# Precision-Recall Curve Comparison

plt.figure(figsize=(10, 7))

for name, values in pr_results.items():

    precision, recall, ap = values

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{name} (AP = {ap:.4f})"
    )

plt.axhline(
    y=y_val.mean(),
    linestyle="--",
    color="gray",
    label="No-Skill Baseline"
)

plt.title("Precision-Recall Curve Comparison")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "precision_recall_comparison.png",
    dpi=300
)

plt.close()

print("Precision-Recall Comparison Saved")

# Model Performance Comparison

comparison = pd.read_csv(
    BASE_DIR / "reports" / "training" / "model_comparison.csv"
)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC"
]

comparison.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(13, 7)
)

plt.title("Machine Learning Model Performance")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "model_performance_comparison.png",
    dpi=300
)

plt.close()

print("Model Performance Comparison Saved")

# Save Evaluation Results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC AUC",
    ascending=False
)

results_df.to_csv(
    REPORT_DIR / "evaluation_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("MODEL EVALUATION SUMMARY")
print("=" * 60)

print(results_df.round(4).to_string(index=False))

print("\nReports Saved At:", REPORT_DIR)

print("Testing Dataset Remains Unused")

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 60)