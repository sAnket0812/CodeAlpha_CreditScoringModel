import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import confusion_matrix

from src.feature_engineering import create_features

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "fairness"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CREDITRISK AI - DEMOGRAPHIC FAIRNESS ANALYSIS")
print("=" * 60)

# Load datasets

cleaned_df = pd.read_csv(
    DATA_DIR / "cleaned_credit_data.csv"
)

test_df = pd.read_csv(
    DATA_DIR / "splits" / "test.csv"
)

membership = pd.read_csv(
    DATA_DIR / "splits" / "split_membership.csv"
)

# Recover demographic information for test records

test_indices = membership.loc[
    membership["split"] == "test",
    "row_index"
].to_numpy()

audit_df = cleaned_df.iloc[
    test_indices
].reset_index(drop=True).copy()

# Load trained model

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

X_test = test_df[feature_names]

# Verify record alignment

reconstructed = create_features(
    audit_df
)[feature_names]

np.testing.assert_allclose(
    reconstructed.to_numpy(),
    X_test.to_numpy(),
    rtol=1e-8,
    atol=1e-8
)

assert np.array_equal(
    audit_df["DEFAULT"].to_numpy(),
    test_df["DEFAULT"].to_numpy()
)

print("\nDataset Alignment: PASSED")
print("Testing Records:", len(audit_df))
print("Model:", metadata["model_name"])
print("Threshold:", round(threshold, 4))

# Generate predictions

scores = model.predict_proba(X_test)[:, 1]

audit_df["PREDICTED"] = (
    scores >= threshold
).astype(int)

audit_df["MODEL_SCORE"] = scores

# Create readable demographic categories

audit_df["Gender"] = audit_df["SEX"].map({
    1: "Male",
    2: "Female"
}).fillna("Unknown")

audit_df["Education"] = audit_df["EDUCATION"].map({
    0: "Unknown",
    1: "Graduate School",
    2: "University",
    3: "High School",
    4: "Others"
}).fillna("Unknown")

audit_df["Marital_Status"] = audit_df["MARRIAGE"].map({
    0: "Unknown",
    1: "Married",
    2: "Single",
    3: "Others"
}).fillna("Unknown")

audit_df["Age_Group"] = pd.cut(
    audit_df["AGE"],
    bins=[0, 29, 39, 49, 59, np.inf],
    labels=["Under 30", "30-39", "40-49", "50-59", "60+"]
)

# Safe division

def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


# Calculate group performance

def calculate_group_metrics(group_name, group):

    y_true = group["DEFAULT"]
    y_pred = group["PREDICTED"]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    sample_size = len(group)

    sufficient_support = (
        sample_size >= 30
        and tp + fn >= 20
        and tn + fp >= 20
    )

    return {
        "Group": str(group_name),
        "Records": sample_size,
        "Actual_Defaults": int(tp + fn),
        "Actual_Non_Defaults": int(tn + fp),
        "Actual_Default_Rate": y_true.mean(),
        "Predicted_Default_Rate": y_pred.mean(),
        "Accuracy": safe_divide(
            tp + tn, sample_size
        ),
        "Precision": safe_divide(
            tp, tp + fp
        ),
        "Recall": safe_divide(
            tp, tp + fn
        ),
        "False_Positive_Rate": safe_divide(
            fp, fp + tn
        ),
        "False_Negative_Rate": safe_divide(
            fn, fn + tp
        ),
        "Sufficient_Support": sufficient_support
    }


demographics = [
    "Gender",
    "Age_Group",
    "Education",
    "Marital_Status"
]

all_results = []
fairness_summary = []

for attribute in demographics:

    print("\n" + "=" * 60)
    print("FAIRNESS ANALYSIS:", attribute.upper())
    print("=" * 60)

    results = []

    for name, group in audit_df.groupby(
        attribute,
        observed=True,
        dropna=False
    ):

        group_metrics = calculate_group_metrics(
            name, group
        )

        results.append(group_metrics)

    result_df = pd.DataFrame(results)

    result_df.insert(
        0,
        "Attribute",
        attribute
    )

    all_results.append(result_df)

    print(result_df.round(4).to_string(index=False))

    supported = result_df[
        result_df["Sufficient_Support"]
    ].copy()

    # Calculate differences across supported groups

    if len(supported) >= 2:

        parity_difference = (
            supported["Predicted_Default_Rate"].max()
            - supported["Predicted_Default_Rate"].min()
        )

        opportunity_difference = (
            supported["Recall"].max()
            - supported["Recall"].min()
        )

        fpr_difference = (
            supported["False_Positive_Rate"].max()
            - supported["False_Positive_Rate"].min()
        )

    else:

        parity_difference = np.nan
        opportunity_difference = np.nan
        fpr_difference = np.nan

    fairness_summary.append({
        "Attribute": attribute,
        "Supported_Groups": len(supported),
        "Demographic_Parity_Difference": parity_difference,
        "Equal_Opportunity_Difference": opportunity_difference,
        "False_Positive_Rate_Difference": fpr_difference
    })

    print("\nDemographic Parity Difference:",
          round(parity_difference, 4))

    print("Equal Opportunity Difference:",
          round(opportunity_difference, 4))

    print("False Positive Rate Difference:",
          round(fpr_difference, 4))

    # Generate comparison graph

    plot_columns = [
        "Actual_Default_Rate",
        "Predicted_Default_Rate",
        "Recall",
        "False_Positive_Rate"
    ]

    if not supported.empty:

        ax = supported.set_index("Group")[
            plot_columns
        ].plot(
            kind="bar",
            figsize=(12, 6)
        )

        ax.set_title(
            f"Fairness Analysis - {attribute}"
        )

        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Demographic Group")

        plt.xticks(rotation=15)
        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"{attribute.lower()}_comparison.png",
            dpi=300
        )

        plt.close()

# Save aggregate reports

complete_results = pd.concat(
    all_results,
    ignore_index=True
)

complete_results.to_csv(
    REPORT_DIR / "demographic_group_metrics.csv",
    index=False
)

summary_df = pd.DataFrame(fairness_summary)

summary_df.to_csv(
    REPORT_DIR / "fairness_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("OVERALL FAIRNESS SUMMARY")
print("=" * 60)

print(summary_df.round(4).to_string(index=False))

print("\nSmall groups are excluded from gap comparisons.")
print("Observed differences do not prove discrimination.")
print("Excluding demographics does not guarantee fairness.")
print("Model and threshold remain unchanged.")

print("\nReports Location:", REPORT_DIR)

print("\n" + "=" * 60)
print("FAIRNESS ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)