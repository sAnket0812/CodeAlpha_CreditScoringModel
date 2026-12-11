import pandas as pd
import numpy as np
import joblib
import json
import shap
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "splits"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "explainability"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CREDITRISK AI - EXPLAINABLE AI")
print("=" * 60)

# Load optimized model

model = joblib.load(
    MODEL_DIR / "optimized_model.joblib"
)

with open(
    MODEL_DIR / "model_metadata.json",
    "r"
) as file:
    metadata = json.load(file)

feature_names = metadata["input_features"]
threshold = metadata["threshold"]

print("\nModel:", metadata["model_name"])
print("Decision Threshold:", round(threshold, 4))

# Load validation data

df = pd.read_csv(DATA_DIR / "validation.csv")

X = df[feature_names]

X_sample = X.sample(
    n=min(1000, len(X)),
    random_state=42
).reset_index(drop=True)

print("\nExplanation Records:", len(X_sample))
print("Input Features:", X_sample.shape[1])

# Create SHAP explainer

print("\nInitializing SHAP Explainer")

explainer = shap.TreeExplainer(
    model,
    model_output="raw",
    feature_perturbation="tree_path_dependent"
)

shap_values = explainer(X_sample)

print("SHAP Values Calculated Successfully")

print("SHAP Values Shape:", shap_values.values.shape)

# Verify SHAP explanations

raw_predictions = model.predict(
    X_sample,
    output_margin=True
)

reconstructed_predictions = (
    shap_values.base_values
    + shap_values.values.sum(axis=1)
)

max_error = np.max(
    np.abs(
        raw_predictions
        - reconstructed_predictions
    )
)

print("\nMaximum Explanation Error:", float(max_error))

if not np.allclose(
    raw_predictions,
    reconstructed_predictions,
    rtol=1e-4,
    atol=1e-4
):
    raise ValueError("SHAP verification failed.")

print("SHAP Verification: PASSED")

# Global feature importance

importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": np.abs(
        shap_values.values
    ).mean(axis=0)
})

importance = importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

importance.to_csv(
    REPORT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\n" + "=" * 60)
print("TOP 10 MOST INFLUENTIAL FEATURES")
print("=" * 60)

print(
    importance.head(10)
    .round(6)
    .to_string(index=False)
)

# Global SHAP bar plot

shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.title("CreditRisk AI - Global Feature Importance")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

print("\n1. SHAP Feature Importance Plot Saved")

# SHAP beeswarm plot

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("CreditRisk AI - SHAP Summary")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

print("2. SHAP Summary Plot Saved")

# Select example predictions

scores = model.predict_proba(X_sample)[:, 1]

high_index = int(np.argmax(scores))
low_index = int(np.argmin(scores))

examples = {
    "high_score": high_index,
    "low_score": low_index
}

for name, index in examples.items():

    score = float(scores[index])

    prediction = int(score >= threshold)

    print("\nExample:", name)
    print("Model Score:", round(score, 4))
    print("Predicted Class:", prediction)

    # Individual prediction explanation

    shap.plots.waterfall(
        shap_values[index],
        max_display=12,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{name}_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    # Save individual feature contributions

    explanation_df = pd.DataFrame({
        "Feature": feature_names,
        "Feature_Value": X_sample.iloc[index].to_numpy(),
        "SHAP_Value": shap_values.values[index]
    })

    explanation_df["Absolute_Impact"] = (
        explanation_df["SHAP_Value"].abs()
    )

    explanation_df = explanation_df.sort_values(
        by="Absolute_Impact",
        ascending=False
    )

    explanation_df.to_csv(
        REPORT_DIR / f"{name}_explanation.csv",
        index=False
    )

    print("\nTop 5 Prediction Contributors:")

    print(
        explanation_df.head(5)
        .round(4)
        .to_string(index=False)
    )

# Generate feature dependence plot

top_feature = importance.iloc[0]["Feature"]

shap.plots.scatter(
    shap_values[:, top_feature],
    show=False
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "shap_dependence_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

print("\n3. SHAP Dependence Plot Saved")

# Save explanation metadata

explanation_metadata = {
    "model_name": metadata["model_name"],
    "explanation_method": "Tree SHAP",
    "dataset": "validation",
    "sample_size": len(X_sample),
    "input_features": len(feature_names),
    "most_influential_feature": top_feature,
    "maximum_explanation_error": float(max_error),
    "explanation_unit": "log_odds",
    "high_example_score": float(scores[high_index]),
    "low_example_score": float(scores[low_index])
}

with open(
    REPORT_DIR / "explanation_metadata.json",
    "w"
) as file:

    json.dump(
        explanation_metadata,
        file,
        indent=4
    )

print("\nAll Explainability Reports Saved")
print("Reports Location:", REPORT_DIR)

print("\n" + "=" * 60)
print("EXPLAINABLE AI COMPLETED SUCCESSFULLY")
print("=" * 60)