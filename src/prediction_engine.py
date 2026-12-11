import pandas as pd
import numpy as np
import joblib
import json
import shap

from pathlib import Path

from src.feature_engineering import (
    create_features,
    FINANCIAL_COLUMNS,
    BILL_COLUMNS,
    PAYMENT_COLUMNS,
    REPAYMENT_COLUMNS
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"


class CreditRiskPredictor:

    def __init__(self):

        self.model = joblib.load(
            MODEL_DIR / "optimized_model.joblib"
        )

        with open(
            MODEL_DIR / "model_metadata.json",
            "r"
        ) as file:
            self.metadata = json.load(file)

        self.threshold = self.metadata["threshold"]

        self.feature_names = self.metadata["input_features"]

        self.explainer = shap.TreeExplainer(
            self.model,
            model_output="raw",
            feature_perturbation="tree_path_dependent"
        )

    def validate_input(self, customer_data):

        missing_features = [
            feature for feature in FINANCIAL_COLUMNS
            if feature not in customer_data
        ]

        if missing_features:
            raise ValueError(
                f"Missing features: {missing_features}"
            )

        try:
            df = pd.DataFrame(
                [customer_data]
            )[FINANCIAL_COLUMNS].astype(float)

        except (ValueError, TypeError):
            raise ValueError(
                "All financial inputs must be numeric."
            )

        if not np.isfinite(df.to_numpy()).all():
            raise ValueError(
                "Missing or infinite values detected."
            )

        if df["LIMIT_BAL"].iloc[0] <= 0:
            raise ValueError(
                "Credit limit must be greater than zero."
            )

        if (df[PAYMENT_COLUMNS] < 0).any().any():
            raise ValueError(
                "Payment amounts cannot be negative."
            )

        valid_status = list(range(-2, 9))

        if not df[REPAYMENT_COLUMNS].isin(
            valid_status
        ).all().all():
            raise ValueError(
                "Repayment status must be an integer "
                "between -2 and 8."
            )

        return df

    def prepare_features(self, customer_data):

        validated_data = self.validate_input(
            customer_data
        )

        engineered_data = create_features(
            validated_data
        )

        engineered_data = engineered_data[
            self.feature_names
        ]

        if not np.isfinite(
            engineered_data.to_numpy()
        ).all():
            raise ValueError(
                "Invalid engineered features detected."
            )

        return engineered_data

    def explain_prediction(self, features):

        shap_values = self.explainer(features)

        explanation = pd.DataFrame({
            "Feature": self.feature_names,
            "Feature_Value": features.iloc[0].to_numpy(),
            "SHAP_Value": shap_values.values[0]
        })

        explanation["Absolute_Impact"] = (
            explanation["SHAP_Value"].abs()
        )

        explanation["Effect"] = np.select(
            [
                explanation["SHAP_Value"] > 0,
                explanation["SHAP_Value"] < 0
            ],
            [
                "Increases default score",
                "Decreases default score"
            ],
            default="No impact"
        )

        explanation = explanation.sort_values(
            by="Absolute_Impact",
            ascending=False
        )

        return explanation.head(5).reset_index(
            drop=True
        )

    def predict(self, customer_data):

        features = self.prepare_features(
            customer_data
        )

        score = float(
            self.model.predict_proba(features)[0, 1]
        )

        predicted_class = int(
            score >= self.threshold
        )

        prediction_label = (
            "Default"
            if predicted_class == 1
            else "Non-Default"
        )

        explanation = self.explain_prediction(
            features
        )

        result = {
            "model": self.metadata["model_name"],
            "predicted_class": predicted_class,
            "prediction": prediction_label,
            "default_model_score": score,
            "decision_threshold": self.threshold,
            "probability_calibrated": False,
            "explanation_unit": "log_odds",
            "input_features": len(self.feature_names),
            "top_contributors": explanation.to_dict(
                orient="records"
            )
        }

        return result


def main():

    print("=" * 60)
    print("CREDITRISK AI - PREDICTION ENGINE")
    print("=" * 60)

    predictor = CreditRiskPredictor()

    customer = {
        "LIMIT_BAL": 100000,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": 1,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 85000,
        "BILL_AMT2": 80000,
        "BILL_AMT3": 75000,
        "BILL_AMT4": 70000,
        "BILL_AMT5": 65000,
        "BILL_AMT6": 60000,
        "PAY_AMT1": 1000,
        "PAY_AMT2": 1500,
        "PAY_AMT3": 2000,
        "PAY_AMT4": 2000,
        "PAY_AMT5": 2500,
        "PAY_AMT6": 3000
    }

    print("\nSynthetic Customer Financial Input:")

    print(
        pd.DataFrame([customer]).T.to_string(
            header=False
        )
    )

    result = predictor.predict(customer)

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)

    print("\nModel:", result["model"])

    print("Prediction:", result["prediction"])

    print("Predicted Class:", result["predicted_class"])

    print(
        "Default Model Score:",
        round(result["default_model_score"], 4)
    )

    print(
        "Decision Threshold:",
        round(result["decision_threshold"], 4)
    )

    print("Input Features:", result["input_features"])

    print("\nTop 5 Prediction Contributors:")

    explanation = pd.DataFrame(
        result["top_contributors"]
    )

    print(
        explanation.round(4).to_string(index=False)
    )

    print("\nNote: Model scores are not calibrated probabilities.")

    print("Educational demonstration only.")

    print("\n" + "=" * 60)
    print("PREDICTION ENGINE EXECUTED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()