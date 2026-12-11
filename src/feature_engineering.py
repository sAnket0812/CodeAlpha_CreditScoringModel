import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_credit_data.csv"
OUTPUT_PATH = BASE_DIR / "data" / "engineered_credit_data.csv"

BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]

PAYMENT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]

REPAYMENT_COLUMNS = [
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]

FINANCIAL_COLUMNS = (
    ["LIMIT_BAL"]
    + REPAYMENT_COLUMNS
    + BILL_COLUMNS
    + PAYMENT_COLUMNS
)


def create_features(data):

    df = data[FINANCIAL_COLUMNS].copy()

    if (df["LIMIT_BAL"] <= 0).any():
        raise ValueError("Credit limit must be positive.")

    df["AVG_BILL_AMT"] = df[BILL_COLUMNS].mean(axis=1)

    df["AVG_PAY_AMT"] = df[PAYMENT_COLUMNS].mean(axis=1)

    df["RECENT_UTILIZATION"] = (
        df["BILL_AMT1"].clip(lower=0)
        / df["LIMIT_BAL"]
    )

    df["AVG_UTILIZATION"] = (
        df[BILL_COLUMNS].clip(lower=0).mean(axis=1)
        / df["LIMIT_BAL"]
    )

    df["DELAYED_MONTHS"] = (
        df[REPAYMENT_COLUMNS] > 0
    ).sum(axis=1)

    df["MAX_DELAY"] = (
        df[REPAYMENT_COLUMNS].max(axis=1).clip(lower=0)
    )

    df["ZERO_PAYMENT_MONTHS"] = (
        df[PAYMENT_COLUMNS] == 0
    ).sum(axis=1)

    df["BILL_CHANGE_RATIO"] = (
        (df["BILL_AMT1"] - df["BILL_AMT6"])
        / df["LIMIT_BAL"]
    )

    return df


def main():

    print("=" * 60)
    print("CREDITRISK AI - FEATURE ENGINEERING")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)

    print("\nOriginal Dataset Shape:", df.shape)

    engineered_df = create_features(df)

    engineered_df["DEFAULT"] = df["DEFAULT"]

    new_features = [
        "AVG_BILL_AMT",
        "AVG_PAY_AMT",
        "RECENT_UTILIZATION",
        "AVG_UTILIZATION",
        "DELAYED_MONTHS",
        "MAX_DELAY",
        "ZERO_PAYMENT_MONTHS",
        "BILL_CHANGE_RATIO"
    ]

    print("\n1. Original Financial Features:", len(FINANCIAL_COLUMNS))

    print("\n2. Newly Created Features:")

    for feature in new_features:
        print("-", feature)

    print("\n3. Demographic Features Excluded")
    print("SEX, EDUCATION, MARRIAGE, AGE")

    print("\n4. New Feature Preview:")
    print(engineered_df[new_features].head().to_string())

    print("\n5. Statistical Summary:")
    print(engineered_df[new_features].describe().T)

    print("\n6. Data Quality Verification")

    print(
        "Missing Values:",
        engineered_df.isnull().sum().sum()
    )

    print(
        "Infinite Values:",
        np.isinf(engineered_df.to_numpy()).sum()
    )

    if not np.isfinite(engineered_df.to_numpy()).all():
        raise ValueError("Invalid numerical values detected.")

    if not engineered_df["DEFAULT"].isin([0, 1]).all():
        raise ValueError("Invalid target values detected.")

    engineered_df.to_csv(OUTPUT_PATH, index=False)

    print("\n7. Final Dataset Shape:", engineered_df.shape)

    print(
        "Total Input Features:",
        engineered_df.shape[1] - 1
    )

    print("Total Target Variables: 1")

    print("\nDataset Saved At:", OUTPUT_PATH)

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()