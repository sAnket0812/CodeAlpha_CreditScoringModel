import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_credit_data.csv"
REPORT_DIR = BASE_DIR / "reports" / "eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("CREDITRISK AI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset Shape:", df.shape)

# 1. Target Distribution

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="DEFAULT")
plt.title("Credit Default Distribution")
plt.xlabel("Default Status")
plt.ylabel("Number of Customers")
plt.xticks([0, 1], ["Non-Default", "Default"])
plt.tight_layout()
plt.savefig(REPORT_DIR / "target_distribution.png", dpi=300)
plt.close()

print("\n1. Target Distribution Graph Saved")

# 2. Credit Limit Distribution

plt.figure(figsize=(10, 6))
sns.histplot(data=df, x="LIMIT_BAL", bins=30, kde=True)
plt.title("Credit Limit Distribution")
plt.xlabel("Credit Limit (NT Dollars)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(REPORT_DIR / "credit_limit_distribution.png", dpi=300)
plt.close()

print("2. Credit Limit Distribution Graph Saved")

# 3. Credit Limit vs Default

plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x="DEFAULT", y="LIMIT_BAL")
plt.title("Credit Limit vs Default Status")
plt.xlabel("Default Status")
plt.ylabel("Credit Limit (NT Dollars)")
plt.xticks([0, 1], ["Non-Default", "Default"])
plt.tight_layout()
plt.savefig(REPORT_DIR / "credit_limit_vs_default.png", dpi=300)
plt.close()

print("3. Credit Limit Comparison Graph Saved")

# 4. Repayment Status vs Default Rate

repayment_summary = df.groupby("PAY_0")["DEFAULT"].agg(
    customers="size",
    default_rate="mean"
)

repayment_summary["default_rate"] *= 100

plt.figure(figsize=(10, 6))
repayment_summary["default_rate"].plot(kind="bar")
plt.title("Repayment Status vs Default Rate")
plt.xlabel("Recent Repayment Status")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(REPORT_DIR / "repayment_vs_default.png", dpi=300)
plt.close()

repayment_summary.to_csv(
    REPORT_DIR / "repayment_summary.csv"
)

print("4. Repayment Analysis Graph Saved")

# 5. Financial Feature Correlation

financial_df = df.drop(
    columns=["SEX", "EDUCATION", "MARRIAGE", "AGE"]
)

correlation = financial_df.corr()

plt.figure(figsize=(18, 14))
sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    annot_kws={"size": 8}
)

plt.title("Financial Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

print("5. Correlation Heatmap Saved")

# 6. Average Monthly Bills and Payments

bill_columns = [f"BILL_AMT{i}" for i in range(1, 7)]
payment_columns = [f"PAY_AMT{i}" for i in range(1, 7)]

average_bills = df[bill_columns].mean().to_numpy()
average_payments = df[payment_columns].mean().to_numpy()

months = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]

plt.figure(figsize=(10, 6))
plt.plot(months, average_bills, marker="o", label="Average Bill")
plt.plot(months, average_payments, marker="s", label="Average Payment")
plt.title("Monthly Bills and Payments")
plt.xlabel("Month")
plt.ylabel("Amount (NT Dollars)")
plt.legend()
plt.tight_layout()
plt.savefig(REPORT_DIR / "monthly_financial_analysis.png", dpi=300)
plt.close()

print("6. Monthly Financial Analysis Graph Saved")

# 7. Statistical Analysis

print("\nCredit Limit by Default Status:")
print(df.groupby("DEFAULT")["LIMIT_BAL"].agg(
    ["mean", "median", "min", "max"]
))

print("\nRepayment Status Analysis:")
print(repayment_summary)

print("\nFinancial Feature Correlation with Default:")
print(correlation["DEFAULT"].drop("DEFAULT").sort_values(
    ascending=False
))

df.describe().T.to_csv(
    REPORT_DIR / "statistical_summary.csv"
)

correlation.to_csv(
    REPORT_DIR / "correlation_matrix.csv"
)

print("\nStatistical Reports Saved")
print("Reports Location:", REPORT_DIR)

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)