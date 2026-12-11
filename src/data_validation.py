import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "credit_data.xls"

df = pd.read_excel(DATA_PATH, header=1, engine="calamine")
target = "default payment next month"

print("=" * 60)
print("CREDITRISK AI - DATA VALIDATION")
print("=" * 60)

print("\n1. Dataset Dimensions")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("\n2. Missing Values")
print(df.isnull().sum())
print("Total Missing Values:", df.isnull().sum().sum())

print("\n3. Duplicate Records")
print("Duplicate Rows:", df.duplicated().sum())
print("Duplicate Customer IDs:", df["ID"].duplicated().sum())

print("\n4. Data Types")
print(df.dtypes)

print("\n5. Statistical Summary")
print(df.describe().T)

print("\n6. Target Variable Distribution")
print(df[target].value_counts(dropna=False))

print("\n7. Target Distribution Percentage")
print(df[target].value_counts(normalize=True, dropna=False) * 100)

print("\n8. Unique Values in Categorical Columns")

categorical_columns = ["SEX", "EDUCATION", "MARRIAGE"]

for column in categorical_columns:
    print(column, ":", sorted(df[column].dropna().unique()))

print("\n9. Invalid Values")

print("Negative Credit Limits:",
      (df["LIMIT_BAL"] < 0).sum())

print("Age Below 18:",
      (df["AGE"] < 18).sum())

print("Invalid Target Values:",
      (~df[target].isin([0, 1])).sum())

print("\n" + "=" * 60)
print("DATA VALIDATION REPORT COMPLETED")
print("=" * 60)