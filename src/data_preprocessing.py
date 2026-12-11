import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "credit_data.xls"
OUTPUT_PATH = BASE_DIR / "data" / "cleaned_credit_data.csv"

df = pd.read_excel(DATA_PATH, header=1, engine="calamine")

print("=" * 60)
print("CREDITRISK AI - DATA PREPROCESSING")
print("=" * 60)

print("\nOriginal Dataset Shape:", df.shape)

df = df.rename(columns={
    "default payment next month": "DEFAULT"
})

print("\n1. Target Column Renamed Successfully")

df = df.drop(columns=["ID"])

print("\n2. Customer ID Removed")

education_unknown = df["EDUCATION"].isin([0, 5, 6]).sum()

df["EDUCATION"] = df["EDUCATION"].replace({
    5: 0,
    6: 0
})

print("\n3. Education Categories Standardized")
print("Unknown Education Records:", education_unknown)
print(df["EDUCATION"].value_counts().sort_index())

print("\n4. Marriage Category Verification")
print("Unknown Marriage Records:", (df["MARRIAGE"] == 0).sum())
print(df["MARRIAGE"].value_counts().sort_index())

print("\n5. Missing Values Verification")
print("Total Missing Values:", df.isnull().sum().sum())

print("\n6. Duplicate Feature Records")
print("Repeated Rows After ID Removal:", df.duplicated().sum())

print("\n7. Target Distribution")
print(df["DEFAULT"].value_counts())

if df.isnull().any().any():
    raise ValueError("Dataset contains missing values.")

if not df["DEFAULT"].isin([0, 1]).all():
    raise ValueError("Dataset contains invalid target values.")

print("\n8. Saving Cleaned Dataset")

df.to_csv(OUTPUT_PATH, index=False)

print("Dataset Saved At:", OUTPUT_PATH)
print("Final Dataset Shape:", df.shape)

print("\n" + "=" * 60)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)