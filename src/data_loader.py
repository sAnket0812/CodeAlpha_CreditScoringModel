import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "credit_data.xls"

df = pd.read_excel(DATA_PATH, header=1, engine="calamine")
print("Dataset loaded successfully!")

print("Dataset Shape:", df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()