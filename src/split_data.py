import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "engineered_credit_data.csv"
OUTPUT_DIR = BASE_DIR / "data" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["DEFAULT"])
y = df["DEFAULT"]

groups = pd.util.hash_pandas_object(X, index=False)

print("=" * 60)
print("CREDITRISK AI - DATASET SPLITTING")
print("=" * 60)

outer_split = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

dev_idx, test_idx = next(
    outer_split.split(X, y, groups)
)

development_df = df.iloc[dev_idx]

X_dev = X.iloc[dev_idx]
y_dev = y.iloc[dev_idx]
groups_dev = groups.iloc[dev_idx]

inner_split = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    inner_split.split(X_dev, y_dev, groups_dev)
)

train_df = development_df.iloc[train_idx]
val_df = development_df.iloc[val_idx]
test_df = df.iloc[test_idx]

datasets = {
    "train": train_df,
    "validation": val_df,
    "test": test_df
}

membership = []

for name, dataset in datasets.items():

    dataset.to_csv(
        OUTPUT_DIR / f"{name}.csv",
        index=False
    )

    membership.append(pd.DataFrame({
        "row_index": dataset.index,
        "split": name
    }))

    print(f"\n{name.upper()} DATASET")
    print("Shape:", dataset.shape)
    print("Target Distribution:")
    print(dataset["DEFAULT"].value_counts())
    print("Default Rate:", round(dataset["DEFAULT"].mean() * 100, 2), "%")

train_groups = set(groups.loc[train_df.index])
val_groups = set(groups.loc[val_df.index])
test_groups = set(groups.loc[test_df.index])

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

assert len(train_df) + len(val_df) + len(test_df) == len(df)

pd.concat(membership, ignore_index=True).to_csv(
    OUTPUT_DIR / "split_membership.csv",
    index=False
)

print("\nData Leakage Check: PASSED")
print("All Records Preserved:", len(df))
print("Datasets Saved At:", OUTPUT_DIR)

print("\n" + "=" * 60)
print("DATASET SPLITTING COMPLETED SUCCESSFULLY")
print("=" * 60)