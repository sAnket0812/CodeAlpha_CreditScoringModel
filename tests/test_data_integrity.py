import pandas as pd
import numpy as np
import json
import pytest

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
SPLIT_DIR = DATA_DIR / "splits"
MODEL_DIR = BASE_DIR / "models"


@pytest.fixture(scope="module")
def datasets():

    return {
        "train": pd.read_csv(SPLIT_DIR / "train.csv"),
        "validation": pd.read_csv(
            SPLIT_DIR / "validation.csv"
        ),
        "test": pd.read_csv(SPLIT_DIR / "test.csv")
    }


def test_total_records(datasets):

    total = sum(
        len(df) for df in datasets.values()
    )

    assert total == 30000


def test_dataset_columns(datasets):

    for df in datasets.values():

        assert df.shape[1] == 28


def test_missing_values(datasets):

    for df in datasets.values():

        assert df.isnull().sum().sum() == 0


def test_valid_target_values(datasets):

    for df in datasets.values():

        assert df["DEFAULT"].isin([0, 1]).all()


def test_finite_values(datasets):

    for df in datasets.values():

        assert np.isfinite(df.to_numpy()).all()


def test_demographic_features_excluded(datasets):

    excluded = {
        "ID",
        "SEX",
        "AGE",
        "EDUCATION",
        "MARRIAGE"
    }

    for df in datasets.values():

        assert excluded.isdisjoint(df.columns)


def test_no_identical_inputs_across_splits(datasets):

    groups = {}

    for name, df in datasets.items():

        X = df.drop(columns=["DEFAULT"])

        groups[name] = set(
            pd.util.hash_pandas_object(
                X, index=False
            )
        )

    assert groups["train"].isdisjoint(
        groups["validation"]
    )

    assert groups["train"].isdisjoint(
        groups["test"]
    )

    assert groups["validation"].isdisjoint(
        groups["test"]
    )


def test_split_membership():

    membership = pd.read_csv(
        SPLIT_DIR / "split_membership.csv"
    )

    assert len(membership) == 30000

    assert membership["row_index"].is_unique

    assert set(membership["row_index"]) == set(
        range(30000)
    )

    assert set(membership["split"]) == {
        "train",
        "validation",
        "test"
    }


def test_class_distribution(datasets):

    for df in datasets.values():

        default_rate = df["DEFAULT"].mean()

        assert 0.20 <= default_rate <= 0.24


def test_model_metadata():

    with open(
        MODEL_DIR / "model_metadata.json",
        "r"
    ) as file:

        metadata = json.load(file)

    assert metadata["test_evaluated"] is True

    assert len(metadata["input_features"]) == 27

    assert "test_metrics" in metadata


def test_model_files_exist():

    required_files = [
        "logistic_regression.joblib",
        "decision_tree.joblib",
        "random_forest.joblib",
        "xgboost.joblib",
        "optimized_model.joblib",
        "model_metadata.json"
    ]

    for filename in required_files:

        assert (MODEL_DIR / filename).exists()


def test_final_test_metrics():

    with open(
        MODEL_DIR / "model_metadata.json",
        "r"
    ) as file:

        metadata = json.load(file)

    metrics = metadata["test_metrics"]

    total = (
        metrics["True Positives"]
        + metrics["True Negatives"]
        + metrics["False Positives"]
        + metrics["False Negatives"]
    )

    assert total == 6006

    expected_accuracy = (
        metrics["True Positives"]
        + metrics["True Negatives"]
    ) / total

    assert metrics["Accuracy"] == pytest.approx(
        expected_accuracy
    )