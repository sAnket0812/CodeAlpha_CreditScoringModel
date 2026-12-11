import pandas as pd
import numpy as np
import pytest

from src import feature_engineering as fe
from src import prediction_engine as pe


@pytest.fixture
def customer():

    return {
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


@pytest.fixture(scope="module")
def predictor():

    return pe.CreditRiskPredictor()


def test_feature_engineering_main(
    customer, tmp_path, monkeypatch, capsys
):

    input_path = tmp_path / "cleaned_data.csv"
    output_path = tmp_path / "engineered_data.csv"

    data = pd.DataFrame([
        {**customer, "DEFAULT": 1}
    ])

    data.to_csv(input_path, index=False)

    monkeypatch.setattr(fe, "DATA_PATH", input_path)

    monkeypatch.setattr(fe, "OUTPUT_PATH", output_path)

    fe.main()

    assert output_path.exists()

    result = pd.read_csv(output_path)

    assert result.shape == (1, 28)

    assert result["DEFAULT"].iloc[0] == 1

    output = capsys.readouterr().out

    assert (
        "FEATURE ENGINEERING COMPLETED SUCCESSFULLY"
        in output
    )


def test_feature_engineering_invalid_target(
    customer, tmp_path, monkeypatch
):

    input_path = tmp_path / "invalid_target.csv"
    output_path = tmp_path / "output.csv"

    data = pd.DataFrame([
        {**customer, "DEFAULT": 5}
    ])

    data.to_csv(input_path, index=False)

    monkeypatch.setattr(fe, "DATA_PATH", input_path)

    monkeypatch.setattr(fe, "OUTPUT_PATH", output_path)

    with pytest.raises(ValueError):
        fe.main()

    assert not output_path.exists()


def test_feature_engineering_missing_values(
    customer, tmp_path, monkeypatch
):

    input_path = tmp_path / "missing_data.csv"
    output_path = tmp_path / "output.csv"

    customer["BILL_AMT1"] = np.nan

    data = pd.DataFrame([
        {**customer, "DEFAULT": 0}
    ])

    data.to_csv(input_path, index=False)

    monkeypatch.setattr(fe, "DATA_PATH", input_path)

    monkeypatch.setattr(fe, "OUTPUT_PATH", output_path)

    with pytest.raises(ValueError):
        fe.main()

    assert not output_path.exists()


def test_prediction_engine_main(capsys):

    pe.main()

    output = capsys.readouterr().out

    assert "PREDICTION RESULT" in output

    assert (
        "PREDICTION ENGINE EXECUTED SUCCESSFULLY"
        in output
    )


def test_invalid_engineered_features(
    predictor, customer, monkeypatch
):

    original_function = pe.create_features

    def invalid_features(data):

        result = original_function(data)

        result["AVG_BILL_AMT"] = np.inf

        return result

    monkeypatch.setattr(
        pe,
        "create_features",
        invalid_features
    )

    with pytest.raises(
        ValueError,
        match="Invalid engineered features"
    ):
        predictor.prepare_features(customer)


def test_complete_prediction_pipeline(
    predictor, customer
):

    result = predictor.predict(customer)

    assert result["model"] == predictor.metadata["model_name"]

    assert result["input_features"] == 27

    assert result["explanation_unit"] == "log_odds"

    assert len(result["top_contributors"]) == 5

    assert result["predicted_class"] == 1

    assert result["default_model_score"] == pytest.approx(
        0.8879,
        abs=0.001
    )


def test_low_risk_synthetic_profile(
    predictor, customer
):

    customer["LIMIT_BAL"] = 300000

    for column in fe.REPAYMENT_COLUMNS:
        customer[column] = 0

    for column in fe.BILL_COLUMNS:
        customer[column] = 20000

    for column in fe.PAYMENT_COLUMNS:
        customer[column] = 20000

    result = predictor.predict(customer)

    assert 0 <= result["default_model_score"] <= 1

    assert result["predicted_class"] == int(
        result["default_model_score"]
        >= predictor.threshold
    )

    assert len(result["top_contributors"]) == 5