import pytest
import numpy as np

from src.prediction_engine import CreditRiskPredictor


@pytest.fixture(scope="module")
def predictor():

    return CreditRiskPredictor()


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


def test_model_loading(predictor):

    assert predictor.model is not None


def test_threshold(predictor):

    assert 0 < predictor.threshold < 1


def test_prepared_features(predictor, customer):

    features = predictor.prepare_features(customer)

    assert features.shape == (1, 27)


def test_feature_order(predictor, customer):

    features = predictor.prepare_features(customer)

    assert features.columns.tolist() == predictor.feature_names


def test_prediction_class(predictor, customer):

    result = predictor.predict(customer)

    assert result["predicted_class"] in [0, 1]


def test_model_score_range(predictor, customer):

    result = predictor.predict(customer)

    assert 0 <= result["default_model_score"] <= 1


def test_threshold_classification(predictor, customer):

    result = predictor.predict(customer)

    expected = int(
        result["default_model_score"] >= predictor.threshold
    )

    assert result["predicted_class"] == expected


def test_prediction_consistency(predictor, customer):

    first = predictor.predict(customer)
    second = predictor.predict(customer)

    assert first["default_model_score"] == pytest.approx(
        second["default_model_score"]
    )

    assert first["predicted_class"] == second["predicted_class"]


def test_reference_prediction(predictor, customer):

    result = predictor.predict(customer)

    assert result["predicted_class"] == 1

    assert result["default_model_score"] == pytest.approx(
        0.8879,
        abs=0.001
    )


def test_shap_explanation(predictor, customer):

    result = predictor.predict(customer)

    assert len(result["top_contributors"]) == 5


def test_shap_values_finite(predictor, customer):

    result = predictor.predict(customer)

    for item in result["top_contributors"]:

        assert np.isfinite(item["SHAP_Value"])


def test_missing_feature(predictor, customer):

    del customer["LIMIT_BAL"]

    with pytest.raises(ValueError):
        predictor.predict(customer)


def test_negative_credit_limit(predictor, customer):

    customer["LIMIT_BAL"] = -10000

    with pytest.raises(ValueError):
        predictor.predict(customer)


def test_negative_payment(predictor, customer):

    customer["PAY_AMT1"] = -1000

    with pytest.raises(ValueError):
        predictor.predict(customer)


def test_invalid_repayment_status(predictor, customer):

    customer["PAY_0"] = 20

    with pytest.raises(ValueError):
        predictor.predict(customer)


def test_fractional_repayment_status(predictor, customer):

    customer["PAY_0"] = 1.5

    with pytest.raises(ValueError):
        predictor.predict(customer)


def test_non_numeric_input(predictor, customer):

    customer["LIMIT_BAL"] = "invalid"

    with pytest.raises(ValueError):
        predictor.predict(customer)


def test_missing_numeric_value(predictor, customer):

    customer["LIMIT_BAL"] = np.nan

    with pytest.raises(ValueError):
        predictor.predict(customer)


def test_infinite_value(predictor, customer):

    customer["LIMIT_BAL"] = np.inf

    with pytest.raises(ValueError):
        predictor.predict(customer)


def test_probability_disclaimer(predictor, customer):

    result = predictor.predict(customer)

    assert result["probability_calibrated"] is False