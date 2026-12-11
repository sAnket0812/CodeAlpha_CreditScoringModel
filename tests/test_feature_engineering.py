import pandas as pd
import numpy as np
import pytest

from src.feature_engineering import create_features


@pytest.fixture
def sample_data():

    return pd.DataFrame([{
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
    }])


def test_feature_count(sample_data):

    result = create_features(sample_data)

    assert result.shape == (1, 27)


def test_average_bill(sample_data):

    result = create_features(sample_data)

    assert result["AVG_BILL_AMT"].iloc[0] == pytest.approx(
        72500
    )


def test_average_payment(sample_data):

    result = create_features(sample_data)

    assert result["AVG_PAY_AMT"].iloc[0] == pytest.approx(
        2000
    )


def test_recent_utilization(sample_data):

    result = create_features(sample_data)

    assert result["RECENT_UTILIZATION"].iloc[0] == pytest.approx(
        0.85
    )


def test_average_utilization(sample_data):

    result = create_features(sample_data)

    assert result["AVG_UTILIZATION"].iloc[0] == pytest.approx(
        0.725
    )


def test_delayed_months(sample_data):

    result = create_features(sample_data)

    assert result["DELAYED_MONTHS"].iloc[0] == 3


def test_maximum_delay(sample_data):

    result = create_features(sample_data)

    assert result["MAX_DELAY"].iloc[0] == 2


def test_bill_change_ratio(sample_data):

    result = create_features(sample_data)

    assert result["BILL_CHANGE_RATIO"].iloc[0] == pytest.approx(
        0.25
    )


def test_zero_payment_months(sample_data):

    sample_data.loc[0, "PAY_AMT1"] = 0
    sample_data.loc[0, "PAY_AMT2"] = 0

    result = create_features(sample_data)

    assert result["ZERO_PAYMENT_MONTHS"].iloc[0] == 2


def test_invalid_credit_limit(sample_data):

    sample_data.loc[0, "LIMIT_BAL"] = 0

    with pytest.raises(ValueError):
        create_features(sample_data)


def test_negative_bill_utilization(sample_data):

    sample_data.loc[0, "BILL_AMT1"] = -5000

    result = create_features(sample_data)

    assert result["RECENT_UTILIZATION"].iloc[0] == 0


def test_no_invalid_values(sample_data):

    result = create_features(sample_data)

    assert np.isfinite(result.to_numpy()).all()


def test_original_data_unchanged(sample_data):

    original = sample_data.copy()

    create_features(sample_data)

    pd.testing.assert_frame_equal(
        sample_data,
        original
    )