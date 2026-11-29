import numpy as np
import pandas as pd

from iv_forecasting.features import create_features
from iv_forecasting.evaluate import rmse
from iv_forecasting.train import build_model


def test_create_features_is_sorted_and_has_past_target_features():
    frame = pd.DataFrame({
        "timestamp": [3, 1, 2],
        "bid_price1": [99.0, 97.0, 98.0],
        "ask_price1": [101.0, 99.0, 100.0],
        "bid_volume1": [10.0, 10.0, 10.0],
        "ask_volume1": [8.0, 12.0, 10.0],
        "label": [0.3, 0.1, 0.2],
    })

    result = create_features(frame)

    assert result["timestamp"].is_monotonic_increasing
    assert "relative_spread" in result
    assert "volume_imbalance" in result
    assert result["label_lag_1"].iloc[1] == 0.1
    assert np.isnan(result["label_lag_1"].iloc[0])


def test_rmse():
    assert np.isclose(rmse([1.0, 2.0], [1.0, 4.0]), np.sqrt(2.0))


def test_supported_models_include_xgboost():
    model = build_model("xgboost")
    assert model.get_params()["objective"] == "reg:squarederror"
