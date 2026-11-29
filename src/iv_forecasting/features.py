from __future__ import annotations

import numpy as np
import pandas as pd


def create_features(
    df: pd.DataFrame,
    target_col: str | None = "label",
) -> pd.DataFrame:
    """Create deterministic, chronological market-microstructure features."""
    out = df.copy()

    if "timestamp" not in out:
        raise ValueError("Data must contain a 'timestamp' column")

    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    if out["timestamp"].isna().any():
        raise ValueError("timestamp contains missing or invalid values")
    out = out.sort_values("timestamp").reset_index(drop=True)

    if "mid_price" not in out:
        required = {"bid_price1", "ask_price1"}
        missing = required.difference(out.columns)
        if missing:
            raise ValueError(f"Data is missing required columns: {sorted(missing)}")
        out["mid_price"] = (out["bid_price1"] + out["ask_price1"]) / 2.0

    out["spread"] = out["ask_price1"] - out["bid_price1"]
    out["relative_spread"] = out["spread"] / out["mid_price"].replace(0, np.nan)

    for level in range(1, 6):
        bid_price = f"bid_price{level}"
        ask_price = f"ask_price{level}"
        bid_volume = f"bid_volume{level}"
        ask_volume = f"ask_volume{level}"
        if bid_price in out and ask_price in out:
            out[f"spread_level_{level}"] = out[ask_price] - out[bid_price]
        if bid_volume in out and ask_volume in out:
            bid = out[bid_volume]
            ask = out[ask_volume]
            out[f"volume_imbalance_level_{level}"] = (
                bid - ask
            ) / (bid + ask).replace(0, np.nan)

    bid_volume_cols = [f"bid_volume{i}" for i in range(1, 6) if f"bid_volume{i}" in out]
    ask_volume_cols = [f"ask_volume{i}" for i in range(1, 6) if f"ask_volume{i}" in out]
    if bid_volume_cols:
        out["total_bid_volume"] = out[bid_volume_cols].sum(axis=1)
    if ask_volume_cols:
        out["total_ask_volume"] = out[ask_volume_cols].sum(axis=1)
    if bid_volume_cols and ask_volume_cols:
        total = out["total_bid_volume"] + out["total_ask_volume"]
        out["total_volume"] = total
        out["volume_imbalance"] = (
            out["total_bid_volume"] - out["total_ask_volume"]
        ) / total.replace(0, np.nan)

    out["mid_price_return_1"] = out["mid_price"].pct_change(fill_method=None)
    for window in (5, 20, 50, 100):
        out[f"mid_price_ma_{window}"] = out["mid_price"].rolling(window, min_periods=1).mean()
        out[f"mid_price_std_{window}"] = out["mid_price"].rolling(window, min_periods=2).std()
        out[f"mid_price_momentum_{window}"] = out["mid_price"].diff(window)

    for lag in (1, 2, 5, 10, 30, 60):
        out[f"mid_price_lag_{lag}"] = out["mid_price"].shift(lag)
        out[f"relative_spread_lag_{lag}"] = out["relative_spread"].shift(lag)

    # Target-derived features use only past observations to prevent leakage.
    if target_col in out:
        out[f"{target_col}_lag_1"] = out[target_col].shift(1)
        for window in (30, 60, 300, 600):
            out[f"{target_col}_ma_{window}"] = (
                out[target_col].shift(1).rolling(window, min_periods=10).mean()
            )

    out["hour"] = out["timestamp"].dt.hour
    out["minute"] = out["timestamp"].dt.minute
    out["second"] = out["timestamp"].dt.second
    return out.replace([np.inf, -np.inf], np.nan)
