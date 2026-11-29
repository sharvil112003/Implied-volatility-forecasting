# ETH Implied-Volatility Forecasting

Forecast 10-second-ahead Ethereum implied volatility from high-frequency order-book data.

This repository placed **78th out of 385 teams** (Top 20%) in the GöQuant Kaggle competition.

## Approaches

| Approach | Purpose |
|---|---|
| Ridge regression | Interpretable, standardized linear baseline |
| LightGBM | Primary nonlinear gradient-boosting model for tabular microstructure features |
| XGBoost | Alternative nonlinear gradient-boosting model for comparison |

Both approaches are evaluated using **RMSE**:

\[
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

Validation uses expanding time-series folds, not random splits. Target-derived features are shifted so they use only past observations.

## Repository Layout

```text
├── notebooks/
│   └── ETH_implied_volatility.ipynb
├── src/iv_forecasting/
│   ├── evaluate.py       # RMSE metric
│   ├── features.py       # Chronological feature engineering
│   └── train.py          # Ridge/LightGBM training CLI
├── tests/
├── requirements.txt
└── pyproject.toml
```

## Data

The competition dataset is not stored in this repository. Download `ETH.csv` and place it under `data/raw/`.

Expected columns:

- `timestamp`
- `bid_price1` to `bid_price5`
- `ask_price1` to `ask_price5`
- `bid_volume1` to `bid_volume5`
- `ask_volume1` to `ask_volume5`
- `label` (training target)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Train and Validate

```bash
# Ridge baseline
python -m iv_forecasting.train \
  --train data/raw/ETH.csv \
  --model ridge

# LightGBM
python -m iv_forecasting.train \
  --train data/raw/ETH.csv \
  --model lightgbm

# XGBoost
python -m iv_forecasting.train \
  --train data/raw/ETH.csv \
  --model xgboost
```

For competition-style test predictions:

```bash
python -m iv_forecasting.train \
  --train data/raw/train.csv \
  --test data/raw/test.csv \
  --model lightgbm \
  --output-dir outputs
```

The output is written to `outputs/submission.csv`.

## Feature Groups

- Top-of-book and level 1–5 spreads
- Bid/ask volume imbalance
- Mid-price returns and momentum
- Rolling mid-price means and standard deviations
- Lagged mid-price and spread signals
- Shifted target moving averages
- Cyclical timestamp components

## Notebook

```bash
jupyter notebook notebooks/ETH_implied_volatility.ipynb
```

## Test

```bash
pytest
```
