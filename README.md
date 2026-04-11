# ⚡ Implied Volatility Forecasting — ETH High-Frequency Prediction

> Forecast the **10-second-ahead implied volatility (IV)** of Ethereum (ETH) using high-frequency market microstructure data.
> **🏆 Top 20% — Ranked 78 out of 385 teams | GöQuant Kaggle Competition**

---

## 🧠 Problem Statement

Implied volatility (IV) is a forward-looking measure derived from options pricing that reflects the market's expectation of future price movement. Forecasting IV at the **10-second horizon** from raw high-frequency order book and trade data is an extremely challenging time-series problem due to:

- Non-stationarity and heavy-tailed distributions in crypto markets
- Microstructure noise at tick-level granularity
- Rapid mean-reversion and regime shifts inherent to ETH options

This notebook presents an end-to-end ML pipeline to tackle this problem — from raw feature engineering across 270K+ observations to model training and competition submission.

---

## 📦 Dataset

High-frequency market data for ETH provided via the GöQuant Kaggle competition, including tick-level order book snapshots and trade records.

| Feature Type | Examples |
|---|---|
| Order Book | Bid/Ask prices and sizes across multiple depth levels |
| Trade Data | Trade price, size, direction |
| Derived Features | Mid-price, spread, VWAP, volume imbalance, momentum |
| Target | `iv_10s` — implied volatility 10 seconds ahead |

> **Note:** The dataset is not included in this repo. Download it directly from the Kaggle competition page and place it in your working directory.

---

## 🔧 Approach

### Feature Engineering (80+ Features)

Engineered over **80 microstructure features** from tick-level data across 270K+ observations:

| Feature Category | Features |
|---|---|
| **Spread features** | Bid-ask spread, relative spread, relative spread MA |
| **Volume & imbalance** | Volume imbalance, bid/ask depth ratio, order flow imbalance |
| **Price features** | Mid-price, VWAP, price momentum, log returns |
| **Rolling statistics** | Rolling mean, std, skewness of IV and price over short windows |
| **Lag features** | Autoregressive lags of IV for temporal dependency |
| **Volatility signals** | Rolling realized volatility, ATR-style range features |

> Feature importance analysis identified **relative spread MA** as the top predictor of 10-second-ahead IV.

### Modelling

| Model | Role |
|---|---|
| **LightGBM (primary)** | Main regression model — fast gradient boosting optimized for tabular time-series |
| **XGBoost** | Comparison baseline |
| **Linear Regression** | Sanity check baseline |

### Validation Strategy
- **Time-series cross-validation** with walk-forward splits — no data leakage
- **Early stopping** on LGBM to prevent overfitting on high-frequency data
- Temporal ordering strictly preserved across all folds

---

## 📊 Results

| Metric | Value |
|---|---|
| **Competition Rank** | **78 / 385 teams (Top 20%)** |
| Evaluation Metric | RMSE on 10-second-ahead IV |
| Top Feature | Relative Spread Moving Average |
| Dataset Size | 270,000+ tick-level observations |
| Features Engineered | 80+ microstructure signals |

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn lightgbm xgboost matplotlib seaborn jupyter
```

### Running the Notebook

```bash
# Clone the repo
git clone https://github.com/sharvil112003/Implied-volatility-forecasting.git
cd Implied-volatility-forecasting

# Launch Jupyter
jupyter notebook "notebookeace145b77 (1).ipynb"
```

> Update the data file paths inside the notebook to point to your local Kaggle dataset directory before running.

---

## 📁 Project Structure

```
Implied-volatility-forecasting/
│
└── notebookeace145b77 (1).ipynb   # Full pipeline: EDA → Feature Engineering → LightGBM → Submission
```

---

## 🔮 Future Improvements

- Incorporate **LSTM / Temporal Fusion Transformer** for sequence-aware IV prediction
- Add **volatility surface features** (IV across strikes and maturities)
- Experiment with **GARCH-LGBM hybrid** for better volatility regime modelling
- Ensemble stacking of tree-based and neural models for improved RMSE

---

## 📬 Contact

**Sharvil Nichat**
- Email: sharvilnichat01@gmail.com
- GitHub: [@sharvil112003](https://github.com/sharvil112003)
