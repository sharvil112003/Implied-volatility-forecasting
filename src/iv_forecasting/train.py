from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from .evaluate import rmse
from .features import create_features


def load_data(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "timestamp" not in frame:
        raise ValueError(f"{path} must contain a 'timestamp' column")
    return frame


def prepare_training_data(
    frame: pd.DataFrame,
    target_col: str = "label",
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    featured = create_features(frame, target_col=target_col)
    if target_col not in featured:
        raise ValueError(f"Training data must contain '{target_col}'")

    excluded = {"timestamp", target_col}
    numeric = featured.select_dtypes(include=[np.number]).columns
    feature_cols = [column for column in numeric if column not in excluded]

    clean = featured.dropna(subset=[target_col])
    feature_values = clean[feature_cols].replace([np.inf, -np.inf], np.nan)
    usable_mask = feature_values.notna().sum(axis=1) >= max(1, len(feature_cols) // 2)
    clean = clean.loc[usable_mask].fillna(feature_values.loc[usable_mask].median())
    y = clean[target_col].to_numpy(dtype=float)
    X = clean.drop(columns=[target_col, "timestamp"], errors="ignore")[feature_cols]
    return X, y, feature_cols


def cross_validate(
    X: pd.DataFrame,
    y: np.ndarray,
    model,
    folds: int,
) -> tuple[list[float], np.ndarray]:
    splitter = TimeSeriesSplit(n_splits=folds)
    scores: list[float] = []
    predictions = np.full(len(y), np.nan)

    for train_idx, validation_idx in splitter.split(X):
        model.fit(X.iloc[train_idx], y[train_idx])
        fold_prediction = model.predict(X.iloc[validation_idx])
        predictions[validation_idx] = fold_prediction
        scores.append(rmse(y[validation_idx], fold_prediction))

    return scores, predictions


def build_model(model_name: str):
    if model_name == "ridge":
        return make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0, random_state=0),
        )
    if model_name == "lightgbm":
        return LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    if model_name == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError("model must be 'ridge', 'lightgbm', or 'xgboost'")


def predict_test(
    model,
    train_featured: pd.DataFrame,
    test_frame: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
) -> pd.DataFrame:
    test_featured = create_features(test_frame, target_col=None)
    test_featured = test_featured.reindex(columns=train_featured.columns, fill_value=np.nan)
    X_test = test_featured[feature_cols].fillna(0.0)
    prediction = model.predict(X_test)
    return pd.DataFrame({
        "timestamp": test_featured["timestamp"].astype(str),
        "label": prediction,
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and validate an implied-volatility forecasting model.",
    )
    parser.add_argument("--train", required=True, help="Path to training CSV")
    parser.add_argument("--test", help="Optional path to test CSV")
    parser.add_argument("--target", default="label", help="Target column")
    parser.add_argument(
        "--model",
        choices=("ridge", "lightgbm", "xgboost"),
        default="lightgbm",
        help="Regression approach",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_frame = load_data(args.train)
    X, y, feature_cols = prepare_training_data(train_frame, args.target)

    model = build_model(args.model)
    fold_scores, _ = cross_validate(X, y, model, args.folds)
    print(f"{args.model}:")
    for index, score in enumerate(fold_scores, start=1):
        print(f"  Fold {index} RMSE: {score:.8f}")
    print(f"  Mean RMSE: {np.mean(fold_scores):.8f}")

    model.fit(X, y)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / f"{args.model}_model.joblib")

    if args.test:
        test_frame = load_data(args.test)
        train_featured = create_features(train_frame, target_col=args.target)
        submission = predict_test(
            model,
            train_featured,
            test_frame,
            args.target,
            feature_cols,
        )
        submission_path = output_dir / "submission.csv"
        submission.to_csv(submission_path, index=False)
        print(f"Saved predictions -> {submission_path}")


if __name__ == "__main__":
    main()
