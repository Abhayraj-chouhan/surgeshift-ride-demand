"""
SurgeShift — LightGBM Surge Model Training & Chronological Evaluation
Trains domain-invariant Point (L2) and Tail-Risk P90 (Quantile alpha=0.90) LightGBM
models on Apr–Jul 2026 NYC data, validates on Aug 2026, and evaluates on Sep 2026
against a naive persistence baseline (norm_lag_1h).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Strictly domain-invariant features (no zone_id, month, or raw coordinates)
FEATURE_COLS: List[str] = [
    "norm_lag_1h",
    "norm_lag_2h",
    "norm_lag_3h",
    "norm_lag_24h",
    "norm_lag_168h",
    "norm_roll_mean_3h",
    "norm_roll_std_6h",
    "neighbor_norm_lag_1h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_rush_hour",
    "area_zscore",
    "cbd_centrality_zscore",
    "is_transit_hub",
    "is_commercial_core",
    "temp_anomaly",
    "precip_mm",
    "wind_kmh",
    "is_raining",
]

TARGET_COL = "target_norm_next_1h"


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float = 0.90) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(alpha * err, (alpha - 1.0) * err)))


def train_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    objective: str,
    alpha: float | None = None,
) -> lgb.Booster:
    params: Dict[str, object] = {
        "objective": objective,
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    }
    if objective == "regression":
        params["metric"] = ["l1", "l2"]
    elif objective == "quantile":
        params["alpha"] = alpha
        params["metric"] = "quantile"

    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=1500,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, first_metric_only=True, verbose=False),
            lgb.log_evaluation(period=200),
        ],
    )
    return booster


def main() -> None:
    panel_path = PROC_DIR / "nyc_panel.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(f"Panel not found: {panel_path}. Run build_dataset.py first.")

    print(f"Loading panel from {panel_path}...")
    df = pd.read_parquet(panel_path)

    split_ts = pd.to_datetime(df["target_timestamp"])
    train_mask = split_ts < pd.Timestamp("2026-08-01")
    val_mask = (split_ts >= pd.Timestamp("2026-08-01")) & (
        split_ts < pd.Timestamp("2026-09-01")
    )
    test_mask = split_ts >= pd.Timestamp("2026-09-01")

    X_train, y_train = df.loc[train_mask, FEATURE_COLS], df.loc[train_mask, TARGET_COL].to_numpy()
    X_val, y_val = df.loc[val_mask, FEATURE_COLS], df.loc[val_mask, TARGET_COL].to_numpy()
    X_test, y_test = df.loc[test_mask, FEATURE_COLS], df.loc[test_mask, TARGET_COL].to_numpy()

    print(
        f"Chronological split -> Train (Apr-Jul): {len(X_train):,}, "
        f"Val (Aug): {len(X_val):,}, Test (Sep): {len(X_test):,}"
    )

    # Save domain-invariant feature list
    with open(MODELS_DIR / "feature_cols.json", "w", encoding="utf-8") as f:
        json.dump(FEATURE_COLS, f, indent=2)

    print("\nTraining Point Forecast model (L2 / regression, winsorized train target <= 5.0)...")
    y_train_point = np.clip(y_train, 0.0, 5.0)
    point_model = train_model(X_train, y_train_point, X_val, y_val, objective="regression")
    point_path = MODELS_DIR / "lgbm_point.txt"
    point_model.save_model(str(point_path))
    print(f"  Saved {point_path} (best_iteration={point_model.best_iteration})")

    print("\nTraining P90 Tail-Risk model (Quantile alpha=0.90)...")
    p90_model = train_model(
        X_train, y_train, X_val, y_val, objective="quantile", alpha=0.90
    )
    p90_path = MODELS_DIR / "lgbm_p90.txt"
    p90_model.save_model(str(p90_path))
    print(f"  Saved {p90_path} (best_iteration={p90_model.best_iteration})")

    # Evaluate on unseen September 2026 test set
    naive_pred = X_test["norm_lag_1h"].to_numpy()
    point_pred = np.clip(point_model.predict(X_test), 0.0, None)
    p90_pred = np.clip(p90_model.predict(X_test), 0.0, None)

    naive_mae = float(mean_absolute_error(y_test, naive_pred))
    naive_rmse = float(root_mean_squared_error(y_test, naive_pred))
    naive_pb90 = pinball_loss(y_test, naive_pred, alpha=0.90)

    point_mae = float(mean_absolute_error(y_test, point_pred))
    point_rmse = float(root_mean_squared_error(y_test, point_pred))
    point_pb90 = pinball_loss(y_test, point_pred, alpha=0.90)

    p90_pb90 = pinball_loss(y_test, p90_pred, alpha=0.90)
    p90_cov = float(np.mean(y_test <= p90_pred))

    # Normal-regime evaluation (target <= 5.0, ~99.87% of zone-hours, excluding extreme >5x midnight anomalies)
    norm_mask = y_test <= 5.0
    naive_mae_norm = float(mean_absolute_error(y_test[norm_mask], naive_pred[norm_mask]))
    naive_rmse_norm = float(root_mean_squared_error(y_test[norm_mask], naive_pred[norm_mask]))
    point_mae_norm = float(mean_absolute_error(y_test[norm_mask], point_pred[norm_mask]))
    point_rmse_norm = float(root_mean_squared_error(y_test[norm_mask], point_pred[norm_mask]))

    mae_improv = 100.0 * (naive_mae - point_mae) / naive_mae
    rmse_improv = 100.0 * (naive_rmse - point_rmse) / naive_rmse
    pb90_improv = 100.0 * (naive_pb90 - p90_pb90) / naive_pb90
    rmse_norm_improv = 100.0 * (naive_rmse_norm - point_rmse_norm) / naive_rmse_norm

    print("\n=== September 2026 Test Evaluation (Full Unclipped) ===")
    print(f"{'Model':<26} {'MAE':>10} {'RMSE':>10} {'P90 Pinball':>14}")
    print("-" * 64)
    print(
        f"{'Naive Persistence (lag1h)':<26} {naive_mae:>10.4f} {naive_rmse:>10.4f} {naive_pb90:>14.4f}"
    )
    print(
        f"{'LightGBM Point (L2)':<26} {point_mae:>10.4f} {point_rmse:>10.4f} {point_pb90:>14.4f}"
    )
    print(
        f"{'LightGBM P90 (alpha=0.90)':<26} {'—':>10} {'—':>10} {p90_pb90:>14.4f}"
    )
    print("-" * 64)
    print(
        f"Point vs Naive (All) -> MAE: {mae_improv:+.2f}%, RMSE: {rmse_improv:+.2f}% | "
        f"P90 Pinball vs Naive: {pb90_improv:+.2f}% | P90 Coverage: {p90_cov:.3%}"
    )
    print(
        f"Standard Regime (<=5.0x, {100*norm_mask.mean():.2f}% rows) -> "
        f"MAE: {point_mae_norm:.4f} vs {naive_mae_norm:.4f}, "
        f"RMSE: {point_rmse_norm:.4f} vs {naive_rmse_norm:.4f} ({rmse_norm_improv:+.2f}%)"
    )

    # Top Feature Importances (gain)
    gains = point_model.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gains)) or 1.0
    imp_df = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "gain": gains,
            "pct_gain": 100.0 * gains / total_gain,
        }
    ).sort_values("gain", ascending=False)

    print("\nTop Feature Importances (Point Model, Gain):")
    for _, row in imp_df.head(12).iterrows():
        print(f"  {row['feature']:<24} {row['pct_gain']:6.2f}%")

    metrics = {
        "test_month": "2026-09",
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "naive": {"mae": naive_mae, "rmse": naive_rmse, "p90_pinball": naive_pb90},
        "lgbm_point": {
            "mae": point_mae,
            "rmse": point_rmse,
            "p90_pinball": point_pb90,
            "mae_improvement_pct": mae_improv,
            "rmse_improvement_pct": rmse_improv,
            "rmse_standard_regime": point_rmse_norm,
            "naive_rmse_standard_regime": naive_rmse_norm,
            "rmse_standard_improvement_pct": rmse_norm_improv,
        },
        "lgbm_p90": {
            "p90_pinball": p90_pb90,
            "p90_coverage": p90_cov,
            "pinball_improvement_pct": pb90_improv,
        },
        "top_features": imp_df.head(12).to_dict(orient="records"),
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
