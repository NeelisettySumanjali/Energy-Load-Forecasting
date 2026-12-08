"""24-hour seasonal-naive baseline evaluation aligned with CNN-GRU and NeuralProphet.

Seasonal-Naive Prediction Formula:
    For each rolling-origin forecast window starting at origin t_origin
    (`forecast_start_timestamp`, equal to `target_timestamp_h01`), the 24 hourly
    target timestamps are:

        t_h = t_origin + (h - 1) hours,   for horizon h in {1, 2, ..., 24}.

    The 24-hour seasonal-naive baseline predicts the load at target timestamp t_h
    using the strictly observed load value from exactly 24 hours earlier:

        y_hat(t_h) = y(t_h - 24 hours).

    Equivalently:
        H01 predicts t_origin +  0h using observed load at t_origin - 24h
        H02 predicts t_origin +  1h using observed load at t_origin - 23h
        ...
        H24 predicts t_origin + 23h using observed load at t_origin -  1h

    Because every historical lookup timestamp (t_h - 24h) lies in
    [t_origin - 24h, t_origin - 1h], strictly prior to t_origin, no future target
    information is ever accessed.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORECAST_HORIZON = 24
SEASONAL_LAG_HOURS = 24
TARGET_COLUMN = "PJME_MW"


def load_strictly_observed_test_series(csv_path: Path) -> pd.DataFrame:
    """Load PJME_test_prepared.csv and validate timestamps and strict observation flags."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Prepared test dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {"Datetime", TARGET_COLUMN, "Is_Observed_Target"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in '{csv_path}': {sorted(missing_cols)}"
        )

    if df.empty:
        raise ValueError(f"Prepared test dataset is empty: {csv_path}")

    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    if df["Datetime"].isna().any():
        raise ValueError(
            f"Column 'Datetime' in '{csv_path}' contains missing or invalid timestamps."
        )

    df = df.sort_values("Datetime").reset_index(drop=True)
    if df["Datetime"].duplicated().any():
        raise ValueError(f"Duplicate timestamps detected in '{csv_path}'.")

    raw_non_null = int(df[TARGET_COLUMN].notna().sum())
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if int(df[TARGET_COLUMN].notna().sum()) != raw_non_null:
        raise ValueError(
            f"Column '{TARGET_COLUMN}' in '{csv_path}' contains non-numeric values."
        )

    load_values = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    strictly_observed = (
        df["Is_Observed_Target"].astype(bool).to_numpy()
        & np.isfinite(load_values)
    )
    if "Is_Aggregated_Target" in df.columns:
        strictly_observed &= ~df["Is_Aggregated_Target"].astype(bool).to_numpy()
    if "Is_Aggregated" in df.columns:
        strictly_observed &= ~df["Is_Aggregated"].astype(bool).to_numpy()
    if "Is_Interpolated" in df.columns:
        strictly_observed &= ~df["Is_Interpolated"].astype(bool).to_numpy()

    if not strictly_observed.any():
        raise ValueError(f"No strictly observed '{TARGET_COLUMN}' values found in '{csv_path}'.")

    if (load_values[strictly_observed] < 0).any():
        raise ValueError(f"Negative strictly observed '{TARGET_COLUMN}' values detected.")

    df["strictly_observed"] = strictly_observed
    return df.set_index("Datetime")


def load_comparison_predictions(
    csv_path: Path,
) -> Tuple[pd.DataFrame, pd.DatetimeIndex, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load and validate outputs/model_comparison_test_predictions.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Model comparison predictions CSV not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Model comparison predictions CSV is empty: {csv_path}")

    target_ts_cols = [f"target_timestamp_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    actual_cols = [f"actual_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    cnn_cols = [f"cnn_gru_pred_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    np_cols = [f"neuralprophet_pred_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]

    required_cols = [
        "window_index",
        "forecast_start_timestamp",
        *target_ts_cols,
        *actual_cols,
        *cnn_cols,
        *np_cols,
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in '{csv_path}': {missing_cols}"
        )

    forecast_origins = pd.to_datetime(df["forecast_start_timestamp"], errors="coerce")
    if forecast_origins.isna().any():
        raise ValueError("Invalid timestamps found in 'forecast_start_timestamp'.")
    if forecast_origins.duplicated().any():
        raise ValueError("Duplicate timestamps found in 'forecast_start_timestamp'.")

    target_ts_df = pd.DataFrame(index=df.index)
    for step_idx, col in enumerate(target_ts_cols):
        parsed_ts = pd.to_datetime(df[col], errors="coerce")
        if parsed_ts.isna().any():
            raise ValueError(f"Invalid timestamps found in column '{col}'.")
        expected_ts = forecast_origins + pd.Timedelta(hours=step_idx)
        if not (parsed_ts == expected_ts).all():
            raise ValueError(
                f"Target timestamp column '{col}' does not equal "
                f"forecast_start_timestamp + {step_idx} hour(s) for all rows."
            )
        target_ts_df[col] = parsed_ts

    actual_mw = df[actual_cols].to_numpy(dtype=np.float64)
    cnn_preds_mw = df[cnn_cols].to_numpy(dtype=np.float64)
    np_preds_mw = df[np_cols].to_numpy(dtype=np.float64)

    if (
        not np.isfinite(actual_mw).all()
        or not np.isfinite(cnn_preds_mw).all()
        or not np.isfinite(np_preds_mw).all()
    ):
        raise ValueError(
            f"Non-finite values found in '{csv_path}' actuals or model predictions."
        )

    return (
        df,
        pd.DatetimeIndex(forecast_origins),
        target_ts_df,
        actual_mw,
        cnn_preds_mw,
        np_preds_mw,
    )


def verify_actual_targets_match(
    test_indexed: pd.DataFrame,
    target_ts_df: pd.DataFrame,
    comparison_actual_mw: np.ndarray,
) -> None:
    """Confirm comparison actual_h01..h24 match strictly observed PJME_test_prepared.csv."""
    flat_targets = pd.DatetimeIndex(
        target_ts_df.to_numpy().reshape(-1)
    )

    missing_targets = flat_targets.difference(test_indexed.index)
    if len(missing_targets) > 0:
        raise ValueError(
            f"{len(missing_targets)} target timestamp(s) from comparison CSV are missing "
            f"from PJME_test_prepared.csv (first: {missing_targets[0]})."
        )

    matched_rows = test_indexed.loc[flat_targets]
    if not matched_rows["strictly_observed"].all():
        bad_count = int((~matched_rows["strictly_observed"]).sum())
        raise ValueError(
            f"{bad_count} target timestamp(s) in PJME_test_prepared.csv are not strictly observed."
        )

    expected_actual_mw = matched_rows[TARGET_COLUMN].to_numpy(dtype=np.float64).reshape(
        comparison_actual_mw.shape
    )
    if not np.isfinite(expected_actual_mw).all():
        raise ValueError("Non-finite actual target values found in PJME_test_prepared.csv.")

    if not np.allclose(comparison_actual_mw, expected_actual_mw, rtol=1e-6, atol=1e-3):
        max_diff = float(np.max(np.abs(comparison_actual_mw - expected_actual_mw)))
        raise ValueError(
            f"Actual target mismatch between comparison CSV and PJME_test_prepared.csv "
            f"(max abs diff = {max_diff:.6f} MW)."
        )


def generate_seasonal_naive_predictions(
    test_indexed: pd.DataFrame,
    forecast_origins: pd.DatetimeIndex,
    target_ts_df: pd.DataFrame,
) -> np.ndarray:
    """Generate and strictly validate 24-hour seasonal-naive forecasts without data leakage."""
    num_windows = len(forecast_origins)
    naive_preds = np.empty((num_windows, FORECAST_HORIZON), dtype=np.float64)
    lag_delta = pd.Timedelta(hours=SEASONAL_LAG_HOURS)

    for step_idx in range(FORECAST_HORIZON):
        target_col = f"target_timestamp_h{step_idx + 1:02d}"
        target_ts = pd.DatetimeIndex(target_ts_df[target_col])
        historical_ts = target_ts - lag_delta

        # Guard against future data leakage: every historical timestamp must precede origin
        if not (historical_ts < forecast_origins).all():
            raise ValueError(
                f"Data leakage detected for {target_col}: historical lookup timestamp "
                "is not strictly before forecast_start_timestamp."
            )

        # Verify exact 24-hour offset between historical lookup and target timestamp
        if not ((target_ts - historical_ts) == lag_delta).all():
            raise ValueError(
                f"Timestamp offset check failed for {target_col}: expected exactly 24 hours."
            )

        missing_hist = historical_ts.difference(test_indexed.index)
        if len(missing_hist) > 0:
            raise ValueError(
                f"{len(missing_hist)} historical timestamp(s) (t - 24h) for {target_col} "
                f"are missing from PJME_test_prepared.csv (first: {missing_hist[0]})."
            )

        hist_rows = test_indexed.loc[historical_ts]

        # Ensure historical timestamps retrieved from index match exact 24h prior timestamps
        if not (hist_rows.index == historical_ts).all():
            raise ValueError(
                f"Index alignment mismatch for historical timestamps in {target_col}."
            )

        # Reject missing, aggregated, or interpolated historical inputs
        if not hist_rows["strictly_observed"].all():
            invalid_count = int((~hist_rows["strictly_observed"]).sum())
            raise ValueError(
                f"{invalid_count} historical input(s) for {target_col} at (t - 24h) "
                "are missing, aggregated, or interpolated."
            )

        step_values = hist_rows[TARGET_COLUMN].to_numpy(dtype=np.float64)
        if not np.isfinite(step_values).all():
            raise ValueError(
                f"Non-finite historical load values encountered for {target_col}."
            )

        naive_preds[:, step_idx] = step_values

    return naive_preds


def compute_regression_metrics(
    y_true_mw: np.ndarray, y_pred_mw: np.ndarray
) -> Dict[str, Any]:
    """Compute MAE (MW), RMSE (MW), zero-safe MAPE (%), and prediction count."""
    errors = y_pred_mw - y_true_mw
    mae_mw = float(np.mean(np.abs(errors)))
    rmse_mw = float(np.sqrt(np.mean(errors ** 2)))
    prediction_count = int(y_true_mw.size)

    nonzero_mask = y_true_mw != 0
    excluded_zero_count = int(prediction_count - np.count_nonzero(nonzero_mask))

    if np.any(nonzero_mask):
        mape_pct = float(
            np.mean(np.abs(errors[nonzero_mask] / y_true_mw[nonzero_mask])) * 100.0
        )
    else:
        mape_pct = float("nan")

    return {
        "mae_mw": mae_mw,
        "rmse_mw": rmse_mw,
        "mape_pct": mape_pct,
        "prediction_count": prediction_count,
        "mape_excluded_zero_count": excluded_zero_count,
    }


def build_metrics_rows(
    model_name: str, actual_mw: np.ndarray, preds_mw: np.ndarray
) -> List[Dict[str, Any]]:
    """Build overall and H01-H24 metric rows for a single model."""
    rows: List[Dict[str, Any]] = []
    overall = compute_regression_metrics(actual_mw, preds_mw)
    rows.append(
        {
            "model": model_name,
            "scope": "overall",
            "horizon": "ALL",
            "mae_mw": overall["mae_mw"],
            "rmse_mw": overall["rmse_mw"],
            "mape_pct": overall["mape_pct"],
            "prediction_count": overall["prediction_count"],
            "mape_excluded_zero_count": overall["mape_excluded_zero_count"],
        }
    )

    for step_idx in range(FORECAST_HORIZON):
        horizon_label = f"H{step_idx + 1:02d}"
        step_metrics = compute_regression_metrics(
            actual_mw[:, step_idx], preds_mw[:, step_idx]
        )
        rows.append(
            {
                "model": model_name,
                "scope": "horizon",
                "horizon": horizon_label,
                "mae_mw": step_metrics["mae_mw"],
                "rmse_mw": step_metrics["rmse_mw"],
                "mape_pct": step_metrics["mape_pct"],
                "prediction_count": step_metrics["prediction_count"],
                "mape_excluded_zero_count": step_metrics["mape_excluded_zero_count"],
            }
        )

    return rows


def build_seasonal_naive_predictions_df(
    comparison_df: pd.DataFrame,
    target_ts_df: pd.DataFrame,
    actual_mw: np.ndarray,
    naive_preds_mw: np.ndarray,
) -> pd.DataFrame:
    """Build window-level seasonal-naive predictions CSV aligned with comparison windows."""
    columns: Dict[str, Any] = {
        "window_index": comparison_df["window_index"].to_numpy(dtype=np.int64),
        "forecast_start_timestamp": pd.to_datetime(
            comparison_df["forecast_start_timestamp"]
        ),
    }

    for step_idx in range(FORECAST_HORIZON):
        col = f"target_timestamp_h{step_idx + 1:02d}"
        columns[col] = target_ts_df[col]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"actual_h{step_idx + 1:02d}"] = actual_mw[:, step_idx]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"seasonal_naive_pred_h{step_idx + 1:02d}"] = naive_preds_mw[:, step_idx]

    return pd.DataFrame(columns)


def print_three_model_summary(
    combined_metrics_df: pd.DataFrame,
    num_windows: int,
    naive_preds_path: Path,
    naive_metrics_path: Path,
    combined_metrics_path: Path,
) -> None:
    """Print overall and H01-H24 metrics for Seasonal Naive, CNN-GRU, and NeuralProphet."""
    print("=" * 96)
    print("THREE-MODEL TEST EVALUATION (SEASONAL NAIVE vs CNN-GRU vs NEURALPROPHET)")
    print("=" * 96)
    print(f"Evaluated common forecast windows : {num_windows}")
    print(f"Total evaluated horizon points    : {num_windows * FORECAST_HORIZON}")
    print("-" * 96)

    overall_df = combined_metrics_df[combined_metrics_df["scope"] == "overall"]
    print("Overall Test Metrics:")
    print(
        f"{'Model':<16} {'MAE (MW)':>12} {'RMSE (MW)':>12} "
        f"{'MAPE (%)':>12} {'Count':>12} {'Zero Excl.':>12}"
    )
    for _, row in overall_df.iterrows():
        print(
            f"{row['model']:<16} "
            f"{row['mae_mw']:>12.4f} "
            f"{row['rmse_mw']:>12.4f} "
            f"{row['mape_pct']:>11.4f}% "
            f"{int(row['prediction_count']):>12d} "
            f"{int(row['mape_excluded_zero_count']):>12d}"
        )

    print("-" * 96)
    print("Horizon-Wise Comparison (H01 to H24):")
    print(
        f"{'H':<4} "
        f"{'Naive MAE':>10} {'CNN MAE':>10} {'NP MAE':>10} "
        f"{'Naive RMSE':>11} {'CNN RMSE':>11} {'NP RMSE':>11} "
        f"{'Naive MAPE':>10} {'CNN MAPE':>9} {'NP MAPE':>9}"
    )

    naive_h = combined_metrics_df[
        (combined_metrics_df["model"] == "Seasonal Naive")
        & (combined_metrics_df["scope"] == "horizon")
    ].set_index("horizon")
    cnn_h = combined_metrics_df[
        (combined_metrics_df["model"] == "CNN-GRU")
        & (combined_metrics_df["scope"] == "horizon")
    ].set_index("horizon")
    np_h = combined_metrics_df[
        (combined_metrics_df["model"] == "NeuralProphet")
        & (combined_metrics_df["scope"] == "horizon")
    ].set_index("horizon")

    for h in range(1, FORECAST_HORIZON + 1):
        label = f"H{h:02d}"
        s_row = naive_h.loc[label]
        c_row = cnn_h.loc[label]
        n_row = np_h.loc[label]
        print(
            f"{label:<4} "
            f"{s_row['mae_mw']:>10.2f} {c_row['mae_mw']:>10.2f} {n_row['mae_mw']:>10.2f} "
            f"{s_row['rmse_mw']:>11.2f} {c_row['rmse_mw']:>11.2f} {n_row['rmse_mw']:>11.2f} "
            f"{s_row['mape_pct']:>9.2f}% {c_row['mape_pct']:>8.2f}% {n_row['mape_pct']:>8.2f}%"
        )

    print("-" * 96)
    print(f"Saved seasonal-naive predictions CSV : {naive_preds_path}")
    print(f"Saved seasonal-naive metrics CSV     : {naive_metrics_path}")
    print(f"Saved combined comparison CSV        : {combined_metrics_path}")
    print("=" * 96)


def main() -> None:
    """Evaluate 24-hour seasonal naive baseline and compare against CNN-GRU and NeuralProphet."""
    test_prepared_path = (
        PROJECT_ROOT / "dataset" / "processed" / "PJME_test_prepared.csv"
    )
    comparison_preds_path = (
        PROJECT_ROOT / "outputs" / "model_comparison_test_predictions.csv"
    )

    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    naive_preds_out_path = outputs_dir / "seasonal_naive_test_predictions.csv"
    naive_metrics_out_path = outputs_dir / "seasonal_naive_test_metrics.csv"
    combined_metrics_out_path = outputs_dir / "model_comparison_with_baseline.csv"

    # 1. Load strictly observed test series and aligned common comparison windows
    test_indexed = load_strictly_observed_test_series(test_prepared_path)
    (
        comparison_df,
        forecast_origins,
        target_ts_df,
        actual_mw,
        cnn_preds_mw,
        np_preds_mw,
    ) = load_comparison_predictions(comparison_preds_path)

    # 2. Verify actual target values match strictly observed PJME_test_prepared.csv values
    verify_actual_targets_match(
        test_indexed=test_indexed,
        target_ts_df=target_ts_df,
        comparison_actual_mw=actual_mw,
    )

    # 3. Generate 24-hour seasonal-naive predictions strictly from observed prior values
    naive_preds_mw = generate_seasonal_naive_predictions(
        test_indexed=test_indexed,
        forecast_origins=forecast_origins,
        target_ts_df=target_ts_df,
    )

    # 4. Compute metrics across identical retained windows for all three models
    metric_columns = [
        "model",
        "scope",
        "horizon",
        "mae_mw",
        "rmse_mw",
        "mape_pct",
        "prediction_count",
        "mape_excluded_zero_count",
    ]
    naive_rows = build_metrics_rows("Seasonal Naive", actual_mw, naive_preds_mw)
    cnn_rows = build_metrics_rows("CNN-GRU", actual_mw, cnn_preds_mw)
    np_rows = build_metrics_rows("NeuralProphet", actual_mw, np_preds_mw)

    naive_metrics_df = pd.DataFrame(naive_rows, columns=metric_columns)
    combined_metrics_df = pd.DataFrame(
        [*naive_rows, *cnn_rows, *np_rows], columns=metric_columns
    )
    naive_predictions_df = build_seasonal_naive_predictions_df(
        comparison_df=comparison_df,
        target_ts_df=target_ts_df,
        actual_mw=actual_mw,
        naive_preds_mw=naive_preds_mw,
    )

    naive_predictions_df.to_csv(naive_preds_out_path, index=False)
    naive_metrics_df.to_csv(naive_metrics_out_path, index=False)
    combined_metrics_df.to_csv(combined_metrics_out_path, index=False)

    print_three_model_summary(
        combined_metrics_df=combined_metrics_df,
        num_windows=len(comparison_df),
        naive_preds_path=naive_preds_out_path,
        naive_metrics_path=naive_metrics_out_path,
        combined_metrics_path=combined_metrics_out_path,
    )


if __name__ == "__main__":
    main()
