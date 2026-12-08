"""Fair rolling-origin test comparison between trained NeuralProphet and CNN-GRU models.

Rolling-origin evaluation design:
    Every test forecast window is evaluated at a specific forecast origin where the
    model predicts 24 consecutive future hours (H01..H24) using only historical
    observations strictly prior to the forecast start time (the preceding 168 hours).
    Both models are compared on the exact same strictly observed test windows and
    identical target timestamps, using identical ground-truth MW values.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
from neuralprophet import load as load_neuralprophet_model
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import torch

# Ensure the project root is on sys.path when running this script directly on Windows
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_gru_model import CNNGRU
from models.neuralprophet_model import apply_neuralprophet_compatibility_patch

INPUT_LENGTH = 168
FORECAST_HORIZON = 24
WINDOW_LENGTH = INPUT_LENGTH + FORECAST_HORIZON
TARGET_COLUMN = "PJME_MW"


def load_saved_cnn_gru_model(model_path: Path, device: torch.device) -> CNNGRU:
    """Instantiate CNNGRU and load saved best weights (not checkpoint) for CPU inference."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved CNN-GRU weights not found: {model_path}")

    model = CNNGRU().to(device)

    try:
        state_dict = torch.load(model_path, map_location=device)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load CNN-GRU weights from '{model_path}': {exc}"
        ) from exc

    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Incompatible CNN-GRU weights in '{model_path}': expected state_dict mapping, "
            f"got {type(state_dict).__name__}."
        )

    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Weights in '{model_path}' do not match CNNGRU architecture: {exc}"
        ) from exc

    model.eval()
    return model


def load_saved_np_model(model_path: Path) -> Any:
    """Load the saved NeuralProphet model onto CPU without retraining."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved NeuralProphet model not found: {model_path}")

    try:
        model = load_neuralprophet_model(str(model_path), map_location="cpu")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load NeuralProphet model from '{model_path}': {exc}"
        ) from exc

    return model


def load_cnn_gru_predictions_csv(
    csv_path: Path,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load and validate existing CNN-GRU test predictions CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CNN-GRU predictions CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CNN-GRU predictions CSV is empty: {csv_path}")

    actual_cols = [f"actual_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    pred_cols = [f"predicted_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    required_cols = ["window_index", *actual_cols, *pred_cols]

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in '{csv_path}': {missing_cols}"
        )

    df = df.sort_values("window_index").reset_index(drop=True)
    expected_indices = np.arange(len(df), dtype=np.int64)
    if not np.array_equal(df["window_index"].to_numpy(dtype=np.int64), expected_indices):
        raise ValueError(
            f"Column 'window_index' in '{csv_path}' must be contiguous 0..{len(df) - 1}."
        )

    actual_mw = df[actual_cols].to_numpy(dtype=np.float64)
    predicted_mw = df[pred_cols].to_numpy(dtype=np.float64)

    if not np.isfinite(actual_mw).all() or not np.isfinite(predicted_mw).all():
        raise ValueError(
            f"Non-finite values found in CNN-GRU predictions CSV '{csv_path}'."
        )

    return df, actual_mw, predicted_mw


def reconstruct_test_windows(
    test_prepared_path: Path, expected_window_count: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct valid rolling-origin test windows matching prepare_cnn_gru_data.py rules.

    Returns:
        forecast_start_timestamps: (N,) datetime64[ns] array of H01 target timestamps
        target_timestamps: (N, 24) datetime64[ns] array of H01..H24 target timestamps
        reconstructed_actual_mw: (N, 24) float64 array of strictly observed PJME_MW targets
    """
    if not test_prepared_path.exists():
        raise FileNotFoundError(
            f"Prepared test dataset not found: {test_prepared_path}"
        )

    df = pd.read_csv(test_prepared_path)
    required_columns = {"Datetime", TARGET_COLUMN, "Is_Observed_Target"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required column(s) in '{test_prepared_path}': {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(f"Prepared test dataset is empty: {test_prepared_path}")

    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    if df["Datetime"].isna().any():
        raise ValueError(
            f"Column 'Datetime' in '{test_prepared_path}' contains missing or invalid values."
        )

    df = df.sort_values("Datetime").reset_index(drop=True)
    if df["Datetime"].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps detected in '{test_prepared_path}'."
        )

    raw_non_null = int(df[TARGET_COLUMN].notna().sum())
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if int(df[TARGET_COLUMN].notna().sum()) != raw_non_null:
        raise ValueError(
            f"Column '{TARGET_COLUMN}' in '{test_prepared_path}' contains non-numeric values."
        )

    # Apply identical strict-observation filtering as preprocessing/prepare_cnn_gru_data.py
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

    if len(df) < WINDOW_LENGTH:
        raise ValueError(
            f"Prepared test dataset has only {len(df)} rows; need at least {WINDOW_LENGTH}."
        )

    timestamps = df["Datetime"].to_numpy()
    hourly_steps = (timestamps[1:] - timestamps[:-1]) == np.timedelta64(1, "h")

    # A rolling-origin window [start, start + 192) is valid iff all 168 input hours and
    # all 24 target hours are strictly observed and strictly 1-hour consecutive
    observed_windows = sliding_window_view(strictly_observed, WINDOW_LENGTH).all(axis=1)
    hourly_windows = sliding_window_view(hourly_steps, WINDOW_LENGTH - 1).all(axis=1)
    valid_window_mask = observed_windows & hourly_windows

    valid_start_indices = np.flatnonzero(valid_window_mask)
    if len(valid_start_indices) != expected_window_count:
        raise ValueError(
            f"Reconstructed valid window count ({len(valid_start_indices)}) does not match "
            f"CNN-GRU prediction CSV row count ({expected_window_count})."
        )

    # First target timestamp (H01) is at window_start + 168; targets span +168..+191
    target_index_matrix = valid_start_indices[:, None] + np.arange(
        INPUT_LENGTH, WINDOW_LENGTH
    )[None, :]
    target_timestamps = timestamps[target_index_matrix]
    forecast_start_timestamps = timestamps[valid_start_indices + INPUT_LENGTH]
    reconstructed_actual_mw = load_values[target_index_matrix]

    return forecast_start_timestamps, target_timestamps, reconstructed_actual_mw


def generate_neuralprophet_predictions(
    np_model: Any,
    np_test_csv_path: Path,
    forecast_start_timestamps: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, pd.DataFrame]:
    """Run NeuralProphet raw prediction on test data and align to common forecast origins.

    Returns:
        common_mask: Boolean mask of length len(forecast_start_timestamps) for matched origins.
        aligned_preds: (N_common, 24) float64 predictions aligned to common CNN-GRU origins.
        total_np_windows: Total number of forecast rows produced by NeuralProphet.
        test_df: Validated NeuralProphet test DataFrame for ground-truth cross-checking.
    """
    if not np_test_csv_path.exists():
        raise FileNotFoundError(
            f"NeuralProphet test dataset not found: {np_test_csv_path}"
        )

    test_df = pd.read_csv(np_test_csv_path)
    missing_cols = {"ds", "y"} - set(test_df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in '{np_test_csv_path}': {sorted(missing_cols)}"
        )

    test_df["ds"] = pd.to_datetime(test_df["ds"], errors="coerce")
    if test_df["ds"].isna().any():
        raise ValueError(
            f"Column 'ds' in '{np_test_csv_path}' contains missing or invalid timestamps."
        )

    if test_df["ds"].duplicated().any():
        raise ValueError(
            f"Duplicate 'ds' timestamps found in '{np_test_csv_path}'."
        )

    # Apply compatibility patch before calling predict()
    apply_neuralprophet_compatibility_patch()

    # Rolling-origin raw predictions: step0 predicts ds (H01), ..., step23 predicts ds + 23h (H24)
    raw_forecast = np_model.predict(test_df.copy(), raw=True, decompose=False)

    step_cols = [f"step{i}" for i in range(FORECAST_HORIZON)]
    missing_forecast_cols = [
        col for col in ["ds", *step_cols] if col not in raw_forecast.columns
    ]
    if missing_forecast_cols:
        raise ValueError(
            f"NeuralProphet raw output missing expected column(s): {missing_forecast_cols}"
        )

    raw_forecast["ds"] = pd.to_datetime(raw_forecast["ds"], errors="coerce")
    if raw_forecast["ds"].isna().any():
        raise ValueError("NeuralProphet raw forecast contains invalid 'ds' timestamps.")

    if raw_forecast["ds"].duplicated().any():
        raise ValueError(
            "Duplicate 'ds' timestamps found in NeuralProphet raw forecast output."
        )

    total_np_windows = len(raw_forecast)
    forecast_indexed = raw_forecast.set_index("ds")
    requested_ts = pd.DatetimeIndex(forecast_start_timestamps)

    # Identify exact timestamp intersection while preserving chronological CNN-GRU order
    common_mask = requested_ts.isin(forecast_indexed.index)
    common_ts = requested_ts[common_mask]

    if len(common_ts) == 0:
        raise ValueError(
            "No common forecast start timestamps found between CNN-GRU and NeuralProphet."
        )

    aligned_preds = forecast_indexed.loc[common_ts, step_cols].to_numpy(
        dtype=np.float64
    )
    if aligned_preds.shape != (len(common_ts), FORECAST_HORIZON):
        raise ValueError(
            f"Aligned NeuralProphet prediction shape mismatch: got {aligned_preds.shape}, "
            f"expected {(len(common_ts), FORECAST_HORIZON)}."
        )

    # Preserve strict validation: never silently fill or drop NaN/Inf on matched windows
    if not np.isfinite(aligned_preds).all():
        nan_count = int(np.isnan(aligned_preds).sum())
        inf_count = int(np.isinf(aligned_preds).sum())
        raise ValueError(
            f"NeuralProphet predictions contain non-finite values on common windows "
            f"(NaN={nan_count}, Inf={inf_count})."
        )

    return common_mask, aligned_preds, total_np_windows, test_df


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


def build_comparison_metrics_df(
    actual_mw: np.ndarray,
    cnn_gru_preds_mw: np.ndarray,
    np_preds_mw: np.ndarray,
) -> pd.DataFrame:
    """Build overall and horizon-wise (H01..H24) comparison metrics for both models."""
    rows: List[Dict[str, Any]] = []
    models_data = [
        ("CNN-GRU", cnn_gru_preds_mw),
        ("NeuralProphet", np_preds_mw),
    ]

    for model_name, preds_mw in models_data:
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

    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "scope",
            "horizon",
            "mae_mw",
            "rmse_mw",
            "mape_pct",
            "prediction_count",
            "mape_excluded_zero_count",
        ],
    )


def build_comparison_predictions_df(
    window_indices: np.ndarray,
    forecast_start_timestamps: np.ndarray,
    target_timestamps: np.ndarray,
    actual_mw: np.ndarray,
    cnn_gru_preds_mw: np.ndarray,
    np_preds_mw: np.ndarray,
) -> pd.DataFrame:
    """Build aligned window-level predictions DataFrame without fragmenting columns."""
    columns: Dict[str, Any] = {
        "window_index": window_indices,
        "forecast_start_timestamp": pd.to_datetime(forecast_start_timestamps),
    }

    for step_idx in range(FORECAST_HORIZON):
        columns[f"target_timestamp_h{step_idx + 1:02d}"] = pd.to_datetime(
            target_timestamps[:, step_idx]
        )

    for step_idx in range(FORECAST_HORIZON):
        columns[f"actual_h{step_idx + 1:02d}"] = actual_mw[:, step_idx]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"cnn_gru_pred_h{step_idx + 1:02d}"] = cnn_gru_preds_mw[:, step_idx]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"neuralprophet_pred_h{step_idx + 1:02d}"] = np_preds_mw[:, step_idx]

    return pd.DataFrame(columns)


def print_comparison_summary(
    metrics_df: pd.DataFrame,
    total_cnn_windows: int,
    total_np_windows: int,
    common_windows: int,
    excluded_cnn_windows: int,
    first_common_ts: pd.Timestamp,
    last_common_ts: pd.Timestamp,
    metrics_csv_path: Path,
    predictions_csv_path: Path,
) -> None:
    """Print overall and horizon-wise comparison table to the terminal."""
    print("=" * 84)
    print("FAIR MODEL COMPARISON SUMMARY (CNN-GRU vs NeuralProphet ON COMMON TEST WINDOWS)")
    print("=" * 84)
    print(f"Total CNN-GRU forecast windows     : {total_cnn_windows}")
    print(f"Total NeuralProphet forecast windows: {total_np_windows}")
    print(f"Common forecast windows retained   : {common_windows}")
    print(f"Excluded CNN-GRU windows           : {excluded_cnn_windows}")
    print(f"First common forecast timestamp    : {first_common_ts}")
    print(f"Last common forecast timestamp     : {last_common_ts}")
    print(f"Total evaluated horizon points     : {common_windows * FORECAST_HORIZON}")
    print(
        "WARNING: This comparison evaluates only the common valid forecast origins "
        "available in both CNN-GRU and NeuralProphet predictions."
    )
    print("-" * 84)

    overall_df = metrics_df[metrics_df["scope"] == "overall"]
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

    print("-" * 84)
    print("Horizon-Wise Comparison (H01 to H24):")
    print(
        f"{'Horizon':<8} "
        f"{'CNN MAE':>11} {'NP MAE':>11} "
        f"{'CNN RMSE':>11} {'NP RMSE':>11} "
        f"{'CNN MAPE':>10} {'NP MAPE':>10}"
    )

    cnn_h = metrics_df[
        (metrics_df["model"] == "CNN-GRU") & (metrics_df["scope"] == "horizon")
    ].set_index("horizon")
    np_h = metrics_df[
        (metrics_df["model"] == "NeuralProphet") & (metrics_df["scope"] == "horizon")
    ].set_index("horizon")

    for h in range(1, FORECAST_HORIZON + 1):
        label = f"H{h:02d}"
        c_row = cnn_h.loc[label]
        n_row = np_h.loc[label]
        print(
            f"{label:<8} "
            f"{c_row['mae_mw']:>11.2f} {n_row['mae_mw']:>11.2f} "
            f"{c_row['rmse_mw']:>11.2f} {n_row['rmse_mw']:>11.2f} "
            f"{c_row['mape_pct']:>9.2f}% {n_row['mape_pct']:>9.2f}%"
        )

    print("-" * 84)
    print(f"Saved comparison metrics CSV    : {metrics_csv_path}")
    print(f"Saved comparison predictions CSV: {predictions_csv_path}")
    print("=" * 84)


def main() -> None:
    """Run fair rolling-origin evaluation comparing CNN-GRU and NeuralProphet on test data."""
    device = torch.device("cpu")

    cnn_model_path = PROJECT_ROOT / "saved_models" / "cnn_gru_model.pth"
    np_model_path = PROJECT_ROOT / "saved_models" / "neuralprophet_model"

    test_prepared_path = (
        PROJECT_ROOT / "dataset" / "processed" / "PJME_test_prepared.csv"
    )
    np_test_csv_path = (
        PROJECT_ROOT / "dataset" / "processed" / "PJME_neuralprophet_test.csv"
    )
    cnn_preds_csv_path = (
        PROJECT_ROOT / "outputs" / "cnn_gru_test_predictions.csv"
    )

    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    metrics_out_path = outputs_dir / "model_comparison_test_metrics.csv"
    predictions_out_path = outputs_dir / "model_comparison_test_predictions.csv"

    # 1. Load saved models onto CPU (read-only; never load checkpoint or retrain)
    _ = load_saved_cnn_gru_model(cnn_model_path, device)
    np_model = load_saved_np_model(np_model_path)

    # 2. Load existing CNN-GRU predictions and reconstruct exact rolling-origin timestamps
    cnn_preds_df, cnn_actual_mw, cnn_preds_mw = load_cnn_gru_predictions_csv(
        cnn_preds_csv_path
    )
    forecast_start_ts, target_ts, reconstructed_actual_mw = reconstruct_test_windows(
        test_prepared_path=test_prepared_path,
        expected_window_count=len(cnn_preds_df),
    )

    # Verify CNN-GRU actual MW values match the strictly observed PJME test values
    # (small float32 round-trip tolerance from scaled test.npz storage)
    if not np.allclose(cnn_actual_mw, reconstructed_actual_mw, rtol=1e-4, atol=0.1):
        max_diff = float(np.max(np.abs(cnn_actual_mw - reconstructed_actual_mw)))
        raise ValueError(
            f"CNN-GRU actual values do not match strictly observed PJME_test_prepared.csv "
            f"targets (max abs diff = {max_diff:.4f} MW)."
        )

    # 3. Generate NeuralProphet rolling-origin predictions and align on common origins
    common_mask, np_preds_mw, total_np_windows, np_test_df = (
        generate_neuralprophet_predictions(
            np_model=np_model,
            np_test_csv_path=np_test_csv_path,
            forecast_start_timestamps=forecast_start_ts,
        )
    )

    total_cnn_windows = len(cnn_preds_df)
    common_windows = int(np.count_nonzero(common_mask))
    excluded_cnn_windows = total_cnn_windows - common_windows

    # Keep only common forecast windows across both models
    common_window_indices = cnn_preds_df["window_index"].to_numpy(dtype=np.int64)[
        common_mask
    ]
    common_forecast_start_ts = forecast_start_ts[common_mask]
    common_target_ts = target_ts[common_mask]
    common_actual_mw = reconstructed_actual_mw[common_mask]
    common_cnn_actual_mw = cnn_actual_mw[common_mask]
    common_cnn_preds_mw = cnn_preds_mw[common_mask]

    # Verify actual load values match across CNN-GRU CSV, PJME_test_prepared.csv,
    # and PJME_neuralprophet_test.csv for every retained target timestamp
    if not np.isfinite(common_actual_mw).all() or not np.isfinite(common_cnn_preds_mw).all():
        raise ValueError("Retained CNN-GRU actuals or predictions contain non-finite values.")

    if not np.allclose(common_cnn_actual_mw, common_actual_mw, rtol=1e-4, atol=0.1):
        raise ValueError("Retained CNN-GRU actual values do not match reconstructed test actuals.")

    np_test_indexed = np_test_df.set_index("ds")["y"]
    flat_common_targets = pd.DatetimeIndex(common_target_ts.reshape(-1))
    if not flat_common_targets.isin(np_test_indexed.index).all():
        raise ValueError(
            "Some retained target timestamps are missing from PJME_neuralprophet_test.csv."
        )
    np_actual_mw = np_test_indexed.loc[flat_common_targets].to_numpy(
        dtype=np.float64
    ).reshape(common_actual_mw.shape)
    if not np.isfinite(np_actual_mw).all():
        raise ValueError(
            "PJME_neuralprophet_test.csv contains missing or non-finite actual values "
            "for retained common target timestamps."
        )
    if not np.allclose(np_actual_mw, common_actual_mw, rtol=1e-6, atol=1e-3):
        raise ValueError(
            "Actual load values in PJME_neuralprophet_test.csv do not match "
            "PJME_test_prepared.csv for retained common timestamps."
        )

    # 4. Compute metrics for both models using identical strictly observed ground-truth MW
    metrics_df = build_comparison_metrics_df(
        actual_mw=common_actual_mw,
        cnn_gru_preds_mw=common_cnn_preds_mw,
        np_preds_mw=np_preds_mw,
    )

    predictions_df = build_comparison_predictions_df(
        window_indices=common_window_indices,
        forecast_start_timestamps=common_forecast_start_ts,
        target_timestamps=common_target_ts,
        actual_mw=common_actual_mw,
        cnn_gru_preds_mw=common_cnn_preds_mw,
        np_preds_mw=np_preds_mw,
    )

    metrics_df.to_csv(metrics_out_path, index=False)
    predictions_df.to_csv(predictions_out_path, index=False)

    print_comparison_summary(
        metrics_df=metrics_df,
        total_cnn_windows=total_cnn_windows,
        total_np_windows=total_np_windows,
        common_windows=common_windows,
        excluded_cnn_windows=excluded_cnn_windows,
        first_common_ts=pd.Timestamp(common_forecast_start_ts[0]),
        last_common_ts=pd.Timestamp(common_forecast_start_ts[-1]),
        metrics_csv_path=metrics_out_path,
        predictions_csv_path=predictions_out_path,
    )


if __name__ == "__main__":
    main()
