"""Forecasting-based peak-demand identification using CNN-GRU 24-hour load predictions.

Scope note:
    This module is a forecasting-based peak-demand identification and monitoring
    component. It flags predicted high-demand hours relative to a historical
    training threshold (P90) for decision support only; it does not control the
    electricity grid or automatically shift actual electricity consumption.

Evaluation note (overlapping rolling-origin windows):
    Consecutive 24-hour rolling-origin forecast windows advance by 1 hour and
    therefore overlap. Total forecasted hourly points (windows * 24) represent
    all evaluated (forecast_origin, horizon_step) points across overlapping
    windows, not unique calendar timestamps.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORECAST_HORIZON = 24
PEAK_PERCENTILE = 90.0
TARGET_COLUMN = "PJME_MW"
FLAG_COLUMNS = (
    "Is_Observed_Target",
    "Is_Aggregated_Target",
    "Is_Aggregated",
    "Is_Interpolated",
)


def _coerce_bool_value(value: Any) -> Optional[bool]:
    """Convert a single valid boolean representation to bool, or return None if invalid."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return None
        if value == 1.0:
            return True
        if value == 0.0:
            return False
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
        return None
    return None


def parse_strict_bool_column(
    series: pd.Series, column_name: str, dataset_label: str
) -> np.ndarray:
    """Validate and parse a boolean flag column without calling .astype(bool) on strings."""
    if series.isna().any():
        missing_count = int(series.isna().sum())
        raise ValueError(
            f"[{dataset_label}] Boolean flag column '{column_name}' contains "
            f"{missing_count} missing value(s)."
        )

    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)

    parsed_values = [_coerce_bool_value(val) for val in series.tolist()]
    invalid_positions = [
        idx for idx, parsed in enumerate(parsed_values) if parsed is None
    ]
    if invalid_positions:
        sample_raw = [series.iloc[idx] for idx in invalid_positions[:5]]
        raise ValueError(
            f"[{dataset_label}] Column '{column_name}' contains unrecognized boolean "
            f"value(s): {sample_raw}."
        )

    return np.array(parsed_values, dtype=bool)


def load_strict_prepared_dataset(
    csv_path: Path, dataset_label: str
) -> pd.DataFrame:
    """Load a prepared dataset with strict timestamp, numeric load, and flag validation."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"[{dataset_label}] Prepared dataset not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)
    required_cols = {"Datetime", TARGET_COLUMN, "Is_Observed_Target"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"[{dataset_label}] Missing required column(s) in '{csv_path}': {sorted(missing_cols)}"
        )

    if df.empty:
        raise ValueError(f"[{dataset_label}] Dataset is empty: {csv_path}")

    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    if df["Datetime"].isna().any():
        raise ValueError(
            f"[{dataset_label}] Column 'Datetime' in '{csv_path}' contains invalid timestamps."
        )
    if df["Datetime"].duplicated().any():
        raise ValueError(
            f"[{dataset_label}] Duplicate timestamps detected in '{csv_path}'."
        )

    # Detect non-null PJME_MW values that fail numeric conversion while keeping true NaNs
    raw_non_null_mask = df[TARGET_COLUMN].notna()
    numeric_load = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    bad_numeric_mask = raw_non_null_mask & numeric_load.isna()
    if bad_numeric_mask.any():
        bad_samples = df.loc[bad_numeric_mask, TARGET_COLUMN].head(5).tolist()
        raise ValueError(
            f"[{dataset_label}] Column '{TARGET_COLUMN}' in '{csv_path}' contains "
            f"{int(bad_numeric_mask.sum())} non-numeric value(s) (samples: {bad_samples})."
        )

    df = df.copy()
    df[TARGET_COLUMN] = numeric_load
    load_values = numeric_load.to_numpy(dtype=np.float64)

    # Strictly validate all available boolean indicator columns
    parsed_flags: Dict[str, np.ndarray] = {}
    for flag_col in FLAG_COLUMNS:
        if flag_col in df.columns:
            parsed_flags[flag_col] = parse_strict_bool_column(
                df[flag_col], flag_col, dataset_label
            )

    # Preserve strict observation filtering: observed, finite, not aggregated, not interpolated
    strictly_observed = parsed_flags["Is_Observed_Target"] & np.isfinite(load_values)
    if "Is_Aggregated_Target" in parsed_flags:
        strictly_observed &= ~parsed_flags["Is_Aggregated_Target"]
    if "Is_Aggregated" in parsed_flags:
        strictly_observed &= ~parsed_flags["Is_Aggregated"]
    if "Is_Interpolated" in parsed_flags:
        strictly_observed &= ~parsed_flags["Is_Interpolated"]

    df["strictly_observed"] = strictly_observed
    return df


def compute_training_peak_threshold(
    train_prepared_path: Path, percentile: float = PEAK_PERCENTILE
) -> Tuple[float, int]:
    """Compute the P90 peak-load threshold strictly from observed training PJME_MW values.

    Missing, aggregated, and interpolated records are explicitly excluded, and only
    the training split is used so no test-set information leaks into the threshold.
    """
    if (
        isinstance(percentile, bool)
        or not isinstance(percentile, (int, float))
        or not np.isfinite(percentile)
        or not (0.0 <= float(percentile) <= 100.0)
    ):
        raise ValueError(
            f"Percentile must be a finite number between 0 and 100, got {percentile!r}."
        )

    df = load_strict_prepared_dataset(train_prepared_path, "Training")
    observed_loads = df.loc[df["strictly_observed"], TARGET_COLUMN].to_numpy(
        dtype=np.float64
    )

    if len(observed_loads) == 0:
        raise ValueError(
            f"No strictly observed '{TARGET_COLUMN}' readings found in '{train_prepared_path}'."
        )

    if (observed_loads < 0).any():
        raise ValueError(
            f"Negative strictly observed '{TARGET_COLUMN}' values found in '{train_prepared_path}'."
        )

    # P90 threshold: 90th percentile of strictly observed training loads (MW)
    threshold_mw = float(np.percentile(observed_loads, float(percentile)))
    if not np.isfinite(threshold_mw):
        raise ValueError("Computed P90 peak threshold is non-finite.")

    return threshold_mw, int(len(observed_loads))


def load_cnn_gru_comparison_predictions(
    comparison_csv_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Load and validate CNN-GRU predictions, actuals, and timestamps from comparison CSV."""
    if not comparison_csv_path.exists():
        raise FileNotFoundError(
            f"Comparison predictions CSV not found: {comparison_csv_path}"
        )

    df = pd.read_csv(comparison_csv_path)
    if df.empty:
        raise ValueError(f"Comparison predictions CSV is empty: {comparison_csv_path}")

    target_ts_cols = [f"target_timestamp_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    actual_cols = [f"actual_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    cnn_pred_cols = [f"cnn_gru_pred_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]

    required_cols = [
        "window_index",
        "forecast_start_timestamp",
        *target_ts_cols,
        *actual_cols,
        *cnn_pred_cols,
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in '{comparison_csv_path}': {missing_cols}"
        )

    raw_window_index = df["window_index"]
    if raw_window_index.isna().any():
        raise ValueError(
            f"Column 'window_index' in '{comparison_csv_path}' contains missing values."
        )
    if pd.api.types.is_bool_dtype(raw_window_index):
        raise ValueError(
            f"Column 'window_index' in '{comparison_csv_path}' contains boolean values; expected integers."
        )

    numeric_window_index = pd.to_numeric(raw_window_index, errors="coerce")
    if numeric_window_index.isna().any():
        raise ValueError(
            f"Column 'window_index' in '{comparison_csv_path}' contains non-numeric values."
        )

    if pd.api.types.is_integer_dtype(numeric_window_index):
        validated_window_index = numeric_window_index.to_numpy(dtype=np.int64)
    else:
        window_float = numeric_window_index.to_numpy(dtype=np.float64)
        if not np.isfinite(window_float).all():
            raise ValueError(
                f"Column 'window_index' in '{comparison_csv_path}' contains NaN or infinite values."
            )
        if not np.all(np.trunc(window_float) == window_float):
            raise ValueError(
                f"Column 'window_index' in '{comparison_csv_path}' contains fractional values; "
                "every window_index must be an integer."
            )
        validated_window_index = window_float.astype(np.int64)

    if pd.Series(validated_window_index).duplicated().any():
        raise ValueError(
            f"Column 'window_index' in '{comparison_csv_path}' contains duplicate values."
        )

    forecast_origins = pd.to_datetime(df["forecast_start_timestamp"], errors="coerce")
    if forecast_origins.isna().any():
        raise ValueError(
            f"Column 'forecast_start_timestamp' in '{comparison_csv_path}' contains invalid timestamps."
        )
    if forecast_origins.duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found in 'forecast_start_timestamp' in '{comparison_csv_path}'."
        )

    # Verify each horizon timestamp matches forecast_start_timestamp + (h - 1) hours
    target_ts_df = pd.DataFrame(index=df.index)
    for step_idx, col in enumerate(target_ts_cols):
        parsed_ts = pd.to_datetime(df[col], errors="coerce")
        if parsed_ts.isna().any():
            raise ValueError(f"Column '{col}' contains missing or invalid timestamps.")
        expected_ts = forecast_origins + pd.Timedelta(hours=step_idx)
        if not (parsed_ts == expected_ts).all():
            raise ValueError(
                f"Target timestamp alignment error in '{col}': expected "
                f"forecast_start_timestamp + {step_idx} hour(s)."
            )
        target_ts_df[col] = parsed_ts

    actual_mw = df[actual_cols].to_numpy(dtype=np.float64)
    predicted_mw = df[cnn_pred_cols].to_numpy(dtype=np.float64)

    if not np.isfinite(actual_mw).all():
        raise ValueError(
            f"Non-finite actual load values found in '{comparison_csv_path}'."
        )
    if not np.isfinite(predicted_mw).all():
        raise ValueError(
            f"Non-finite CNN-GRU predicted values found in '{comparison_csv_path}'."
        )

    df = df.copy()
    df["window_index"] = validated_window_index
    df["forecast_start_timestamp"] = forecast_origins
    return df, target_ts_df, actual_mw, predicted_mw


def verify_actual_alignment_with_test_set(
    test_prepared_path: Path,
    target_ts_df: pd.DataFrame,
    actual_mw: np.ndarray,
) -> None:
    """Validate that actual_h01..h24 match strictly observed PJME_test_prepared.csv values."""
    test_df = load_strict_prepared_dataset(test_prepared_path, "Test")
    test_indexed = test_df.set_index("Datetime")

    flat_targets = pd.DatetimeIndex(target_ts_df.to_numpy().reshape(-1))
    missing_targets = flat_targets.difference(test_indexed.index)
    if len(missing_targets) > 0:
        raise ValueError(
            f"{len(missing_targets)} target timestamp(s) missing from '{test_prepared_path}'."
        )

    matched = test_indexed.loc[flat_targets]
    if not matched["strictly_observed"].all():
        bad_count = int((~matched["strictly_observed"]).sum())
        raise ValueError(
            f"{bad_count} target timestamp(s) in '{test_prepared_path}' are not strictly observed."
        )

    expected_mw = matched[TARGET_COLUMN].to_numpy(dtype=np.float64).reshape(actual_mw.shape)
    if not np.allclose(actual_mw, expected_mw, rtol=1e-6, atol=1e-3):
        max_diff = float(np.max(np.abs(actual_mw - expected_mw)))
        raise ValueError(
            f"Actual-target alignment mismatch against '{test_prepared_path}' "
            f"(max abs diff = {max_diff:.6f} MW)."
        )


def build_peak_detection_dataframe(
    comparison_df: pd.DataFrame,
    target_ts_df: pd.DataFrame,
    actual_mw: np.ndarray,
    predicted_mw: np.ndarray,
    peak_threshold_mw: float,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Classify predicted/actual peak hours (>= P90) and build window-level detection CSV."""
    # Peak-demand binary classification: load >= P90 threshold
    predicted_is_peak = predicted_mw >= peak_threshold_mw
    actual_is_peak = actual_mw >= peak_threshold_mw
    abs_error_mw = np.abs(predicted_mw - actual_mw)

    # Per-window peak-hour counts and maximum load (MW) across the 24-hour horizon
    predicted_peak_hour_count = predicted_is_peak.sum(axis=1).astype(np.int64)
    actual_peak_hour_count = actual_is_peak.sum(axis=1).astype(np.int64)
    predicted_max_load_mw = predicted_mw.max(axis=1)
    actual_max_load_mw = actual_mw.max(axis=1)

    columns: Dict[str, Any] = {
        "window_index": comparison_df["window_index"].to_numpy(dtype=np.int64),
        "forecast_start_timestamp": comparison_df["forecast_start_timestamp"],
        "peak_threshold_mw": np.full(len(comparison_df), peak_threshold_mw, dtype=np.float64),
        "predicted_peak_hour_count": predicted_peak_hour_count,
        "actual_peak_hour_count": actual_peak_hour_count,
        "predicted_max_load_mw": predicted_max_load_mw,
        "actual_max_load_mw": actual_max_load_mw,
    }

    for step_idx in range(FORECAST_HORIZON):
        col = f"target_timestamp_h{step_idx + 1:02d}"
        columns[col] = target_ts_df[col]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"actual_h{step_idx + 1:02d}"] = actual_mw[:, step_idx]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"predicted_h{step_idx + 1:02d}"] = predicted_mw[:, step_idx]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"abs_error_h{step_idx + 1:02d}"] = abs_error_mw[:, step_idx]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"predicted_is_peak_h{step_idx + 1:02d}"] = predicted_is_peak[:, step_idx]

    for step_idx in range(FORECAST_HORIZON):
        columns[f"actual_is_peak_h{step_idx + 1:02d}"] = actual_is_peak[:, step_idx]

    return pd.DataFrame(columns), predicted_is_peak, actual_is_peak


def compute_peak_detection_summary(
    peak_threshold_mw: float,
    training_observed_count: int,
    predicted_is_peak: np.ndarray,
    actual_is_peak: np.ndarray,
) -> pd.DataFrame:
    """Compute overall confusion matrix and classification metrics for peak detection."""
    total_windows = int(predicted_is_peak.shape[0])
    total_hourly_points = int(predicted_is_peak.size)

    # Confusion matrix counts across all (window, horizon) hourly points
    tp = int(np.sum(predicted_is_peak & actual_is_peak))
    fp = int(np.sum(predicted_is_peak & ~actual_is_peak))
    fn = int(np.sum(~predicted_is_peak & actual_is_peak))
    tn = int(np.sum(~predicted_is_peak & ~actual_is_peak))

    if tp + fp + fn + tn != total_hourly_points:
        raise RuntimeError("Confusion matrix counts do not sum to total hourly points.")

    predicted_peak_hour_count = tp + fp
    actual_peak_hour_count = tp + fn

    # Precision, Recall, F1-score, and Accuracy with safe zero-division guards
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1_score = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    accuracy = float((tp + tn) / total_hourly_points) if total_hourly_points > 0 else 0.0

    summary_row = {
        "peak_threshold_mw": peak_threshold_mw,
        "percentile": PEAK_PERCENTILE,
        "training_observed_count": training_observed_count,
        "total_windows": total_windows,
        "total_hourly_points": total_hourly_points,
        "predicted_peak_hour_count": predicted_peak_hour_count,
        "actual_peak_hour_count": actual_peak_hour_count,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "accuracy": accuracy,
    }
    return pd.DataFrame([summary_row])


def print_peak_detection_summary(
    summary_df: pd.DataFrame,
    detailed_csv_path: Path,
    metrics_csv_path: Path,
) -> None:
    """Print peak-load detection threshold, confusion counts, and classification metrics."""
    row = summary_df.iloc[0]
    print("=" * 76)
    print("CNN-GRU PEAK-LOAD DETECTION SUMMARY (P90 TRAINING THRESHOLD)")
    print("=" * 76)
    print(f"Peak threshold (P90, train)   : {row['peak_threshold_mw']:.4f} MW")
    print(f"Training observed samples     : {int(row['training_observed_count'])}")
    print(f"Forecast windows evaluated    : {int(row['total_windows'])}")
    print(f"Total hourly forecast points  : {int(row['total_hourly_points'])}")
    print(
        "Note: Hourly forecast points come from overlapping rolling-origin "
        "24-hour windows and do not represent unique calendar hours."
    )
    print("-" * 76)
    print(f"Predicted peak-hour count     : {int(row['predicted_peak_hour_count'])}")
    print(f"Actual peak-hour count        : {int(row['actual_peak_hour_count'])}")
    print(f"True Positives  (TP)          : {int(row['true_positives'])}")
    print(f"False Positives (FP)          : {int(row['false_positives'])}")
    print(f"False Negatives (FN)          : {int(row['false_negatives'])}")
    print(f"True Negatives  (TN)          : {int(row['true_negatives'])}")
    print("-" * 76)
    print(f"Precision                     : {row['precision']:.4f}")
    print(f"Recall                        : {row['recall']:.4f}")
    print(f"F1-score                      : {row['f1_score']:.4f}")
    print(f"Accuracy                      : {row['accuracy']:.4f}")
    print("-" * 76)
    print(f"Saved detailed detection CSV  : {detailed_csv_path}")
    print(f"Saved summary metrics CSV     : {metrics_csv_path}")
    print("=" * 76)


def main() -> None:
    """Run forecasting-based peak-load detection on existing CNN-GRU test forecasts."""
    train_prepared_path = (
        PROJECT_ROOT / "dataset" / "processed" / "PJME_train_prepared.csv"
    )
    test_prepared_path = (
        PROJECT_ROOT / "dataset" / "processed" / "PJME_test_prepared.csv"
    )
    comparison_preds_path = (
        PROJECT_ROOT / "outputs" / "model_comparison_test_predictions.csv"
    )

    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    detailed_out_path = outputs_dir / "peak_load_detection.csv"
    metrics_out_path = outputs_dir / "peak_load_detection_metrics.csv"

    # 1. Compute P90 threshold strictly from observed training loads
    peak_threshold_mw, training_observed_count = compute_training_peak_threshold(
        train_prepared_path=train_prepared_path,
        percentile=PEAK_PERCENTILE,
    )

    # 2. Load CNN-GRU test predictions & actuals and verify timestamp/target alignment
    comparison_df, target_ts_df, actual_mw, predicted_mw = (
        load_cnn_gru_comparison_predictions(comparison_preds_path)
    )
    verify_actual_alignment_with_test_set(
        test_prepared_path=test_prepared_path,
        target_ts_df=target_ts_df,
        actual_mw=actual_mw,
    )

    # 3. Perform hourly and per-window peak-demand classification
    detailed_df, predicted_is_peak, actual_is_peak = build_peak_detection_dataframe(
        comparison_df=comparison_df,
        target_ts_df=target_ts_df,
        actual_mw=actual_mw,
        predicted_mw=predicted_mw,
        peak_threshold_mw=peak_threshold_mw,
    )

    # 4. Compute overall peak-detection summary metrics
    summary_df = compute_peak_detection_summary(
        peak_threshold_mw=peak_threshold_mw,
        training_observed_count=training_observed_count,
        predicted_is_peak=predicted_is_peak,
        actual_is_peak=actual_is_peak,
    )

    detailed_df.to_csv(detailed_out_path, index=False)
    summary_df.to_csv(metrics_out_path, index=False)

    print_peak_detection_summary(
        summary_df=summary_df,
        detailed_csv_path=detailed_out_path,
        metrics_csv_path=metrics_out_path,
    )


if __name__ == "__main__":
    main()
