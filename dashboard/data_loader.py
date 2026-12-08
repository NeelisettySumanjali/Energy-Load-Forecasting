"""Cached CSV data-loading and validation layer for the Streamlit dashboard."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
import streamlit as st

# Resolve project root relative to this file (dashboard/data_loader.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FORECAST_HORIZON = 24

# Exact CSV file paths inside outputs/
MODEL_COMPARISON_METRICS_PATH = OUTPUTS_DIR / "model_comparison_with_baseline.csv"
MODEL_COMPARISON_PREDICTIONS_PATH = OUTPUTS_DIR / "model_comparison_test_predictions.csv"
SEASONAL_NAIVE_PREDICTIONS_PATH = OUTPUTS_DIR / "seasonal_naive_test_predictions.csv"
PEAK_DETECTION_METRICS_PATH = OUTPUTS_DIR / "peak_load_detection_metrics.csv"
PEAK_DETECTION_PATH = OUTPUTS_DIR / "peak_load_detection.csv"
LOAD_SHIFTING_SUMMARY_PATH = OUTPUTS_DIR / "load_shifting_summary.csv"
LOAD_SHIFTING_RECOMMENDATIONS_PATH = OUTPUTS_DIR / "load_shifting_recommendations.csv"
LOAD_SHIFTING_UNIQUE_PATH = OUTPUTS_DIR / "load_shifting_recommendations_unique.csv"
NEURALPROPHET_TRAINING_METRICS_PATH = OUTPUTS_DIR / "neuralprophet_training_metrics.csv"
CNN_GRU_TRAINING_METRICS_PATH = OUTPUTS_DIR / "cnn_gru_training_metrics.csv"

DATA_PATHS: Dict[str, Path] = {
    "model_comparison_metrics": MODEL_COMPARISON_METRICS_PATH,
    "model_comparison_predictions": MODEL_COMPARISON_PREDICTIONS_PATH,
    "seasonal_naive_predictions": SEASONAL_NAIVE_PREDICTIONS_PATH,
    "peak_detection_metrics": PEAK_DETECTION_METRICS_PATH,
    "peak_detection": PEAK_DETECTION_PATH,
    "load_shifting_summary": LOAD_SHIFTING_SUMMARY_PATH,
    "load_shifting_recommendations": LOAD_SHIFTING_RECOMMENDATIONS_PATH,
    "load_shifting_unique": LOAD_SHIFTING_UNIQUE_PATH,
    "neuralprophet_training_metrics": NEURALPROPHET_TRAINING_METRICS_PATH,
    "cnn_gru_training_metrics": CNN_GRU_TRAINING_METRICS_PATH,
}

TARGET_TS_COLS = [f"target_timestamp_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
ACTUAL_COLS = [f"actual_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
CNN_PRED_COLS = [f"cnn_gru_pred_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
NP_PRED_COLS = [f"neuralprophet_pred_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
NAIVE_PRED_COLS = [f"seasonal_naive_pred_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
PEAK_PRED_COLS = [f"predicted_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
PEAK_ABS_ERR_COLS = [f"abs_error_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
PEAK_PRED_FLAG_COLS = [f"predicted_is_peak_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
PEAK_ACT_FLAG_COLS = [f"actual_is_peak_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]


def _read_csv_with_schema(
    csv_path: Path, required_columns: Sequence[str], dataset_name: str
) -> pd.DataFrame:
    """Read a CSV in read-only mode and validate file existence, emptiness, and columns."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"[{dataset_name}] Required CSV file not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"[{dataset_name}] CSV file is empty: {csv_path}")

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"[{dataset_name}] Missing required column(s) in '{csv_path.name}': {missing_cols}"
        )

    return df


def _coerce_bool_value(value: Any) -> Optional[bool]:
    """Convert valid boolean representations to bool, returning None if unrecognized."""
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


def _parse_strict_bool_column(
    series: pd.Series, column_name: str, dataset_name: str
) -> pd.Series:
    """Validate and parse a boolean column without calling .astype(bool) on strings."""
    if series.isna().any():
        raise ValueError(
            f"[{dataset_name}] Boolean column '{column_name}' contains missing values."
        )

    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    parsed = [_coerce_bool_value(val) for val in series.tolist()]
    bad_indices = [idx for idx, val in enumerate(parsed) if val is None]
    if bad_indices:
        samples = [series.iloc[idx] for idx in bad_indices[:5]]
        raise ValueError(
            f"[{dataset_name}] Column '{column_name}' contains invalid boolean value(s): {samples}"
        )

    return pd.Series(parsed, index=series.index, dtype=bool)


def _parse_strict_int64_column(
    series: pd.Series, column_name: str, dataset_name: str, allow_na: bool = False
) -> pd.Series:
    """Validate an integer column cleanly and return int64 (or nullable Int64 if allow_na)."""
    if not allow_na and series.isna().any():
        raise ValueError(
            f"[{dataset_name}] Integer column '{column_name}' contains missing values."
        )
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(
            f"[{dataset_name}] Column '{column_name}' contains booleans instead of integers."
        )

    raw_non_null = series.notna()
    numeric_series = pd.to_numeric(series, errors="coerce")
    bad_numeric = raw_non_null & numeric_series.isna()
    if bad_numeric.any():
        raise ValueError(
            f"[{dataset_name}] Column '{column_name}' contains non-numeric values."
        )

    non_null_vals = numeric_series.dropna().to_numpy(dtype=np.float64)
    if not np.isfinite(non_null_vals).all():
        raise ValueError(
            f"[{dataset_name}] Column '{column_name}' contains infinite values."
        )
    if not np.all(np.trunc(non_null_vals) == non_null_vals):
        raise ValueError(
            f"[{dataset_name}] Column '{column_name}' contains fractional values; expected integers."
        )

    if allow_na:
        return numeric_series.astype("Int64")
    return numeric_series.astype(np.int64)


def _validate_and_parse_numeric_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    dataset_name: str,
    allow_na: bool = False,
) -> pd.DataFrame:
    """Convert numeric columns safely and reject non-numeric or non-finite values."""
    out = df.copy()
    for col in columns:
        raw_non_null = out[col].notna()
        numeric = pd.to_numeric(out[col], errors="coerce")
        if (raw_non_null & numeric.isna()).any():
            raise ValueError(
                f"[{dataset_name}] Column '{col}' contains non-numeric values."
            )
        if not allow_na:
            vals = numeric.to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(
                    f"[{dataset_name}] Column '{col}' contains NaN or infinite values."
                )
        else:
            non_null_vals = numeric.dropna().to_numpy(dtype=np.float64)
            if not np.isfinite(non_null_vals).all():
                raise ValueError(
                    f"[{dataset_name}] Column '{col}' contains infinite values."
                )
        out[col] = numeric.astype(np.float64)
    return out


def _parse_timestamp_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    dataset_name: str,
    allow_na: bool = False,
) -> pd.DataFrame:
    """Parse timestamp columns safely and raise clear errors on invalid values."""
    out = df.copy()
    for col in columns:
        raw_non_null = out[col].notna()
        parsed = pd.to_datetime(out[col], errors="coerce")
        if (raw_non_null & parsed.isna()).any():
            raise ValueError(
                f"[{dataset_name}] Column '{col}' contains invalid timestamp string(s)."
            )
        if not allow_na and parsed.isna().any():
            raise ValueError(
                f"[{dataset_name}] Column '{col}' contains missing timestamp(s)."
            )
        out[col] = parsed
    return out


def _validate_unique_window_keys(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Validate window_index and forecast_start_timestamp as unique, non-null keys."""
    out = df.copy()
    out["window_index"] = _parse_strict_int64_column(
        out["window_index"], "window_index", dataset_name
    )
    if out["window_index"].duplicated().any():
        raise ValueError(
            f"[{dataset_name}] Duplicate 'window_index' values detected."
        )

    out = _parse_timestamp_columns(out, ["forecast_start_timestamp"], dataset_name)
    if out["forecast_start_timestamp"].duplicated().any():
        raise ValueError(
            f"[{dataset_name}] Duplicate 'forecast_start_timestamp' values detected."
        )
    return out


@st.cache_data
def load_model_comparison_metrics() -> pd.DataFrame:
    """Load overall and H01-H24 metrics comparing Seasonal Naive, CNN-GRU, and NeuralProphet."""
    dataset_name = "model_comparison_with_baseline"
    required_cols = [
        "model",
        "scope",
        "horizon",
        "mae_mw",
        "rmse_mw",
        "mape_pct",
        "prediction_count",
        "mape_excluded_zero_count",
    ]
    df = _read_csv_with_schema(
        MODEL_COMPARISON_METRICS_PATH, required_cols, dataset_name
    )
    df = _validate_and_parse_numeric_columns(
        df, ["mae_mw", "rmse_mw", "mape_pct"], dataset_name
    )
    df["prediction_count"] = _parse_strict_int64_column(
        df["prediction_count"], "prediction_count", dataset_name
    )
    df["mape_excluded_zero_count"] = _parse_strict_int64_column(
        df["mape_excluded_zero_count"], "mape_excluded_zero_count", dataset_name
    )
    return df


@st.cache_data
def load_model_comparison_predictions() -> pd.DataFrame:
    """Load aligned test predictions for CNN-GRU and NeuralProphet along with actuals."""
    dataset_name = "model_comparison_test_predictions"
    required_cols = [
        "window_index",
        "forecast_start_timestamp",
        *TARGET_TS_COLS,
        *ACTUAL_COLS,
        *CNN_PRED_COLS,
        *NP_PRED_COLS,
    ]
    df = _read_csv_with_schema(
        MODEL_COMPARISON_PREDICTIONS_PATH, required_cols, dataset_name
    )
    df = _validate_unique_window_keys(df, dataset_name)
    df = _parse_timestamp_columns(df, TARGET_TS_COLS, dataset_name)
    df = _validate_and_parse_numeric_columns(
        df, [*ACTUAL_COLS, *CNN_PRED_COLS, *NP_PRED_COLS], dataset_name
    )
    return df


@st.cache_data
def load_seasonal_naive_predictions() -> pd.DataFrame:
    """Load 24-hour seasonal-naive baseline test predictions aligned to comparison windows."""
    dataset_name = "seasonal_naive_test_predictions"
    required_cols = [
        "window_index",
        "forecast_start_timestamp",
        *TARGET_TS_COLS,
        *ACTUAL_COLS,
        *NAIVE_PRED_COLS,
    ]
    df = _read_csv_with_schema(
        SEASONAL_NAIVE_PREDICTIONS_PATH, required_cols, dataset_name
    )
    df = _validate_unique_window_keys(df, dataset_name)
    df = _parse_timestamp_columns(df, TARGET_TS_COLS, dataset_name)
    df = _validate_and_parse_numeric_columns(
        df, [*ACTUAL_COLS, *NAIVE_PRED_COLS], dataset_name
    )
    return df


@st.cache_data
def load_combined_forecast_predictions() -> pd.DataFrame:
    """Load, cross-validate, and merge actuals plus all three models' 24h forecasts."""
    cmp_df = load_model_comparison_predictions()
    naive_df = load_seasonal_naive_predictions()

    if len(cmp_df) != len(naive_df):
        raise ValueError(
            "Row count mismatch between model_comparison_test_predictions.csv "
            f"({len(cmp_df)}) and seasonal_naive_test_predictions.csv ({len(naive_df)})."
        )

    merged = pd.merge(
        cmp_df,
        naive_df,
        on=["window_index", "forecast_start_timestamp"],
        how="inner",
        validate="one_to_one",
        suffixes=("_cmp", "_naive"),
    )

    if len(merged) != len(cmp_df):
        raise ValueError(
            "Key alignment mismatch when joining model comparison and seasonal-naive "
            f"predictions on (window_index, forecast_start_timestamp): expected {len(cmp_df)} "
            f"rows, matched {len(merged)} rows."
        )

    # Verify target timestamps and actual MW values match identically across all H01-H24
    for col in TARGET_TS_COLS:
        if not (merged[f"{col}_cmp"] == merged[f"{col}_naive"]).all():
            raise ValueError(
                f"Target timestamp mismatch between forecast CSVs in column '{col}'."
            )

    for col in ACTUAL_COLS:
        cmp_vals = merged[f"{col}_cmp"].to_numpy(dtype=np.float64)
        naive_vals = merged[f"{col}_naive"].to_numpy(dtype=np.float64)
        if not np.allclose(cmp_vals, naive_vals, rtol=1e-6, atol=1e-3):
            max_diff = float(np.max(np.abs(cmp_vals - naive_vals)))
            raise ValueError(
                f"Actual MW mismatch between forecast CSVs in column '{col}' "
                f"(max abs diff = {max_diff:.6f} MW)."
            )

    rename_map: Dict[str, str] = {}
    drop_cols: List[str] = []
    for col in [*TARGET_TS_COLS, *ACTUAL_COLS]:
        rename_map[f"{col}_cmp"] = col
        drop_cols.append(f"{col}_naive")

    combined = (
        merged.drop(columns=drop_cols)
        .rename(columns=rename_map)
        .sort_values(by=["window_index", "forecast_start_timestamp"])
        .reset_index(drop=True)
    )

    ordered_cols = [
        "window_index",
        "forecast_start_timestamp",
        *TARGET_TS_COLS,
        *ACTUAL_COLS,
        *CNN_PRED_COLS,
        *NP_PRED_COLS,
        *NAIVE_PRED_COLS,
    ]
    return combined[ordered_cols]


def get_forecast_window(df: pd.DataFrame, window_index: int) -> pd.Series:
    """Retrieve a single forecast window row by window_index without mutating df."""
    if "window_index" not in df.columns:
        raise ValueError("DataFrame does not contain required column 'window_index'.")
    if isinstance(window_index, bool) or not isinstance(window_index, (int, np.integer)):
        raise ValueError(f"window_index must be an integer, got {window_index!r}.")

    matches = df.loc[df["window_index"] == int(window_index)]
    if matches.empty:
        raise ValueError(f"Requested window_index {window_index} was not found.")
    if len(matches) > 1:
        raise ValueError(
            f"Duplicate rows found for window_index {window_index} ({len(matches)} rows)."
        )

    return matches.iloc[0].copy()


@st.cache_data
def load_peak_detection_metrics() -> pd.DataFrame:
    """Load overall CNN-GRU P90 peak-load detection summary metrics."""
    dataset_name = "peak_load_detection_metrics"
    int_cols = [
        "training_observed_count",
        "total_windows",
        "total_hourly_points",
        "predicted_peak_hour_count",
        "actual_peak_hour_count",
        "true_positives",
        "false_positives",
        "false_negatives",
        "true_negatives",
    ]
    float_cols = [
        "peak_threshold_mw",
        "percentile",
        "precision",
        "recall",
        "f1_score",
        "accuracy",
    ]
    df = _read_csv_with_schema(
        PEAK_DETECTION_METRICS_PATH, [*float_cols, *int_cols], dataset_name
    )
    df = _validate_and_parse_numeric_columns(df, float_cols, dataset_name)
    for col in int_cols:
        df[col] = _parse_strict_int64_column(df[col], col, dataset_name)
    return df


@st.cache_data
def load_peak_detection() -> pd.DataFrame:
    """Load per-window and hourly CNN-GRU peak-load detection results."""
    dataset_name = "peak_load_detection"
    int_cols = ["window_index", "predicted_peak_hour_count", "actual_peak_hour_count"]
    float_cols = [
        "peak_threshold_mw",
        "predicted_max_load_mw",
        "actual_max_load_mw",
        *ACTUAL_COLS,
        *PEAK_PRED_COLS,
        *PEAK_ABS_ERR_COLS,
    ]
    flag_cols = [*PEAK_PRED_FLAG_COLS, *PEAK_ACT_FLAG_COLS]
    required_cols = [
        "window_index",
        "forecast_start_timestamp",
        "peak_threshold_mw",
        "predicted_peak_hour_count",
        "actual_peak_hour_count",
        "predicted_max_load_mw",
        "actual_max_load_mw",
        *TARGET_TS_COLS,
        *ACTUAL_COLS,
        *PEAK_PRED_COLS,
        *PEAK_ABS_ERR_COLS,
        *flag_cols,
    ]
    df = _read_csv_with_schema(PEAK_DETECTION_PATH, required_cols, dataset_name)
    df = _validate_unique_window_keys(df, dataset_name)
    for col in ("predicted_peak_hour_count", "actual_peak_hour_count"):
        df[col] = _parse_strict_int64_column(df[col], col, dataset_name)
    df = _parse_timestamp_columns(df, TARGET_TS_COLS, dataset_name)
    df = _validate_and_parse_numeric_columns(df, float_cols, dataset_name)
    for col in flag_cols:
        df[col] = _parse_strict_bool_column(df[col], col, dataset_name)
    return df


@st.cache_data
def load_load_shifting_summary() -> pd.DataFrame:
    """Load summary counts and comparison indicators for load-shifting recommendations."""
    dataset_name = "load_shifting_summary"
    int_cols = [
        "total_windows_evaluated",
        "windows_with_predicted_peaks",
        "total_predicted_peak_hours",
        "recommended_pairs_count",
        "unmatched_peak_hours_count",
        "unique_source_peak_timestamps",
        "unique_recommended_count",
        "unique_unmatched_count",
    ]
    float_cols = [
        "peak_threshold_mw",
        "avg_predicted_load_gap_mw",
        "avg_destination_headroom_mw",
        "unique_avg_predicted_load_gap_mw",
        "unique_avg_destination_headroom_mw",
    ]
    df = _read_csv_with_schema(
        LOAD_SHIFTING_SUMMARY_PATH, [*int_cols, *float_cols], dataset_name
    )
    for col in int_cols:
        df[col] = _parse_strict_int64_column(df[col], col, dataset_name)
    df = _validate_and_parse_numeric_columns(
        df, ["peak_threshold_mw"], dataset_name, allow_na=False
    )
    df = _validate_and_parse_numeric_columns(
        df,
        [
            "avg_predicted_load_gap_mw",
            "avg_destination_headroom_mw",
            "unique_avg_predicted_load_gap_mw",
            "unique_avg_destination_headroom_mw",
        ],
        dataset_name,
        allow_na=True,
    )
    return df


def _load_and_validate_recommendations_csv(
    csv_path: Path, dataset_name: str, expect_unique_sources: bool = False
) -> pd.DataFrame:
    """Shared strict loader for per-window and unique load-shifting recommendations."""
    required_cols = [
        "window_index",
        "forecast_start_timestamp",
        "source_horizon",
        "source_horizon_num",
        "source_timestamp",
        "source_predicted_mw",
        "source_actual_mw",
        "destination_horizon",
        "destination_horizon_num",
        "destination_timestamp",
        "destination_predicted_mw",
        "destination_actual_mw",
        "peak_threshold_mw",
        "predicted_load_gap_mw",
        "destination_headroom_mw",
        "recommendation_status",
        "is_selected_unique_recommendation",
    ]
    df = _read_csv_with_schema(csv_path, required_cols, dataset_name)

    df["window_index"] = _parse_strict_int64_column(
        df["window_index"], "window_index", dataset_name
    )
    df["source_horizon_num"] = _parse_strict_int64_column(
        df["source_horizon_num"], "source_horizon_num", dataset_name
    )
    df["destination_horizon_num"] = _parse_strict_int64_column(
        df["destination_horizon_num"],
        "destination_horizon_num",
        dataset_name,
        allow_na=True,
    )

    df = _parse_timestamp_columns(
        df, ["forecast_start_timestamp", "source_timestamp"], dataset_name, allow_na=False
    )
    df = _parse_timestamp_columns(
        df, ["destination_timestamp"], dataset_name, allow_na=True
    )

    df = _validate_and_parse_numeric_columns(
        df,
        ["source_predicted_mw", "source_actual_mw", "peak_threshold_mw"],
        dataset_name,
        allow_na=False,
    )
    df = _validate_and_parse_numeric_columns(
        df,
        [
            "destination_predicted_mw",
            "destination_actual_mw",
            "predicted_load_gap_mw",
            "destination_headroom_mw",
        ],
        dataset_name,
        allow_na=True,
    )

    df["is_selected_unique_recommendation"] = _parse_strict_bool_column(
        df["is_selected_unique_recommendation"],
        "is_selected_unique_recommendation",
        dataset_name,
    )

    # Validate recommendation_status values strictly
    valid_statuses = {"recommended", "no_unique_offpeak_destination"}
    if df["recommendation_status"].isna().any():
        raise ValueError(
            f"[{dataset_name}] Column 'recommendation_status' contains missing values."
        )
    observed_statuses = set(df["recommendation_status"].astype(str).unique())
    unexpected_statuses = sorted(observed_statuses - valid_statuses)
    if unexpected_statuses:
        raise ValueError(
            f"[{dataset_name}] Unexpected value(s) in 'recommendation_status': "
            f"{unexpected_statuses}. Allowed: {sorted(valid_statuses)}."
        )

    # Validate forecast horizon numbers are within 1..24 and labels match H01..H24
    if (df["source_horizon_num"] < 1).any() or (
        df["source_horizon_num"] > FORECAST_HORIZON
    ).any():
        raise ValueError(
            f"[{dataset_name}] 'source_horizon_num' must be between 1 and {FORECAST_HORIZON}."
        )
    expected_src_labels = df["source_horizon_num"].map(lambda n: f"H{int(n):02d}")
    if (df["source_horizon"].isna()).any() or not (
        df["source_horizon"].astype(str) == expected_src_labels
    ).all():
        raise ValueError(
            f"[{dataset_name}] 'source_horizon' labels do not match 'source_horizon_num' (H01..H24)."
        )

    non_null_dst_nums = df["destination_horizon_num"].dropna()
    if (non_null_dst_nums < 1).any() or (
        non_null_dst_nums > FORECAST_HORIZON
    ).any():
        raise ValueError(
            f"[{dataset_name}] Non-null 'destination_horizon_num' must be between 1 and {FORECAST_HORIZON}."
        )

    # Validate that recommended rows have complete, valid destination fields and labels
    rec_mask = df["recommendation_status"] == "recommended"
    if rec_mask.any():
        rec_df = df.loc[rec_mask]
        if (
            rec_df["destination_horizon"].isna().any()
            or rec_df["destination_horizon_num"].isna().any()
            or rec_df["destination_timestamp"].isna().any()
            or rec_df["destination_predicted_mw"].isna().any()
            or rec_df["destination_actual_mw"].isna().any()
            or rec_df["predicted_load_gap_mw"].isna().any()
            or rec_df["destination_headroom_mw"].isna().any()
        ):
            raise ValueError(
                f"[{dataset_name}] Recommended rows contain unexpected missing destination values."
            )

        expected_dst_labels = rec_df["destination_horizon_num"].map(
            lambda n: f"H{int(n):02d}"
        )
        if not (rec_df["destination_horizon"].astype(str) == expected_dst_labels).all():
            raise ValueError(
                f"[{dataset_name}] Recommended rows have 'destination_horizon' labels "
                "not matching 'destination_horizon_num' (H01..H24)."
            )

    if expect_unique_sources and df["source_timestamp"].duplicated().any():
        raise ValueError(
            f"[{dataset_name}] Duplicate 'source_timestamp' values found in unique CSV."
        )

    return df


@st.cache_data
def load_load_shifting_recommendations() -> pd.DataFrame:
    """Load all per-window load-shifting recommendations across rolling-origin windows."""
    return _load_and_validate_recommendations_csv(
        LOAD_SHIFTING_RECOMMENDATIONS_PATH,
        "load_shifting_recommendations",
        expect_unique_sources=False,
    )


@st.cache_data
def load_load_shifting_recommendations_unique() -> pd.DataFrame:
    """Load deduplicated load-shifting recommendations (one per unique source_timestamp)."""
    return _load_and_validate_recommendations_csv(
        LOAD_SHIFTING_UNIQUE_PATH,
        "load_shifting_recommendations_unique",
        expect_unique_sources=True,
    )


@st.cache_data
def load_neuralprophet_training_metrics() -> pd.DataFrame:
    """Load NeuralProphet per-epoch training and optional validation/regularization metrics."""
    dataset_name = "neuralprophet_training_metrics"
    required_metric_cols = ["train_loss", "Loss"]
    optional_metric_cols = [
        "MAE",
        "RMSE",
        "Loss_val",
        "MAE_val",
        "RMSE_val",
        "reg_loss",
        "RegLoss",
        "RegLoss_val",
    ]
    df = _read_csv_with_schema(
        NEURALPROPHET_TRAINING_METRICS_PATH,
        ["epoch", *required_metric_cols],
        dataset_name,
    )
    df["epoch"] = _parse_strict_int64_column(df["epoch"], "epoch", dataset_name)
    df = _validate_and_parse_numeric_columns(
        df, required_metric_cols, dataset_name, allow_na=False
    )

    present_optional_cols = [col for col in optional_metric_cols if col in df.columns]
    if present_optional_cols:
        # Preserve legitimate NaNs while rejecting non-numeric or infinite values
        df = _validate_and_parse_numeric_columns(
            df, present_optional_cols, dataset_name, allow_na=True
        )
    return df


@st.cache_data
def load_cnn_gru_training_metrics() -> pd.DataFrame:
    """Load CNN-GRU continuation training and validation MSE metrics."""
    dataset_name = "cnn_gru_training_metrics"
    df = _read_csv_with_schema(
        CNN_GRU_TRAINING_METRICS_PATH,
        ["epoch", "train_loss", "validation_loss"],
        dataset_name,
    )
    df["epoch"] = _parse_strict_int64_column(df["epoch"], "epoch", dataset_name)
    df = _validate_and_parse_numeric_columns(
        df, ["train_loss", "validation_loss"], dataset_name
    )
    return df
