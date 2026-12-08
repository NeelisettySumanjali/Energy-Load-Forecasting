"""Advance 24-hour load-shifting recommendation generator from CNN-GRU peak forecasts.

Scope and interpretation:
    Recommendations are generated prior to `forecast_start_timestamp` (H01), so
    all 24 horizons (H01..H24) represent future target timestamps within the
    forecast window. Pairing a peak hour (e.g., H20) with a lower-demand hour
    earlier in the window (e.g., H04) represents valid advance scheduling.

    This module provides advisory temporal redistribution candidates only. It
    does not model a shiftable load quantity or calculate energy conservation,
    energy savings, actual MW shifted, or guaranteed peak reduction, and reports
    `predicted_load_gap_mw` and `destination_headroom_mw` solely as comparison
    indicators.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORECAST_HORIZON = 24
STATUS_RECOMMENDED = "recommended"
STATUS_UNMATCHED = "no_unique_offpeak_destination"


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


def parse_strict_bool_column(series: pd.Series, column_name: str) -> np.ndarray:
    """Validate and parse a boolean flag column without using .astype(bool) on strings."""
    if series.isna().any():
        raise ValueError(
            f"Boolean flag column '{column_name}' contains {int(series.isna().sum())} missing value(s)."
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
            f"Column '{column_name}' contains unrecognized boolean value(s): {sample_raw}."
        )

    return np.array(parsed_values, dtype=bool)


def parse_strict_int64_column(series: pd.Series, column_name: str) -> np.ndarray:
    """Validate a column as finite, non-boolean, non-fractional integers and return int64."""
    if series.isna().any():
        raise ValueError(f"Column '{column_name}' contains missing values.")
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(
            f"Column '{column_name}' contains boolean values; expected integers."
        )

    numeric_series = pd.to_numeric(series, errors="coerce")
    if numeric_series.isna().any():
        raise ValueError(f"Column '{column_name}' contains non-numeric values.")

    if pd.api.types.is_integer_dtype(numeric_series):
        return numeric_series.to_numpy(dtype=np.int64)

    float_vals = numeric_series.to_numpy(dtype=np.float64)
    if not np.isfinite(float_vals).all():
        raise ValueError(f"Column '{column_name}' contains NaN or infinite values.")
    if not np.all(np.trunc(float_vals) == float_vals):
        raise ValueError(
            f"Column '{column_name}' contains fractional values; expected integers."
        )

    return float_vals.astype(np.int64)


def load_peak_threshold_metric(metrics_csv_path: Path) -> float:
    """Load and validate the P90 threshold from outputs/peak_load_detection_metrics.csv."""
    if not metrics_csv_path.exists():
        raise FileNotFoundError(
            f"Peak detection metrics CSV not found: {metrics_csv_path}"
        )

    metrics_df = pd.read_csv(metrics_csv_path)
    if metrics_df.empty or "peak_threshold_mw" not in metrics_df.columns:
        raise ValueError(
            f"Missing 'peak_threshold_mw' or empty metrics CSV: {metrics_csv_path}"
        )

    threshold_vals = pd.to_numeric(metrics_df["peak_threshold_mw"], errors="coerce")
    if threshold_vals.isna().any() or not np.isfinite(threshold_vals.iloc[0]):
        raise ValueError(
            f"Invalid 'peak_threshold_mw' value in '{metrics_csv_path}'."
        )

    return float(threshold_vals.iloc[0])


def load_and_validate_peak_detection(
    detection_csv_path: Path, expected_threshold_mw: float
) -> Tuple[
    pd.DataFrame,
    np.ndarray,
    pd.DatetimeIndex,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Load outputs/peak_load_detection.csv and validate schema, timestamps, flags, and values."""
    if not detection_csv_path.exists():
        raise FileNotFoundError(
            f"Peak detection CSV not found: {detection_csv_path}"
        )

    df = pd.read_csv(detection_csv_path)
    if df.empty:
        raise ValueError(f"Peak detection CSV is empty: {detection_csv_path}")

    target_ts_cols = [f"target_timestamp_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    actual_cols = [f"actual_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    pred_cols = [f"predicted_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]
    is_peak_cols = [f"predicted_is_peak_h{h:02d}" for h in range(1, FORECAST_HORIZON + 1)]

    required_cols = [
        "window_index",
        "forecast_start_timestamp",
        "peak_threshold_mw",
        "predicted_peak_hour_count",
        *target_ts_cols,
        *actual_cols,
        *pred_cols,
        *is_peak_cols,
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in '{detection_csv_path}': {missing_cols}"
        )

    window_indices = parse_strict_int64_column(df["window_index"], "window_index")
    if pd.Series(window_indices).duplicated().any():
        raise ValueError(
            f"Duplicate values detected in 'window_index' in '{detection_csv_path}'."
        )

    pred_peak_counts = parse_strict_int64_column(
        df["predicted_peak_hour_count"], "predicted_peak_hour_count"
    )
    if (pred_peak_counts < 0).any() or (pred_peak_counts > FORECAST_HORIZON).any():
        raise ValueError(
            f"Invalid 'predicted_peak_hour_count' outside [0, {FORECAST_HORIZON}]."
        )

    forecast_origins = pd.to_datetime(df["forecast_start_timestamp"], errors="coerce")
    if forecast_origins.isna().any():
        raise ValueError(
            f"Invalid timestamps in 'forecast_start_timestamp' in '{detection_csv_path}'."
        )
    if forecast_origins.duplicated().any():
        raise ValueError(
            f"Duplicate timestamps in 'forecast_start_timestamp' in '{detection_csv_path}'."
        )

    # Validate horizon target timestamps match forecast_start_timestamp + (h - 1) hours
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

    threshold_series = pd.to_numeric(df["peak_threshold_mw"], errors="coerce")
    if threshold_series.isna().any() or not np.isfinite(threshold_series.to_numpy()).all():
        raise ValueError("Column 'peak_threshold_mw' contains missing or non-finite values.")
    if not np.allclose(
        threshold_series.to_numpy(dtype=np.float64),
        expected_threshold_mw,
        rtol=1e-9,
        atol=1e-6,
    ):
        raise ValueError(
            "Column 'peak_threshold_mw' in peak_load_detection.csv does not match "
            "peak_load_detection_metrics.csv."
        )

    actual_mw = df[actual_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    predicted_mw = df[pred_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(actual_mw).all() or not np.isfinite(predicted_mw).all():
        raise ValueError(
            f"Non-finite actual or predicted MW values found in '{detection_csv_path}'."
        )

    predicted_is_peak = np.column_stack(
        [parse_strict_bool_column(df[col], col) for col in is_peak_cols]
    )

    # Validation check 1: True count across predicted_is_peak_h01..h24 == predicted_peak_hour_count
    computed_peak_counts = predicted_is_peak.sum(axis=1).astype(np.int64)
    if not np.array_equal(computed_peak_counts, pred_peak_counts):
        mismatch_rows = np.flatnonzero(computed_peak_counts != pred_peak_counts)[:5].tolist()
        raise ValueError(
            f"Mismatch between sum(predicted_is_peak_h01..h24) and "
            f"'predicted_peak_hour_count' at row(s): {mismatch_rows}."
        )

    # Confirm boolean peak flags match predicted_mw >= P90 threshold
    expected_is_peak = predicted_mw >= expected_threshold_mw
    if not np.array_equal(predicted_is_peak, expected_is_peak):
        raise ValueError(
            "Boolean flags in 'predicted_is_peak_h01..h24' do not match "
            "predicted_mw >= peak_threshold_mw."
        )

    return (
        df,
        window_indices,
        pd.DatetimeIndex(forecast_origins),
        target_ts_df,
        actual_mw,
        predicted_mw,
        predicted_is_peak,
    )


def generate_per_window_recommendations(
    window_indices: np.ndarray,
    forecast_origins: pd.DatetimeIndex,
    target_ts_df: pd.DataFrame,
    actual_mw: np.ndarray,
    predicted_mw: np.ndarray,
    predicted_is_peak: np.ndarray,
    peak_threshold_mw: float,
) -> pd.DataFrame:
    """Pair predicted peak hours 1-to-1 with distinct < P90 hours within each 24h window."""
    rows: List[Dict[str, Any]] = []
    target_ts_values = target_ts_df.to_numpy()

    # Sort windows chronologically so row order is deterministic
    chrono_order = np.argsort(forecast_origins.to_numpy())

    for row_idx in chrono_order:
        peak_mask = predicted_is_peak[row_idx]
        if not peak_mask.any():
            continue

        win_idx = int(window_indices[row_idx])
        origin_ts = forecast_origins[row_idx]
        win_preds = predicted_mw[row_idx]
        win_actuals = actual_mw[row_idx]
        win_ts = target_ts_values[row_idx]

        # Highest predicted peak first; tie-break by earliest horizon step
        peak_steps = sorted(
            [int(h) for h in np.flatnonzero(peak_mask)],
            key=lambda h: (-float(win_preds[h]), h),
        )
        # Lowest predicted off-peak (< P90) candidate first; tie-break by earliest horizon step
        offpeak_steps = sorted(
            [int(h) for h in np.flatnonzero(~peak_mask)],
            key=lambda h: (float(win_preds[h]), h),
        )

        num_pairable = min(len(peak_steps), len(offpeak_steps))

        for pair_idx, src_idx in enumerate(peak_steps):
            src_h_num = src_idx + 1
            src_ts = pd.Timestamp(win_ts[src_idx])
            src_pred = float(win_preds[src_idx])
            src_act = float(win_actuals[src_idx])

            if pair_idx < num_pairable:
                dst_idx = offpeak_steps[pair_idx]
                dst_h_num: Optional[int] = dst_idx + 1
                dst_h_label: Optional[str] = f"H{dst_h_num:02d}"
                dst_ts: Any = pd.Timestamp(win_ts[dst_idx])
                dst_pred: float = float(win_preds[dst_idx])
                dst_act: float = float(win_actuals[dst_idx])
                load_gap_mw: float = src_pred - dst_pred
                headroom_mw: float = peak_threshold_mw - dst_pred
                status = STATUS_RECOMMENDED
            else:
                # Retain unmatched peaks explicitly without reusing any destination hour
                dst_h_num = None
                dst_h_label = None
                dst_ts = pd.NaT
                dst_pred = np.nan
                dst_act = np.nan
                load_gap_mw = np.nan
                headroom_mw = np.nan
                status = STATUS_UNMATCHED

            rows.append(
                {
                    "window_index": win_idx,
                    "forecast_start_timestamp": origin_ts,
                    "source_horizon": f"H{src_h_num:02d}",
                    "source_horizon_num": src_h_num,
                    "source_timestamp": src_ts,
                    "source_predicted_mw": src_pred,
                    "source_actual_mw": src_act,
                    "destination_horizon": dst_h_label,
                    "destination_horizon_num": dst_h_num,
                    "destination_timestamp": dst_ts,
                    "destination_predicted_mw": dst_pred,
                    "destination_actual_mw": dst_act,
                    "peak_threshold_mw": peak_threshold_mw,
                    "predicted_load_gap_mw": load_gap_mw,
                    "destination_headroom_mw": headroom_mw,
                    "recommendation_status": status,
                }
            )

    if not rows:
        raise ValueError(
            "No predicted peak hours found in peak_load_detection.csv; "
            "cannot generate load-shifting recommendations."
        )

    detailed_df = pd.DataFrame(rows)
    detailed_df["destination_horizon_num"] = detailed_df[
        "destination_horizon_num"
    ].astype("Int64")
    return detailed_df


def apply_deduplication_priority(
    detailed_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Select one prioritized row per unique source_timestamp across overlapping windows.

    Priority per unique `source_timestamp`:
        1. Prefer `recommendation_status == "recommended"` over unmatched rows.
        2. Among preferred rows, retain the shortest forecast lead (smallest `source_horizon_num`).
        3. If no recommended row exists, retain the shortest-lead unmatched row.
    """
    working = detailed_df.copy()
    working["_status_rank"] = np.where(
        working["recommendation_status"] == STATUS_RECOMMENDED, 0, 1
    )

    # Sort so the first row per source_timestamp is the exact highest-priority choice
    prioritized_order = working.sort_values(
        by=["source_timestamp", "_status_rank", "source_horizon_num", "window_index"],
        ascending=[True, True, True, True],
    )
    selected_indices = prioritized_order.drop_duplicates(
        subset=["source_timestamp"], keep="first"
    ).index

    detailed_out = detailed_df.copy()
    detailed_out["is_selected_unique_recommendation"] = detailed_out.index.isin(
        selected_indices
    )

    unique_df = (
        detailed_out.loc[detailed_out["is_selected_unique_recommendation"]]
        .sort_values(by=["source_timestamp", "window_index"])
        .reset_index(drop=True)
    )
    return detailed_out, unique_df


def validate_recommendations(
    detailed_df: pd.DataFrame,
    unique_df: pd.DataFrame,
    peak_threshold_mw: float,
) -> None:
    """Run strict intra-window, alignment, indicator-recalculation, and deduplication checks."""
    # Check source timestamp alignment for all rows (recommended and unmatched)
    expected_src_ts = detailed_df["forecast_start_timestamp"] + pd.to_timedelta(
        detailed_df["source_horizon_num"] - 1, unit="h"
    )
    if not (detailed_df["source_timestamp"] == expected_src_ts).all():
        raise ValueError(
            "Source timestamp alignment failure: source_timestamp != "
            "forecast_start_timestamp + (source_horizon_num - 1) hours."
        )

    if not (detailed_df["source_predicted_mw"] >= peak_threshold_mw).all():
        raise ValueError(
            "Found source peak row with source_predicted_mw < peak_threshold_mw."
        )

    rec_mask = detailed_df["recommendation_status"] == STATUS_RECOMMENDED
    rec_df = detailed_df.loc[rec_mask]

    if not rec_df.empty:
        if (
            rec_df["destination_horizon_num"].isna().any()
            or rec_df["destination_timestamp"].isna().any()
            or not np.isfinite(rec_df["destination_predicted_mw"]).all()
            or not np.isfinite(rec_df["predicted_load_gap_mw"]).all()
            or not np.isfinite(rec_df["destination_headroom_mw"]).all()
        ):
            raise ValueError(
                "Recommended row(s) contain missing or non-finite destination/indicator values."
            )

        expected_dst_ts = rec_df["forecast_start_timestamp"] + pd.to_timedelta(
            rec_df["destination_horizon_num"].astype(np.int64) - 1, unit="h"
        )
        if not (rec_df["destination_timestamp"] == expected_dst_ts).all():
            raise ValueError(
                "Destination timestamp alignment failure: destination_timestamp != "
                "forecast_start_timestamp + (destination_horizon_num - 1) hours."
            )

        # Verify both timestamps belong to the same 24h forecast window and are distinct
        window_end_ts = rec_df["forecast_start_timestamp"] + pd.Timedelta(
            hours=FORECAST_HORIZON - 1
        )
        same_window_src = (
            rec_df["source_timestamp"] >= rec_df["forecast_start_timestamp"]
        ) & (rec_df["source_timestamp"] <= window_end_ts)
        same_window_dst = (
            rec_df["destination_timestamp"] >= rec_df["forecast_start_timestamp"]
        ) & (rec_df["destination_timestamp"] <= window_end_ts)
        if not (same_window_src.all() and same_window_dst.all()):
            raise ValueError(
                "Source or destination timestamp falls outside its forecast window."
            )

        if (rec_df["source_timestamp"] == rec_df["destination_timestamp"]).any() or (
            rec_df["source_horizon_num"]
            == rec_df["destination_horizon_num"].astype(np.int64)
        ).any():
            raise ValueError(
                "Found recommended row where source and destination hour/timestamp are identical."
            )

        # Verify no destination hour/timestamp is reused within any single window
        if rec_df.duplicated(subset=["window_index", "destination_horizon_num"]).any():
            raise ValueError(
                "Duplicate destination_horizon_num found within the same forecast window."
            )
        if rec_df.duplicated(subset=["window_index", "destination_timestamp"]).any():
            raise ValueError(
                "Duplicate destination_timestamp found within the same forecast window."
            )

        if not (rec_df["destination_predicted_mw"] < peak_threshold_mw).all():
            raise ValueError(
                "Found recommended destination hour with predicted load >= P90 threshold."
            )

        # Validation check 2: Recalculate comparison indicators and validate within tolerance
        recalc_gap = (
            rec_df["source_predicted_mw"].to_numpy(dtype=np.float64)
            - rec_df["destination_predicted_mw"].to_numpy(dtype=np.float64)
        )
        recalc_headroom = (
            peak_threshold_mw
            - rec_df["destination_predicted_mw"].to_numpy(dtype=np.float64)
        )
        if not np.allclose(
            rec_df["predicted_load_gap_mw"].to_numpy(dtype=np.float64),
            recalc_gap,
            rtol=1e-9,
            atol=1e-9,
        ):
            raise ValueError(
                "Recalculated 'predicted_load_gap_mw' failed tolerance verification."
            )
        if not np.allclose(
            rec_df["destination_headroom_mw"].to_numpy(dtype=np.float64),
            recalc_headroom,
            rtol=1e-9,
            atol=1e-9,
        ):
            raise ValueError(
                "Recalculated 'destination_headroom_mw' failed tolerance verification."
            )

    # Deduplication integrity checks
    selected_per_ts = detailed_df.groupby("source_timestamp")[
        "is_selected_unique_recommendation"
    ].sum()
    if not (selected_per_ts == 1).all():
        bad_ts = selected_per_ts[selected_per_ts != 1].head(5).to_dict()
        raise ValueError(
            "Each unique source_timestamp must have exactly one row with "
            f"is_selected_unique_recommendation == True; mismatches: {bad_ts}."
        )

    expected_unique_count = int(detailed_df["source_timestamp"].nunique())
    if len(unique_df) != expected_unique_count:
        raise ValueError(
            f"Deduplicated CSV row count ({len(unique_df)}) does not match unique "
            f"source_timestamp count ({expected_unique_count})."
        )
    if unique_df["source_timestamp"].duplicated().any():
        raise ValueError("Duplicate source_timestamp found in unique recommendations CSV.")

    expected_selected = (
        detailed_df.loc[
            detailed_df["is_selected_unique_recommendation"],
            ["source_timestamp", "window_index", "recommendation_status"],
        ]
        .sort_values(by=["source_timestamp", "window_index"])
        .reset_index(drop=True)
    )
    actual_selected = (
        unique_df[["source_timestamp", "window_index", "recommendation_status"]]
        .sort_values(by=["source_timestamp", "window_index"])
        .reset_index(drop=True)
    )
    if not expected_selected.equals(actual_selected):
        raise ValueError(
            "Unique recommendations DataFrame does not exactly match the selected "
            "rows in the detailed recommendations DataFrame."
        )

    recommended_ts_set = set(rec_df["source_timestamp"].tolist())
    unique_unmatched_ts = set(
        unique_df.loc[
            unique_df["recommendation_status"] == STATUS_UNMATCHED, "source_timestamp"
        ].tolist()
    )
    overlap_bad = recommended_ts_set & unique_unmatched_ts
    if overlap_bad:
        raise ValueError(
            f"Deduplication priority error: {len(overlap_bad)} source_timestamp(s) "
            "with available recommended pairs selected an unmatched row instead."
        )


def build_summary_dataframe(
    total_windows_evaluated: int,
    windows_with_predicted_peaks: int,
    peak_threshold_mw: float,
    detailed_df: pd.DataFrame,
    unique_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute summary statistics for per-window and deduplicated recommendations."""
    rec_all = detailed_df[detailed_df["recommendation_status"] == STATUS_RECOMMENDED]
    unmatched_all = detailed_df[detailed_df["recommendation_status"] == STATUS_UNMATCHED]

    rec_unique = unique_df[unique_df["recommendation_status"] == STATUS_RECOMMENDED]
    unmatched_unique = unique_df[unique_df["recommendation_status"] == STATUS_UNMATCHED]

    summary = {
        "peak_threshold_mw": peak_threshold_mw,
        "total_windows_evaluated": int(total_windows_evaluated),
        "windows_with_predicted_peaks": int(windows_with_predicted_peaks),
        "total_predicted_peak_hours": int(len(detailed_df)),
        "recommended_pairs_count": int(len(rec_all)),
        "unmatched_peak_hours_count": int(len(unmatched_all)),
        "unique_source_peak_timestamps": int(len(unique_df)),
        "unique_recommended_count": int(len(rec_unique)),
        "unique_unmatched_count": int(len(unmatched_unique)),
        "avg_predicted_load_gap_mw": (
            float(rec_all["predicted_load_gap_mw"].mean())
            if not rec_all.empty
            else np.nan
        ),
        "avg_destination_headroom_mw": (
            float(rec_all["destination_headroom_mw"].mean())
            if not rec_all.empty
            else np.nan
        ),
        "unique_avg_predicted_load_gap_mw": (
            float(rec_unique["predicted_load_gap_mw"].mean())
            if not rec_unique.empty
            else np.nan
        ),
        "unique_avg_destination_headroom_mw": (
            float(rec_unique["destination_headroom_mw"].mean())
            if not rec_unique.empty
            else np.nan
        ),
    }
    return pd.DataFrame([summary])


def print_recommendation_summary(
    summary_df: pd.DataFrame,
    detailed_path: Path,
    unique_path: Path,
    summary_path: Path,
) -> None:
    """Print advisory load-shifting summary and saved output paths."""
    row = summary_df.iloc[0]
    print("=" * 80)
    print("LOAD-SHIFTING RECOMMENDATIONS SUMMARY (ADVISORY 24H SCHEDULING)")
    print("=" * 80)
    print(f"Peak threshold (P90, train)          : {row['peak_threshold_mw']:.4f} MW")
    print(f"Total forecast windows evaluated     : {int(row['total_windows_evaluated'])}")
    print(f"Windows with >=1 predicted peak      : {int(row['windows_with_predicted_peaks'])}")
    print("-" * 80)
    print("Per-Window (Overlapping Rolling-Origin) Counts:")
    print(f"  Total predicted peak hours         : {int(row['total_predicted_peak_hours'])}")
    print(f"  Recommended 1-to-1 pairs           : {int(row['recommended_pairs_count'])}")
    print(f"  Unmatched peak hours               : {int(row['unmatched_peak_hours_count'])}")
    print(f"  Avg predicted load gap (indicator) : {row['avg_predicted_load_gap_mw']:.2f} MW")
    print(f"  Avg destination headroom (indic.)  : {row['avg_destination_headroom_mw']:.2f} MW")
    print("-" * 80)
    print("Deduplicated (Unique Source Timestamp) Counts:")
    print(f"  Unique source peak timestamps      : {int(row['unique_source_peak_timestamps'])}")
    print(f"  Unique recommended pairs           : {int(row['unique_recommended_count'])}")
    print(f"  Unique unmatched peak timestamps   : {int(row['unique_unmatched_count'])}")
    print(f"  Avg predicted load gap (indicator) : {row['unique_avg_predicted_load_gap_mw']:.2f} MW")
    print(f"  Avg destination headroom (indic.)  : {row['unique_avg_destination_headroom_mw']:.2f} MW")
    print("-" * 80)
    print(
        "Note: Load gap and headroom are comparison indicators only; no shiftable "
        "MW quantity, energy savings, or guaranteed peak reduction is claimed."
    )
    print(f"Saved detailed recommendations CSV   : {detailed_path}")
    print(f"Saved unique recommendations CSV     : {unique_path}")
    print(f"Saved recommendation summary CSV     : {summary_path}")
    print("=" * 80)


def main() -> None:
    """Generate, validate, and save advance 24-hour load-shifting recommendations."""
    outputs_dir = PROJECT_ROOT / "outputs"
    detection_csv_path = outputs_dir / "peak_load_detection.csv"
    detection_metrics_path = outputs_dir / "peak_load_detection_metrics.csv"

    detailed_out_path = outputs_dir / "load_shifting_recommendations.csv"
    unique_out_path = outputs_dir / "load_shifting_recommendations_unique.csv"
    summary_out_path = outputs_dir / "load_shifting_summary.csv"

    # 1. Load and validate existing peak-load detection inputs (read-only)
    peak_threshold_mw = load_peak_threshold_metric(detection_metrics_path)
    (
        detection_df,
        window_indices,
        forecast_origins,
        target_ts_df,
        actual_mw,
        predicted_mw,
        predicted_is_peak,
    ) = load_and_validate_peak_detection(detection_csv_path, peak_threshold_mw)

    # 2. Generate per-window 1-to-1 peak-to-offpeak scheduling pairs
    detailed_raw_df = generate_per_window_recommendations(
        window_indices=window_indices,
        forecast_origins=forecast_origins,
        target_ts_df=target_ts_df,
        actual_mw=actual_mw,
        predicted_mw=predicted_mw,
        predicted_is_peak=predicted_is_peak,
        peak_threshold_mw=peak_threshold_mw,
    )

    # 3. Apply deduplication priority per unique source_timestamp
    detailed_df, unique_df = apply_deduplication_priority(detailed_raw_df)

    # 4. Validate alignment, no-reuse, indicator recalculation, and deduplication rules
    validate_recommendations(
        detailed_df=detailed_df,
        unique_df=unique_df,
        peak_threshold_mw=peak_threshold_mw,
    )

    windows_with_peaks = int((predicted_is_peak.sum(axis=1) > 0).sum())
    summary_df = build_summary_dataframe(
        total_windows_evaluated=len(detection_df),
        windows_with_predicted_peaks=windows_with_peaks,
        peak_threshold_mw=peak_threshold_mw,
        detailed_df=detailed_df,
        unique_df=unique_df,
    )

    # Protect existing output files: refuse to overwrite if any target file already exists
    for out_path in (detailed_out_path, unique_out_path, summary_out_path):
        if out_path.exists():
            raise FileExistsError(
                f"Output file already exists and will not be overwritten: {out_path}"
            )

    outputs_dir.mkdir(parents=True, exist_ok=True)
    detailed_df.to_csv(detailed_out_path, index=False)
    unique_df.to_csv(unique_out_path, index=False)
    summary_df.to_csv(summary_out_path, index=False)

    print_recommendation_summary(
        summary_df=summary_df,
        detailed_path=detailed_out_path,
        unique_path=unique_out_path,
        summary_path=summary_out_path,
    )


if __name__ == "__main__":
    main()
