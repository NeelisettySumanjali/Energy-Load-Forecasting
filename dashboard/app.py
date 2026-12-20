"""Streamlit dashboard for Deep Time Series Forecasting for Energy Load Balancing.

Presents precomputed forecasting evaluations, 24-hour forecast window inspection,
P90 peak-load detection metrics, and retrospective advisory load-shifting
recommendations using the cached loaders in ``dashboard.data_loader`` and Plotly
figure builders in ``dashboard.charts``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.charts import (
    plot_cnn_gru_training_loss,
    plot_forecast_window_comparison,
    plot_horizon_mae_comparison,
    plot_horizon_mape_comparison,
    plot_horizon_peak_detection,
    plot_horizon_rmse_comparison,
    plot_neuralprophet_training_loss,
    plot_overall_model_comparison,
    plot_peak_confusion_matrix,
    plot_peak_detection_window,
    plot_recommendation_status_breakdown,
    plot_source_vs_destination_load,
)
from dashboard.data_loader import (
    get_forecast_window,
    load_cnn_gru_training_metrics,
    load_combined_forecast_predictions,
    load_load_shifting_recommendations,
    load_load_shifting_recommendations_unique,
    load_load_shifting_summary,
    load_model_comparison_metrics,
    load_neuralprophet_training_metrics,
    load_peak_detection,
    load_peak_detection_metrics,
)

SECTION_OPTIONS: tuple[str, ...] = (
    "Overview & Model Comparison",
    "24-Hour Forecast Explorer",
    "Peak-Load Detection",
    "Load-Shifting Recommendations",
)

MODEL_DISPLAY_ORDER: tuple[str, ...] = (
    "CNN-GRU",
    "Seasonal Naive",
    "NeuralProphet",
)

HORIZON_LABELS: tuple[str, ...] = tuple(f"h{idx:02d}" for idx in range(1, 25))


def _render_limitations_box(compact: bool = False) -> None:
    """Display mandatory scope and methodological limitations."""
    if compact:
        st.caption(
            "Scope & Limitations:\n"
            "- 19,818 common rolling-origin windows (840 CNN-GRU-only windows excluded)\n"
            "- 475,632 hourly points overlap across windows\n"
            "- CNN-GRU logs cover continuation epochs 30-36 only\n"
            "- Load-shifting is retrospective advisory only\n"
            "- Test actuals are historical evaluation labels"
        )
        return

    with st.expander("Methodological Scope & Result Limitations", expanded=True):
        st.markdown(
            """
            1. **Common 3-model comparison scope:** Evaluation metrics compare
               CNN-GRU, Seasonal Naive, and NeuralProphet on **19,818 common
               rolling-origin 24-hour windows**. The extra **840 CNN-GRU-only**
               edge windows are excluded so all three models are scored on identical
               forecast origins and target timestamps.
            2. **Overlapping hourly forecast points:** The **475,632** evaluated
               hourly points (`19,818 x 24`) are overlapping rolling-origin
               forecast points across horizons `H01`-`H24`, not unique calendar
               timestamps.
            3. **CNN-GRU training logs:** Saved CNN-GRU training metrics cover
               only continuation epochs **30-36**; epochs **1-29** were not logged.
            4. **Advisory load-shifting nature:** Load-shifting recommendations
               are **retrospective advisory suggestions**, not real-time grid-control
               actions. Load gaps and headroom metrics are comparison indicators
               only and do not claim actual MW shifted, energy savings, or
               guaranteed peak reduction.
            5. **Historical evaluation labels:** Actual test-period MW values
               and actual peak flags displayed alongside forecasts are historical
               evaluation labels and are not available when a live forecast is
               generated.
            """
        )


def _select_window_row(
    df: pd.DataFrame,
    key_prefix: str,
) -> pd.Series | None:
    """Provide consistent selection of a forecast window by index or start date."""
    if df.empty:
        st.warning("No forecast windows match the current filter criteria.")
        return None

    indexed_df = df.sort_values("window_index").reset_index(drop=True)
    valid_indices = indexed_df["window_index"].astype(int).tolist()
    valid_index_set = set(valid_indices)
    min_idx = int(valid_indices[0])
    max_idx = int(valid_indices[-1])

    col_mode, col_selector = st.columns([1, 2])
    with col_mode:
        selection_mode = st.radio(
            "Window selection mode",
            options=("Select by window_index", "Browse by forecast start date"),
            key=f"{key_prefix}_mode",
        )

    selected_window_index: int | None = None

    with col_selector:
        if selection_mode == "Select by window_index":
            candidate_idx = int(
                st.number_input(
                    f"Forecast window_index ({len(valid_indices):,} available)",
                    min_value=min_idx,
                    max_value=max_idx,
                    value=min_idx,
                    step=1,
                    key=f"{key_prefix}_window_num",
                )
            )
            if candidate_idx in valid_index_set:
                selected_window_index = candidate_idx
            else:
                nearest_idx = min(valid_indices, key=lambda idx: abs(idx - candidate_idx))
                st.info(
                    f"window_index {candidate_idx} is not in the active subset. "
                    f"Showing nearest available window_index {nearest_idx}."
                )
                selected_window_index = nearest_idx
        else:
            timestamps = pd.to_datetime(indexed_df["forecast_start_timestamp"])
            available_dates = sorted(timestamps.dt.date.unique().tolist())
            selected_date = st.date_input(
                "Forecast start date",
                value=available_dates[0],
                min_value=available_dates[0],
                max_value=available_dates[-1],
                key=f"{key_prefix}_date",
            )
            day_mask = timestamps.dt.date == selected_date
            day_rows = indexed_df.loc[day_mask]

            if day_rows.empty:
                st.info(
                    f"No matching windows start on {selected_date}. "
                    "Choose another date or switch to direct window_index input."
                )
                return None

            option_indices = day_rows["window_index"].astype(int).tolist()
            timestamp_map = dict(
                zip(
                    option_indices,
                    pd.to_datetime(day_rows["forecast_start_timestamp"]).dt.strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                )
            )
            selected_window_index = int(
                st.selectbox(
                    "Forecast origin (window_index | forecast_start_timestamp)",
                    options=option_indices,
                    format_func=lambda idx: f"window_index={idx} | {timestamp_map[idx]}",
                    key=f"{key_prefix}_day_select",
                )
            )

    return get_forecast_window(indexed_df, selected_window_index)


def _build_forecast_window_table(
    window_row: pd.Series, horizon_hours: int = 24
) -> pd.DataFrame:
    """Create a table for the selected forecast horizon."""
    if horizon_hours not in (3, 6, 9, 12, 24):
        raise ValueError("horizon_hours must be one of 3, 6, 9, 12, or 24.")

    rows: list[dict[str, object]] = []
    for horizon_num in range(1, horizon_hours + 1):
        suffix = f"h{horizon_num:02d}"
        actual_mw = float(window_row[f"actual_{suffix}"])
        cnn_mw = float(window_row[f"cnn_gru_pred_{suffix}"])
        naive_mw = float(window_row[f"seasonal_naive_pred_{suffix}"])
        np_mw = float(window_row[f"neuralprophet_pred_{suffix}"])
        rows.append(
            {
                "Horizon": f"H{horizon_num:02d}",
                "Target Timestamp": pd.Timestamp(
                    window_row[f"target_timestamp_{suffix}"]
                ).strftime("%Y-%m-%d %H:%M"),
                "Actual (MW)": round(actual_mw, 2),
                "CNN-GRU Pred (MW)": round(cnn_mw, 2),
                "Seasonal Naive Pred (MW)": round(naive_mw, 2),
                "NeuralProphet Pred (MW)": round(np_mw, 2),
                "CNN-GRU Abs Error (MW)": round(abs(cnn_mw - actual_mw), 2),
            }
        )
    return pd.DataFrame(rows)


def _compute_window_mae(
    window_row: pd.Series,
    pred_prefix: str,
    horizon_hours: int = 24,
) -> float:
    """Compute MAE for the selected forecast horizon."""
    if horizon_hours not in (3, 6, 9, 12, 24):
        raise ValueError("horizon_hours must be one of 3, 6, 9, 12, or 24.")

    selected_labels = HORIZON_LABELS[:horizon_hours]
    actuals = np.array(
        [float(window_row[f"actual_{h}"]) for h in selected_labels], dtype=float
    )
    preds = np.array(
        [float(window_row[f"{pred_prefix}_{h}"]) for h in selected_labels], dtype=float
    )
    return float(np.mean(np.abs(preds - actuals)))


def render_overview_section(
    metrics_df: pd.DataFrame,
    peak_metrics_df: pd.DataFrame,
    cnn_training_df: pd.DataFrame,
    np_training_df: pd.DataFrame,
) -> None:
    """Render Section 1: Overview & Model Comparison."""
    st.header("Overview & Model Comparison")
    st.markdown(
        "**Deep Time Series Forecasting for Energy Load Balancing** evaluates "
        "24-hour-ahead hourly electricity load forecasting across **CNN-GRU**, "
        "**Seasonal Naive**, and **NeuralProphet**, followed by P90 peak-load "
        "detection and retrospective advisory load-shifting analysis."
    )

    overall_df = metrics_df[metrics_df["scope"] == "overall"].copy()
    overall_df["model"] = pd.Categorical(
        overall_df["model"],
        categories=list(MODEL_DISPLAY_ORDER),
        ordered=True,
    )
    overall_df = overall_df.sort_values("model").reset_index(drop=True)

    best_mae_row = overall_df.loc[overall_df["mae_mw"].idxmin()]
    best_rmse_row = overall_df.loc[overall_df["rmse_mw"].idxmin()]
    best_mape_row = overall_df.loc[overall_df["mape_pct"].idxmin()]

    mae_winner = str(best_mae_row["model"])
    rmse_winner = str(best_rmse_row["model"])
    mape_winner = str(best_mape_row["model"])

    total_windows = int(peak_metrics_df.iloc[0]["total_windows"])
    total_points = int(peak_metrics_df.iloc[0]["total_hourly_points"])

    if mae_winner == rmse_winner == mape_winner:
        st.success(
            f"**Best-Performing Model: {mae_winner}** — achieves the "
            f"lowest error on all three metrics across **{total_windows:,} common "
            f"rolling-origin windows** ({total_points:,} overlapping hourly forecast "
            f"points): **MAE {best_mae_row['mae_mw']:,.2f} MW**, "
            f"**RMSE {best_rmse_row['rmse_mw']:,.2f} MW**, and "
            f"**MAPE {best_mape_row['mape_pct']:.2f}%**."
        )
    else:
        st.info(
            f"**Lowest Error Models by Metric** across **{total_windows:,} common "
            f"rolling-origin windows** ({total_points:,} overlapping hourly forecast "
            f"points): **MAE**: {mae_winner} ({best_mae_row['mae_mw']:,.2f} MW), "
            f"**RMSE**: {rmse_winner} ({best_rmse_row['rmse_mw']:,.2f} MW), "
            f"**MAPE**: {mape_winner} ({best_mape_row['mape_pct']:.2f}%)."
        )

    kpi_cols = st.columns(len(overall_df) + 1)
    for col, (_, row) in zip(kpi_cols[:-1], overall_df.iterrows()):
        with col:
            st.metric(
                label=f"{row['model']} — Overall MAE",
                value=f"{row['mae_mw']:,.2f} MW",
                delta=f"RMSE {row['rmse_mw']:,.2f} MW | MAPE {row['mape_pct']:.2f}%",
                delta_color="off",
            )
    with kpi_cols[-1]:
        st.metric(
            label="Common Comparison Scope",
            value=f"{total_windows:,} windows",
            delta=f"{total_points:,} overlapping hours",
            delta_color="off",
        )

    display_table = overall_df[
        [
            "model",
            "mae_mw",
            "rmse_mw",
            "mape_pct",
            "prediction_count",
            "mape_excluded_zero_count",
        ]
    ].rename(
        columns={
            "model": "Model",
            "mae_mw": "MAE (MW)",
            "rmse_mw": "RMSE (MW)",
            "mape_pct": "MAPE (%)",
            "prediction_count": "Evaluated Points",
            "mape_excluded_zero_count": "Zero Actuals Excluded (MAPE)",
        }
    )
    st.dataframe(
        display_table.style.format(
            {
                "MAE (MW)": "{:,.2f}",
                "RMSE (MW)": "{:,.2f}",
                "MAPE (%)": "{:.2f}%",
                "Evaluated Points": "{:,}",
                "Zero Actuals Excluded (MAPE)": "{:,}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.plotly_chart(
        plot_overall_model_comparison(metrics_df),
        width="stretch",
    )

    st.subheader("24-Hour Horizon-Wise Error Comparison (H01-H24)")
    st.caption(
        "Each horizon H01 through H24 aggregates 19,818 rolling-origin test windows."
    )
    tab_mae, tab_rmse, tab_mape = st.tabs(
        ["MAE by Horizon", "RMSE by Horizon", "MAPE by Horizon"]
    )
    with tab_mae:
        st.plotly_chart(plot_horizon_mae_comparison(metrics_df), width="stretch")
    with tab_rmse:
        st.plotly_chart(plot_horizon_rmse_comparison(metrics_df), width="stretch")
    with tab_mape:
        st.plotly_chart(plot_horizon_mape_comparison(metrics_df), width="stretch")

    with st.expander("Model Training Loss History", expanded=False):
        if np_training_df.empty:
            np_epoch_note = "NeuralProphet epoch range unavailable."
        else:
            np_min_epoch = int(np_training_df["epoch"].min())
            np_max_epoch = int(np_training_df["epoch"].max())
            np_epoch_note = (
                f"NeuralProphet metrics cover epochs {np_min_epoch}-{np_max_epoch}."
            )
        st.caption(
            "Note: Saved CNN-GRU training logs record continuation epochs 30-36 only "
            f"(epochs 1-29 were not logged). {np_epoch_note}"
        )
        train_col1, train_col2 = st.columns(2)
        with train_col1:
            st.plotly_chart(
                plot_cnn_gru_training_loss(cnn_training_df),
                width="stretch",
            )
        with train_col2:
            st.plotly_chart(
                plot_neuralprophet_training_loss(np_training_df),
                width="stretch",
            )

    _render_limitations_box(compact=False)


def render_forecast_explorer_section(
    combined_df: pd.DataFrame,
    peak_metrics_df: pd.DataFrame,
) -> None:
    """Render Section 2: selectable Forecast Explorer."""
    st.header("Forecast Explorer")
    st.markdown(
        "Inspect a rolling-origin forecast window comparing **Actual Load** "
        "against **CNN-GRU**, **Seasonal Naive**, and **NeuralProphet** "
        "predictions. Choose to view the first 3, 6, 9, 12, or 24 forecast hours."
    )
    st.info(
        "Historical evaluation note: Actual load values shown in this explorer "
        "are historical evaluation labels and are not available when a live "
        "forecast is generated."
    )

    horizon_hours = st.selectbox(
        "Forecast Horizon",
        options=(3, 6, 9, 12, 24),
        index=4,
        format_func=lambda hours: f"{hours}-Hour Forecast",
        key="forecast_horizon_hours",
    )

    window_row = _select_window_row(combined_df, key_prefix="forecast_explorer")
    if window_row is None:
        return

    threshold_mw = float(peak_metrics_df.iloc[0]["peak_threshold_mw"])
    show_threshold = st.checkbox(
        f"Overlay P90 peak-load threshold ({threshold_mw:,.1f} MW)",
        value=True,
        key="forecast_show_p90",
    )

    window_idx = int(window_row["window_index"])
    forecast_start = pd.Timestamp(window_row["forecast_start_timestamp"]).strftime(
        "%Y-%m-%d %H:%M"
    )
    first_timestamp = pd.Timestamp(window_row["target_timestamp_h01"]).strftime(
        "%Y-%m-%d %H:%M"
    )
    final_suffix = f"h{horizon_hours:02d}"
    final_timestamp = pd.Timestamp(
        window_row[f"target_timestamp_{final_suffix}"]
    ).strftime("%Y-%m-%d %H:%M")

    selected_labels = HORIZON_LABELS[:horizon_hours]
    actual_vals = [float(window_row[f"actual_{h}"]) for h in selected_labels]
    cnn_mae = _compute_window_mae(window_row, "cnn_gru_pred", horizon_hours)
    naive_mae = _compute_window_mae(window_row, "seasonal_naive_pred", horizon_hours)
    np_mae = _compute_window_mae(window_row, "neuralprophet_pred", horizon_hours)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Selected window_index", f"{window_idx:,}")
    m2.metric("Forecast Origin", forecast_start)
    m3.metric(f"Actual Max ({horizon_hours}H)", f"{max(actual_vals):,.1f} MW")
    m4.metric("CNN-GRU Window MAE", f"{cnn_mae:,.1f} MW")
    m5.metric("Seasonal Naive / NP MAE", f"{naive_mae:,.1f} / {np_mae:,.1f}")

    st.caption(
        f"Forecast start timestamp: `{forecast_start}` | "
        f"Selected target span (`H01`-`H{horizon_hours:02d}`): "
        f"`{first_timestamp}` to `{final_timestamp}`"
    )

    fig = plot_forecast_window_comparison(
        window_row,
        peak_threshold_mw=threshold_mw if show_threshold else None,
        horizon_hours=horizon_hours,
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader(f"Hourly Horizon Breakdown (H01-H{horizon_hours:02d})")
    horizon_table = _build_forecast_window_table(
        window_row, horizon_hours=horizon_hours
    )
    st.dataframe(
        horizon_table.style.format(
            {
                "Actual (MW)": "{:,.2f}",
                "CNN-GRU Pred (MW)": "{:,.2f}",
                "Seasonal Naive Pred (MW)": "{:,.2f}",
                "NeuralProphet Pred (MW)": "{:,.2f}",
                "CNN-GRU Abs Error (MW)": "{:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_peak_detection_section(
    peak_metrics_df: pd.DataFrame,
    peak_df: pd.DataFrame,
) -> None:
    """Render Section 3: Peak-Load Detection."""
    st.header("Peak-Load Detection")
    st.markdown(
        "Evaluates binary peak-hour classification on CNN-GRU 24-hour forecasts "
        "using a **P90 threshold** derived strictly from observed training-period "
        "electricity load."
    )

    pm = peak_metrics_df.iloc[0]
    threshold_mw = float(pm["peak_threshold_mw"])
    percentile = float(pm["percentile"])
    training_count = int(pm["training_observed_count"])
    total_windows = int(pm["total_windows"])
    total_points = int(pm["total_hourly_points"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"P{int(percentile)} Threshold", f"{threshold_mw:,.1f} MW")
    c2.metric("Precision", f"{float(pm['precision']) * 100:.2f}%")
    c3.metric("Recall", f"{float(pm['recall']) * 100:.2f}%")
    c4.metric("F1-Score", f"{float(pm['f1_score']) * 100:.2f}%")
    c5.metric("Accuracy", f"{float(pm['accuracy']) * 100:.2f}%")

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("True Positives (TP)", f"{int(pm['true_positives']):,}")
    c7.metric("False Positives (FP)", f"{int(pm['false_positives']):,}")
    c8.metric("False Negatives (FN)", f"{int(pm['false_negatives']):,}")
    c9.metric("True Negatives (TN)", f"{int(pm['true_negatives']):,}")

    st.info(
        f"**Threshold & Scope Notes:** The **{threshold_mw:,.1f} MW** threshold "
        f"(P{int(percentile)}) was calculated strictly from **{training_count:,} "
        f"observed training-period records** (no test-set leakage). Evaluation spans "
        f"**{total_windows:,} windows** (**{total_points:,} overlapping forecast "
        f"points**, not unique calendar timestamps). Actual peak labels reflect "
        "historical evaluation outcomes unavailable at live forecast time."
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            plot_peak_confusion_matrix(peak_metrics_df),
            width="stretch",
        )
    with chart_col2:
        st.plotly_chart(
            plot_horizon_peak_detection(peak_df),
            width="stretch",
        )

    st.subheader("Inspect Window-Level Peak Detection")
    only_peak_windows = st.checkbox(
        "Filter to windows with at least one predicted or actual peak hour",
        value=True,
        key="peak_filter_checkbox",
    )
    filtered_peak_df = (
        peak_df[
            (peak_df["predicted_peak_hour_count"] > 0)
            | (peak_df["actual_peak_hour_count"] > 0)
        ]
        if only_peak_windows
        else peak_df
    )

    peak_window_row = _select_window_row(
        filtered_peak_df,
        key_prefix="peak_explorer",
    )
    if peak_window_row is None:
        return

    w_col1, w_col2, w_col3, w_col4 = st.columns(4)
    w_col1.metric(
        "Predicted Peak Hours",
        f"{int(peak_window_row['predicted_peak_hour_count'])} / 24",
    )
    w_col2.metric(
        "Actual Peak Hours",
        f"{int(peak_window_row['actual_peak_hour_count'])} / 24",
    )
    w_col3.metric(
        "Predicted Max Load",
        f"{float(peak_window_row['predicted_max_load_mw']):,.1f} MW",
    )
    w_col4.metric(
        "Actual Max Load",
        f"{float(peak_window_row['actual_max_load_mw']):,.1f} MW",
    )

    st.plotly_chart(
        plot_peak_detection_window(peak_window_row),
        width="stretch",
    )


def _format_recommendations_display(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a clean display DataFrame for recommendation records."""
    cols = [
        "window_index",
        "forecast_start_timestamp",
        "source_horizon",
        "source_timestamp",
        "source_predicted_mw",
        "source_actual_mw",
        "destination_horizon",
        "destination_timestamp",
        "destination_predicted_mw",
        "destination_actual_mw",
        "predicted_load_gap_mw",
        "destination_headroom_mw",
        "recommendation_status",
    ]
    display_df = df[cols].copy()
    display_df["forecast_start_timestamp"] = pd.to_datetime(
        display_df["forecast_start_timestamp"]
    ).dt.strftime("%Y-%m-%d %H:%M")
    display_df["source_timestamp"] = pd.to_datetime(
        display_df["source_timestamp"]
    ).dt.strftime("%Y-%m-%d %H:%M")
    dest_ts = pd.to_datetime(display_df["destination_timestamp"], errors="coerce")
    display_df["destination_timestamp"] = dest_ts.dt.strftime("%Y-%m-%d %H:%M").fillna(
        "-"
    )
    display_df["destination_horizon"] = display_df["destination_horizon"].fillna("-")
    return display_df.rename(
        columns={
            "window_index": "Window Index",
            "forecast_start_timestamp": "Forecast Start",
            "source_horizon": "Source Horizon",
            "source_timestamp": "Source Timestamp",
            "source_predicted_mw": "Source Pred (MW)",
            "source_actual_mw": "Source Actual (MW)",
            "destination_horizon": "Dest Horizon",
            "destination_timestamp": "Dest Timestamp",
            "destination_predicted_mw": "Dest Pred (MW)",
            "destination_actual_mw": "Dest Actual (MW)",
            "predicted_load_gap_mw": "Predicted Load Gap (MW)",
            "destination_headroom_mw": "Dest Headroom (MW)",
            "recommendation_status": "Status",
        }
    )


def render_load_shifting_section(
    summary_df: pd.DataFrame,
    unique_df: pd.DataFrame,
    all_df: pd.DataFrame,
) -> None:
    """Render Section 4: Load-Shifting Recommendations."""
    st.header("Load-Shifting Recommendations")
    st.warning(
        "**Advisory Interpretation & Limitations:** These recommendations are "
        "**retrospective advisory suggestions**, not real-time grid-control "
        "actions. `predicted_load_gap_mw` and `destination_headroom_mw` are "
        "**advisory comparison indicators only** — they do not measure or claim "
        "actual MW shifted, energy savings, or guaranteed peak reduction. "
        "Actual load columns represent historical evaluation labels unavailable "
        "when a live forecast is generated."
    )

    sm = summary_df.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Windows with Predicted Peaks",
        f"{int(sm['windows_with_predicted_peaks']):,} / {int(sm['total_windows_evaluated']):,}",
    )
    k2.metric(
        "Unique Peak Timestamps",
        f"{int(sm['unique_source_peak_timestamps']):,}",
        delta=(
            f"{int(sm['unique_recommended_count']):,} recommended | "
            f"{int(sm['unique_unmatched_count']):,} unmatched"
        ),
        delta_color="off",
    )
    k3.metric(
        "Per-Window Peak Records",
        f"{int(sm['total_predicted_peak_hours']):,}",
        delta=(
            f"{int(sm['recommended_pairs_count']):,} recommended | "
            f"{int(sm['unmatched_peak_hours_count']):,} unmatched"
        ),
        delta_color="off",
    )
    k4.metric(
        "Unique Avg Advisory Gap / Headroom",
        f"{float(sm['unique_avg_predicted_load_gap_mw']):,.1f} MW",
        delta=f"Headroom {float(sm['unique_avg_destination_headroom_mw']):,.1f} MW",
        delta_color="off",
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1.5, 1])
    with ctrl_col1:
        view_choice = st.radio(
            "Recommendation dataset view",
            options=(
                "Deduplicated Unique Source Timestamps",
                "All Per-Window Records (Overlapping Windows)",
            ),
            key="ls_view_choice",
        )
    with ctrl_col2:
        status_filter = st.selectbox(
            "Filter by recommendation_status",
            options=("All", "recommended", "no_unique_offpeak_destination"),
            key="ls_status_filter",
        )
    with ctrl_col3:
        max_table_rows = int(
            st.number_input(
                "Table row limit",
                min_value=10,
                max_value=500,
                value=100,
                step=25,
                key="ls_max_rows",
            )
        )

    is_unique_view = view_choice.startswith("Deduplicated")
    active_df = unique_df if is_unique_view else all_df
    filtered_df = (
        active_df
        if status_filter == "All"
        else active_df[active_df["recommendation_status"] == status_filter]
    )

    if is_unique_view:
        st.caption(
            f"Deduplicated view: **{len(active_df):,}** unique source peak "
            "timestamps (prioritizing `recommended` rows, then shortest forecast "
            "lead; unmatched peaks retained when no recommended pairing exists). "
            f"Matching current filter: **{len(filtered_df):,}** rows."
        )
    else:
        st.caption(
            f"Per-window view: **{len(active_df):,}** total predicted peak-hour "
            "records across overlapping 24-hour forecast windows. Matching current "
            f"filter: **{len(filtered_df):,}** rows."
        )

    if filtered_df.empty:
        st.info("No recommendation records match the selected status filter.")
        return

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            plot_recommendation_status_breakdown(filtered_df),
            width="stretch",
        )
    with chart_col2:
        try:
            scatter_fig = plot_source_vs_destination_load(filtered_df)
            st.plotly_chart(scatter_fig, width="stretch")
        except ValueError:
            st.info(
                "Source vs. destination scatter plot applies only to rows with "
                "`recommendation_status == 'recommended'`. Switch status filter to "
                "`All` or `recommended` to view paired destination loads."
            )

    st.subheader("Selected Recommendation Records")
    st.caption(
        f"Displaying the first {min(max_table_rows, len(filtered_df)):,} of "
        f"{len(filtered_df):,} filtered records."
    )
    table_df = _format_recommendations_display(filtered_df.head(max_table_rows))
    st.dataframe(
        table_df.style.format(
            {
                "Source Pred (MW)": "{:,.1f}",
                "Source Actual (MW)": "{:,.1f}",
                "Dest Pred (MW)": "{:,.1f}",
                "Dest Actual (MW)": "{:,.1f}",
                "Predicted Load Gap (MW)": "{:,.1f}",
                "Dest Headroom (MW)": "{:,.1f}",
            },
            na_rep="-",
        ),
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    """Run the Streamlit dashboard application."""
    st.set_page_config(
        page_title="Energy Load Forecasting Dashboard",
        layout="wide",
    )

    st.sidebar.title("Navigation")
    selected_section: str = st.sidebar.radio(
        "Go to section",
        options=SECTION_OPTIONS,
        key="nav_section",
    )
    st.sidebar.divider()
    _render_limitations_box(compact=True)

    try:
        metrics_df = load_model_comparison_metrics()
        peak_metrics_df = load_peak_detection_metrics()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Failed to load core evaluation metrics: {exc}")
        return

    if selected_section == "Overview & Model Comparison":
        try:
            cnn_training_df = load_cnn_gru_training_metrics()
            np_training_df = load_neuralprophet_training_metrics()
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Failed to load training history metrics: {exc}")
            return
        render_overview_section(
            metrics_df=metrics_df,
            peak_metrics_df=peak_metrics_df,
            cnn_training_df=cnn_training_df,
            np_training_df=np_training_df,
        )

    elif selected_section == "24-Hour Forecast Explorer":
        try:
            combined_df = load_combined_forecast_predictions()
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Failed to load forecast predictions: {exc}")
            return
        render_forecast_explorer_section(
            combined_df=combined_df,
            peak_metrics_df=peak_metrics_df,
        )

    elif selected_section == "Peak-Load Detection":
        try:
            peak_df = load_peak_detection()
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Failed to load peak-load detection data: {exc}")
            return
        render_peak_detection_section(
            peak_metrics_df=peak_metrics_df,
            peak_df=peak_df,
        )

    elif selected_section == "Load-Shifting Recommendations":
        try:
            summary_df = load_load_shifting_summary()
            unique_df = load_load_shifting_recommendations_unique()
            all_df = load_load_shifting_recommendations()
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Failed to load load-shifting recommendations: {exc}")
            return
        render_load_shifting_section(
            summary_df=summary_df,
            unique_df=unique_df,
            all_df=all_df,
        )


if __name__ == "__main__":
    main()

