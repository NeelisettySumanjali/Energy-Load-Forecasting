"""Reusable Plotly visualization builders for the Energy Load Forecasting dashboard.

All functions in this module accept validated DataFrames or Series produced by
`dashboard.data_loader` and return `plotly.graph_objects.Figure` instances
without calling Streamlit rendering functions directly.
"""

from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

FORECAST_HORIZON = 24
HORIZON_NUMBERS = list(range(1, FORECAST_HORIZON + 1))
HORIZON_LABELS = [f"H{h:02d}" for h in HORIZON_NUMBERS]

# Consistent model palette and ordering across all charts
MODEL_ORDER = ["CNN-GRU", "Seasonal Naive", "NeuralProphet"]
MODEL_COLORS: Dict[str, str] = {
    "Actual": "#111827",
    "CNN-GRU": "#2563EB",
    "Seasonal Naive": "#F59E0B",
    "NeuralProphet": "#DC2626",
    "P90 Threshold": "#7C3AED",
    "Recommended": "#059669",
    "Unmatched": "#DC2626",
}


def _validate_dataframe_columns(
    df: pd.DataFrame, required_columns: Sequence[str], chart_name: str
) -> None:
    """Validate that a DataFrame is non-empty and contains all required columns."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError(f"[{chart_name}] Input DataFrame is empty.")

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"[{chart_name}] Missing required column(s): {missing}"
        )


def _validate_series_keys(
    row: pd.Series, required_keys: Sequence[str], chart_name: str
) -> None:
    """Validate that a Series is non-empty and contains all required keys."""
    if not isinstance(row, pd.Series) or row.empty:
        raise ValueError(f"[{chart_name}] Input window row is empty.")

    missing = [key for key in required_keys if key not in row.index]
    if missing:
        raise ValueError(
            f"[{chart_name}] Missing required field(s) in window row: {missing}"
        )


def _apply_base_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    height: int = 440,
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply consistent styling, readable fonts, and hover defaults to a Plotly figure."""
    fig.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left"},
        template="plotly_white",
        height=height,
        hovermode=hovermode,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
        },
        margin={"l": 60, "r": 30, "t": 80, "b": 55},
    )
    if xaxis_title is not None:
        fig.update_xaxes(title_text=xaxis_title)
    if yaxis_title is not None:
        fig.update_yaxes(title_text=yaxis_title)
    return fig


def _ordered_models(models: Sequence[str]) -> List[str]:
    """Order model names consistently with MODEL_ORDER first."""
    model_set = set(models)
    ordered = [m for m in MODEL_ORDER if m in model_set]
    extras = sorted(m for m in model_set if m not in MODEL_ORDER)
    return ordered + extras


# =============================================================================
# 1. MODEL COMPARISON CHARTS
# =============================================================================


def plot_overall_model_comparison(metrics_df: pd.DataFrame) -> go.Figure:
    """Plot overall MAE (MW), RMSE (MW), and MAPE (%) across all three models."""
    chart_name = "plot_overall_model_comparison"
    _validate_dataframe_columns(
        metrics_df,
        ["model", "scope", "horizon", "mae_mw", "rmse_mw", "mape_pct"],
        chart_name,
    )

    overall_df = metrics_df.loc[
        (metrics_df["scope"] == "overall") & (metrics_df["horizon"] == "ALL")
    ].copy()
    if overall_df.empty:
        raise ValueError(
            f"[{chart_name}] No overall rows (scope='overall', horizon='ALL') found."
        )

    models = _ordered_models(overall_df["model"].astype(str).tolist())
    overall_indexed = overall_df.set_index("model").loc[models]

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Overall MAE (MW)",
            "Overall RMSE (MW)",
            "Overall MAPE (%)",
        ),
        horizontal_spacing=0.09,
    )

    metric_specs = [
        ("mae_mw", "MAE (MW)", "MW", ",.1f", 1),
        ("rmse_mw", "RMSE (MW)", "MW", ",.1f", 2),
        ("mape_pct", "MAPE (%)", "%", ".2f", 3),
    ]

    for col_name, metric_label, unit, fmt, col_idx in metric_specs:
        values = overall_indexed[col_name].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"[{chart_name}] Non-finite values found in '{col_name}'."
            )

        fig.add_trace(
            go.Bar(
                x=models,
                y=values,
                marker_color=[MODEL_COLORS.get(m, "#6B7280") for m in models],
                text=[f"{v:{fmt}} {unit}" for v in values],
                textposition="outside",
                showlegend=False,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    + f"{metric_label}: %{{y:{fmt}}} {unit}"
                    + "<extra></extra>"
                ),
            ),
            row=1,
            col=col_idx,
        )
        max_val = float(np.max(values))
        fig.update_yaxes(
            title_text=metric_label,
            range=[0, max_val * 1.18 if max_val > 0 else 1.0],
            row=1,
            col=col_idx,
        )

    fig.update_layout(
        title={
            "text": "Overall Test Performance Comparison (Common Rolling-Origin Windows)",
            "x": 0.01,
            "xanchor": "left",
        },
        template="plotly_white",
        height=430,
        margin={"l": 60, "r": 30, "t": 85, "b": 55},
    )
    return fig


def _plot_horizon_metric(
    metrics_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    unit: str,
    title: str,
    fmt: str,
) -> go.Figure:
    """Shared builder for 24-hour horizon-wise MAE, RMSE, and MAPE comparison charts."""
    chart_name = f"horizon_{metric_col}"
    _validate_dataframe_columns(
        metrics_df, ["model", "scope", "horizon", metric_col], chart_name
    )

    horizon_df = metrics_df.loc[metrics_df["scope"] == "horizon"].copy()
    if horizon_df.empty:
        raise ValueError(f"[{chart_name}] No horizon rows (scope='horizon') found.")

    models = _ordered_models(horizon_df["model"].astype(str).tolist())
    expected_horizon_set = set(HORIZON_LABELS)

    fig = go.Figure()
    for model_name in models:
        sub = horizon_df.loc[horizon_df["model"] == model_name].copy()
        if sub["horizon"].isna().any():
            raise ValueError(
                f"[{chart_name}] Model '{model_name}' contains missing horizon label(s)."
            )

        labels = sub["horizon"].astype(str).tolist()
        unexpected = sorted(set(labels) - expected_horizon_set)
        if unexpected:
            raise ValueError(
                f"[{chart_name}] Model '{model_name}' contains unexpected horizon label(s): {unexpected}."
            )

        duplicated = sorted(
            sub.loc[sub["horizon"].astype(str).duplicated(), "horizon"]
            .astype(str)
            .unique()
            .tolist()
        )
        if duplicated:
            raise ValueError(
                f"[{chart_name}] Model '{model_name}' contains duplicate horizon label(s): {duplicated}."
            )

        missing_horizons = [h for h in HORIZON_LABELS if h not in set(labels)]
        if missing_horizons:
            raise ValueError(
                f"[{chart_name}] Model '{model_name}' is missing horizon(s): {missing_horizons}."
            )

        if len(sub) != FORECAST_HORIZON:
            raise ValueError(
                f"[{chart_name}] Model '{model_name}' must have exactly {FORECAST_HORIZON} "
                f"horizon records, got {len(sub)}."
            )

        sub = sub.set_index("horizon").loc[HORIZON_LABELS].reset_index()
        vals = sub[metric_col].to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(
                f"[{chart_name}] Non-finite '{metric_col}' values for model '{model_name}'."
            )
        fig.add_trace(
            go.Scatter(
                x=sub["horizon"].tolist(),
                y=vals,
                mode="lines+markers",
                name=model_name,
                line={"color": MODEL_COLORS.get(model_name, "#6B7280"), "width": 2.5},
                marker={"size": 6},
                hovertemplate=(
                    f"<b>{model_name}</b><br>"
                    "Horizon: %{x}<br>"
                    + f"{metric_label}: %{{y:{fmt}}} {unit}"
                    + "<extra></extra>"
                ),
            )
        )

    _apply_base_layout(
        fig,
        title=title,
        xaxis_title="Forecast Horizon (H01–H24)",
        yaxis_title=f"{metric_label} ({unit})",
        height=440,
        hovermode="x unified",
    )
    fig.update_xaxes(categoryorder="array", categoryarray=HORIZON_LABELS)
    return fig


def plot_horizon_mae_comparison(metrics_df: pd.DataFrame) -> go.Figure:
    """Plot 24-hour horizon-wise MAE (MW) comparison across models."""
    return _plot_horizon_metric(
        metrics_df=metrics_df,
        metric_col="mae_mw",
        metric_label="MAE",
        unit="MW",
        title="24-Hour Horizon-Wise MAE Comparison (MW)",
        fmt=",.2f",
    )


def plot_horizon_rmse_comparison(metrics_df: pd.DataFrame) -> go.Figure:
    """Plot 24-hour horizon-wise RMSE (MW) comparison across models."""
    return _plot_horizon_metric(
        metrics_df=metrics_df,
        metric_col="rmse_mw",
        metric_label="RMSE",
        unit="MW",
        title="24-Hour Horizon-Wise RMSE Comparison (MW)",
        fmt=",.2f",
    )


def plot_horizon_mape_comparison(metrics_df: pd.DataFrame) -> go.Figure:
    """Plot 24-hour horizon-wise MAPE (%) comparison across models."""
    return _plot_horizon_metric(
        metrics_df=metrics_df,
        metric_col="mape_pct",
        metric_label="MAPE",
        unit="%",
        title="24-Hour Horizon-Wise MAPE Comparison (%)",
        fmt=".2f",
    )


# =============================================================================
# 2. FORECAST EXPLORER CHART
# =============================================================================



def plot_forecast_window_comparison(
    window_row: pd.Series,
    peak_threshold_mw: Optional[float] = None,
    horizon_hours: int = 24,
) -> go.Figure:
    """Plot Actual vs model predictions for the selected forecast horizon."""
    chart_name = "plot_forecast_window_comparison"

    allowed_horizons = (3, 6, 9, 12, 24)
    if horizon_hours not in allowed_horizons:
        raise ValueError(
            f"[{chart_name}] horizon_hours must be one of {allowed_horizons}."
        )

    selected_horizons = HORIZON_NUMBERS[:horizon_hours]
    selected_labels = HORIZON_LABELS[:horizon_hours]

    ts_cols = [f"target_timestamp_h{h:02d}" for h in selected_horizons]
    actual_cols = [f"actual_h{h:02d}" for h in selected_horizons]
    cnn_cols = [f"cnn_gru_pred_h{h:02d}" for h in selected_horizons]
    np_cols = [f"neuralprophet_pred_h{h:02d}" for h in selected_horizons]
    naive_cols = [f"seasonal_naive_pred_h{h:02d}" for h in selected_horizons]

    _validate_series_keys(
        window_row,
        [
            "window_index",
            "forecast_start_timestamp",
            *ts_cols,
            *actual_cols,
            *cnn_cols,
            *np_cols,
            *naive_cols,
        ],
        chart_name,
    )

    timestamps = pd.to_datetime(
        [window_row[c] for c in ts_cols], errors="coerce"
    )
    if timestamps.isna().any():
        raise ValueError(f"[{chart_name}] Window contains invalid target timestamps.")

    series_specs = [
        ("Actual", actual_cols, {"color": MODEL_COLORS["Actual"], "width": 3}),
        ("CNN-GRU", cnn_cols, {"color": MODEL_COLORS["CNN-GRU"], "width": 2.5}),
        (
            "Seasonal Naive",
            naive_cols,
            {"color": MODEL_COLORS["Seasonal Naive"], "width": 2, "dash": "dot"},
        ),
        (
            "NeuralProphet",
            np_cols,
            {"color": MODEL_COLORS["NeuralProphet"], "width": 2, "dash": "dash"},
        ),
    ]

    fig = go.Figure()
    for trace_name, cols, line_style in series_specs:
        vals = np.array([float(window_row[c]) for c in cols], dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(
                f"[{chart_name}] Non-finite load values found for '{trace_name}'."
            )

        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=vals,
                mode="lines+markers",
                name=trace_name,
                line=line_style,
                marker={"size": 6},
                customdata=selected_labels,
                hovertemplate=(
                    f"<b>{trace_name}</b><br>"
                    "Horizon: %{customdata}<br>"
                    "Timestamp: %{x|%Y-%m-%d %H:%M}<br>"
                    "Load: %{y:,.1f} MW"
                    "<extra></extra>"
                ),
            )
        )

    if peak_threshold_mw is not None:
        if not np.isfinite(peak_threshold_mw):
            raise ValueError(f"[{chart_name}] peak_threshold_mw must be finite.")
        fig.add_hline(
            y=float(peak_threshold_mw),
            line_dash="dash",
            line_color=MODEL_COLORS["P90 Threshold"],
            annotation_text=f"P90 Threshold ({float(peak_threshold_mw):,.0f} MW)",
            annotation_position="top left",
        )

    origin_str = pd.Timestamp(window_row["forecast_start_timestamp"]).strftime(
        "%Y-%m-%d %H:%M"
    )
    win_idx = int(window_row["window_index"])

    _apply_base_layout(
        fig,
        title=(
            f"{horizon_hours}-Hour Rolling-Origin Forecast Explorer — "
            f"Window {win_idx} (Origin: {origin_str})"
        ),
        xaxis_title="Target Timestamp",
        yaxis_title="Electricity Load (MW)",
        height=470,
        hovermode="x unified",
    )
    return fig



# =============================================================================
# 3. PEAK-LOAD DETECTION CHARTS
# =============================================================================


def plot_peak_detection_window(peak_window_row: pd.Series) -> go.Figure:
    """Plot Actual vs CNN-GRU Predicted load with P90 threshold and peak-hour markers."""
    chart_name = "plot_peak_detection_window"
    ts_cols = [f"target_timestamp_h{h:02d}" for h in HORIZON_NUMBERS]
    actual_cols = [f"actual_h{h:02d}" for h in HORIZON_NUMBERS]
    pred_cols = [f"predicted_h{h:02d}" for h in HORIZON_NUMBERS]
    pred_flag_cols = [f"predicted_is_peak_h{h:02d}" for h in HORIZON_NUMBERS]
    act_flag_cols = [f"actual_is_peak_h{h:02d}" for h in HORIZON_NUMBERS]

    _validate_series_keys(
        peak_window_row,
        [
            "window_index",
            "forecast_start_timestamp",
            "peak_threshold_mw",
            "predicted_peak_hour_count",
            "actual_peak_hour_count",
            *ts_cols,
            *actual_cols,
            *pred_cols,
            *pred_flag_cols,
            *act_flag_cols,
        ],
        chart_name,
    )

    timestamps = pd.to_datetime([peak_window_row[c] for c in ts_cols], errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"[{chart_name}] Window contains invalid target timestamps.")

    actual_vals = np.array([float(peak_window_row[c]) for c in actual_cols], dtype=float)
    pred_vals = np.array([float(peak_window_row[c]) for c in pred_cols], dtype=float)
    if not np.isfinite(actual_vals).all() or not np.isfinite(pred_vals).all():
        raise ValueError(f"[{chart_name}] Window contains non-finite load values.")

    threshold_mw = float(peak_window_row["peak_threshold_mw"])
    if not np.isfinite(threshold_mw):
        raise ValueError(f"[{chart_name}] Invalid peak_threshold_mw.")

    pred_peaks = np.array([bool(peak_window_row[c]) for c in pred_flag_cols], dtype=bool)
    act_peaks = np.array([bool(peak_window_row[c]) for c in act_flag_cols], dtype=bool)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=actual_vals,
            mode="lines+markers",
            name="Actual Load",
            line={"color": MODEL_COLORS["Actual"], "width": 2.8},
            marker={"size": 6},
            customdata=HORIZON_LABELS,
            hovertemplate=(
                "<b>Actual Load</b><br>Horizon: %{customdata}<br>"
                "Timestamp: %{x|%Y-%m-%d %H:%M}<br>Load: %{y:,.1f} MW<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=pred_vals,
            mode="lines+markers",
            name="CNN-GRU Predicted Load",
            line={"color": MODEL_COLORS["CNN-GRU"], "width": 2.5},
            marker={"size": 6},
            customdata=HORIZON_LABELS,
            hovertemplate=(
                "<b>CNN-GRU Predicted</b><br>Horizon: %{customdata}<br>"
                "Timestamp: %{x|%Y-%m-%d %H:%M}<br>Load: %{y:,.1f} MW<extra></extra>"
            ),
        )
    )

    if pred_peaks.any():
        fig.add_trace(
            go.Scatter(
                x=timestamps[pred_peaks],
                y=pred_vals[pred_peaks],
                mode="markers",
                name="Predicted Peak (>= P90)",
                marker={
                    "color": "#DC2626",
                    "size": 11,
                    "symbol": "diamond",
                    "line": {"color": "#FFFFFF", "width": 1},
                },
                hovertemplate=(
                    "<b>Predicted Peak</b><br>Timestamp: %{x|%Y-%m-%d %H:%M}<br>"
                    "Predicted Load: %{y:,.1f} MW<extra></extra>"
                ),
            )
        )

    if act_peaks.any():
        fig.add_trace(
            go.Scatter(
                x=timestamps[act_peaks],
                y=actual_vals[act_peaks],
                mode="markers",
                name="Actual Peak (>= P90)",
                marker={
                    "color": "#F59E0B",
                    "size": 10,
                    "symbol": "circle-open",
                    "line": {"color": "#D97706", "width": 2.5},
                },
                hovertemplate=(
                    "<b>Actual Peak</b><br>Timestamp: %{x|%Y-%m-%d %H:%M}<br>"
                    "Actual Load: %{y:,.1f} MW<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=threshold_mw,
        line_dash="dash",
        line_color=MODEL_COLORS["P90 Threshold"],
        annotation_text=f"P90 Threshold ({threshold_mw:,.0f} MW)",
        annotation_position="top left",
    )

    win_idx = int(peak_window_row["window_index"])
    origin_str = pd.Timestamp(peak_window_row["forecast_start_timestamp"]).strftime(
        "%Y-%m-%d %H:%M"
    )
    pred_cnt = int(peak_window_row["predicted_peak_hour_count"])
    act_cnt = int(peak_window_row["actual_peak_hour_count"])

    _apply_base_layout(
        fig,
        title=(
            f"Peak-Load Detection — Window {win_idx} (Origin: {origin_str} | "
            f"Predicted Peaks: {pred_cnt}, Actual Peaks: {act_cnt})"
        ),
        xaxis_title="Target Timestamp",
        yaxis_title="Electricity Load (MW)",
        height=470,
        hovermode="x unified",
    )
    return fig


def plot_peak_confusion_matrix(peak_metrics_df: pd.DataFrame) -> go.Figure:
    """Plot peak-load classification confusion matrix using TP, FP, FN, and TN counts."""
    chart_name = "plot_peak_confusion_matrix"
    _validate_dataframe_columns(
        peak_metrics_df,
        [
            "peak_threshold_mw",
            "total_hourly_points",
            "true_positives",
            "false_positives",
            "false_negatives",
            "true_negatives",
            "precision",
            "recall",
            "f1_score",
            "accuracy",
        ],
        chart_name,
    )

    row = peak_metrics_df.iloc[0]
    tp = int(row["true_positives"])
    fp = int(row["false_positives"])
    fn = int(row["false_negatives"])
    tn = int(row["true_negatives"])
    total = int(row["total_hourly_points"])

    if total <= 0 or (tp + fp + fn + tn) != total:
        raise ValueError(
            f"[{chart_name}] Confusion matrix counts do not sum to total_hourly_points ({total})."
        )

    z_matrix = [[tn, fp], [fn, tp]]
    x_labels = ["Predicted Non-Peak (< P90)", "Predicted Peak (>= P90)"]
    y_labels = ["Actual Non-Peak (< P90)", "Actual Peak (>= P90)"]

    cell_labels = [
        [
            f"TN: {tn:,}<br>({tn / total * 100:.2f}%)",
            f"FP: {fp:,}<br>({fp / total * 100:.2f}%)",
        ],
        [
            f"FN: {fn:,}<br>({fn / total * 100:.2f}%)",
            f"TP: {tp:,}<br>({tp / total * 100:.2f}%)",
        ],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=x_labels,
            y=y_labels,
            colorscale="Blues",
            text=cell_labels,
            texttemplate="%{text}",
            textfont={"size": 13},
            showscale=True,
            colorbar={"title": "Hourly Points"},
            hovertemplate=(
                "%{y}<br>%{x}<br>Count: %{z:,}<extra></extra>"
            ),
        )
    )

    threshold_mw = float(row["peak_threshold_mw"])
    precision_pct = float(row["precision"]) * 100.0
    recall_pct = float(row["recall"]) * 100.0
    f1_pct = float(row["f1_score"]) * 100.0
    accuracy_pct = float(row["accuracy"]) * 100.0

    fig.update_layout(
        title={
            "text": (
                f"Peak-Load Confusion Matrix (P90 = {threshold_mw:,.0f} MW | "
                f"Precision {precision_pct:.2f}%, Recall {recall_pct:.2f}%, "
                f"F1 {f1_pct:.2f}%, Acc {accuracy_pct:.2f}%)"
            ),
            "x": 0.01,
            "xanchor": "left",
        },
        template="plotly_white",
        xaxis_title="CNN-GRU Predicted Class",
        yaxis_title="Actual Class",
        yaxis={"autorange": "reversed"},
        height=430,
        margin={"l": 140, "r": 40, "t": 80, "b": 70},
    )
    return fig


def plot_horizon_peak_detection(peak_df: pd.DataFrame) -> go.Figure:
    """Plot horizon-wise (H01–H24) peak-detection Precision, Recall, and F1-score (%)."""
    chart_name = "plot_horizon_peak_detection"
    pred_flag_cols = [f"predicted_is_peak_h{h:02d}" for h in HORIZON_NUMBERS]
    act_flag_cols = [f"actual_is_peak_h{h:02d}" for h in HORIZON_NUMBERS]
    _validate_dataframe_columns(
        peak_df, [*pred_flag_cols, *act_flag_cols], chart_name
    )

    precisions: List[float] = []
    recalls: List[float] = []
    f1_scores: List[float] = []
    tp_counts: List[int] = []
    fp_counts: List[int] = []
    fn_counts: List[int] = []

    for step in HORIZON_NUMBERS:
        pred_mask = peak_df[f"predicted_is_peak_h{step:02d}"].to_numpy(dtype=bool)
        act_mask = peak_df[f"actual_is_peak_h{step:02d}"].to_numpy(dtype=bool)

        tp = int(np.sum(pred_mask & act_mask))
        fp = int(np.sum(pred_mask & ~act_mask))
        fn = int(np.sum(~pred_mask & act_mask))

        prec = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)
        tp_counts.append(tp)
        fp_counts.append(fp)
        fn_counts.append(fn)

    fig = go.Figure()
    custom_counts = list(zip(tp_counts, fp_counts, fn_counts))

    metric_traces = [
        ("Precision (%)", precisions, "#2563EB"),
        ("Recall (%)", recalls, "#059669"),
        ("F1-Score (%)", f1_scores, "#7C3AED"),
    ]
    for name, values, color in metric_traces:
        fig.add_trace(
            go.Scatter(
                x=HORIZON_LABELS,
                y=values,
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 2.5},
                marker={"size": 6},
                customdata=custom_counts,
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    "Horizon: %{x}<br>"
                    "Score: %{y:.2f}%<br>"
                    "TP=%{customdata[0]:,}, FP=%{customdata[1]:,}, FN=%{customdata[2]:,}"
                    "<extra></extra>"
                ),
            )
        )

    _apply_base_layout(
        fig,
        title="Horizon-Wise Peak-Load Detection Performance (H01–H24, P90 Threshold)",
        xaxis_title="Forecast Horizon (H01–H24)",
        yaxis_title="Score (%)",
        height=440,
        hovermode="x unified",
    )
    fig.update_yaxes(range=[0, 105])
    return fig


# =============================================================================
# 4. LOAD-SHIFTING RECOMMENDATIONS CHARTS
# =============================================================================


def plot_source_vs_destination_load(
    recommendations_df: pd.DataFrame, max_scatter_points: int = 2500
) -> go.Figure:
    """Visualize source peak vs destination off-peak predicted loads and unmatched peaks.

    Comparison indicators (`predicted_load_gap_mw`, `destination_headroom_mw`) are
    displayed as advisory forecast differences only, not actual MW shifted or energy saved.
    """
    chart_name = "plot_source_vs_destination_load"
    _validate_dataframe_columns(
        recommendations_df,
        [
            "source_timestamp",
            "source_horizon",
            "source_predicted_mw",
            "destination_horizon",
            "destination_predicted_mw",
            "peak_threshold_mw",
            "predicted_load_gap_mw",
            "destination_headroom_mw",
            "recommendation_status",
        ],
        chart_name,
    )

    if max_scatter_points <= 0:
        raise ValueError(f"[{chart_name}] max_scatter_points must be positive.")

    threshold_mw = float(recommendations_df["peak_threshold_mw"].iloc[0])
    rec_df = recommendations_df.loc[
        recommendations_df["recommendation_status"] == "recommended"
    ].copy()
    unmatched_df = recommendations_df.loc[
        recommendations_df["recommendation_status"] == "no_unique_offpeak_destination"
    ].copy()

    if rec_df.empty and unmatched_df.empty:
        raise ValueError(f"[{chart_name}] No recommendation records available to plot.")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Source Peak vs Destination Off-Peak Load (Recommended Pairs)",
            "Source Peak Load Distribution: Recommended vs Unmatched",
        ),
        horizontal_spacing=0.1,
    )

    if not rec_df.empty:
        # Downsample uniformly only for dense scatter rendering while preserving distribution
        if len(rec_df) > max_scatter_points:
            sample_idx = np.linspace(0, len(rec_df) - 1, max_scatter_points, dtype=int)
            rec_plot = rec_df.iloc[sample_idx]
            sample_note = f" (showing {len(rec_plot):,} sampled of {len(rec_df):,})"
        else:
            rec_plot = rec_df
            sample_note = f" (n={len(rec_df):,})"

        custom_hover = list(
            zip(
                rec_plot["source_timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                rec_plot["source_horizon"].astype(str),
                rec_plot["destination_horizon"].astype(str),
                rec_plot["predicted_load_gap_mw"].to_numpy(dtype=float),
                rec_plot["destination_headroom_mw"].to_numpy(dtype=float),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=rec_plot["source_predicted_mw"],
                y=rec_plot["destination_predicted_mw"],
                mode="markers",
                name=f"Recommended Pairs{sample_note}",
                marker={
                    "color": MODEL_COLORS["Recommended"],
                    "size": 5,
                    "opacity": 0.55,
                },
                customdata=custom_hover,
                hovertemplate=(
                    "<b>Recommended Pair (Advisory)</b><br>"
                    "Source: %{customdata[0]} (%{customdata[1]}) -> %{x:,.1f} MW<br>"
                    "Destination: %{customdata[2]} -> %{y:,.1f} MW<br>"
                    "Predicted Load Gap (indicator): %{customdata[3]:,.1f} MW<br>"
                    "Destination Headroom (indicator): %{customdata[4]:,.1f} MW"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Box(
                y=rec_df["source_predicted_mw"],
                name=f"Recommended ({len(rec_df):,})",
                marker_color=MODEL_COLORS["Recommended"],
                boxmean=True,
                hovertemplate="Recommended Source Peak: %{y:,.1f} MW<extra></extra>",
            ),
            row=1,
            col=2,
        )

    if not unmatched_df.empty:
        fig.add_trace(
            go.Box(
                y=unmatched_df["source_predicted_mw"],
                name=f"Unmatched ({len(unmatched_df):,})",
                marker_color=MODEL_COLORS["Unmatched"],
                boxmean=True,
                hovertemplate="Unmatched Source Peak: %{y:,.1f} MW<extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.add_hline(
        y=threshold_mw,
        line_dash="dash",
        line_color=MODEL_COLORS["P90 Threshold"],
        annotation_text=f"P90 ({threshold_mw:,.0f} MW)",
        annotation_position="bottom right",
        row=1,
        col=1,
    )
    fig.add_vline(
        x=threshold_mw,
        line_dash="dash",
        line_color=MODEL_COLORS["P90 Threshold"],
        row=1,
        col=1,
    )
    fig.add_hline(
        y=threshold_mw,
        line_dash="dash",
        line_color=MODEL_COLORS["P90 Threshold"],
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Source Predicted Peak Load (MW)", row=1, col=1)
    fig.update_yaxes(title_text="Destination Predicted Off-Peak Load (MW)", row=1, col=1)
    fig.update_xaxes(title_text="Recommendation Status", row=1, col=2)
    fig.update_yaxes(title_text="Source Predicted Peak Load (MW)", row=1, col=2)

    fig.update_layout(
        title={
            "text": (
                "Advisory Load-Shifting Candidates: Source Peaks vs Destination Off-Peak "
                "Hours (Comparison Indicators Only)"
            ),
            "x": 0.01,
            "xanchor": "left",
        },
        template="plotly_white",
        height=470,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.06,
            "xanchor": "left",
            "x": 0.0,
        },
        margin={"l": 60, "r": 30, "t": 100, "b": 55},
    )
    return fig


def plot_recommendation_status_breakdown(recommendations_df: pd.DataFrame) -> go.Figure:
    """Plot counts of recommended vs unmatched peak-hour records."""
    chart_name = "plot_recommendation_status_breakdown"
    _validate_dataframe_columns(
        recommendations_df, ["recommendation_status"], chart_name
    )

    counts = recommendations_df["recommendation_status"].value_counts()
    statuses = [
        ("recommended", "Recommended Pair (< P90 Destination)", MODEL_COLORS["Recommended"]),
        (
            "no_unique_offpeak_destination",
            "Unmatched (No Unique < P90 Destination)",
            MODEL_COLORS["Unmatched"],
        ),
    ]

    labels: List[str] = []
    values: List[int] = []
    colors: List[str] = []
    total = int(len(recommendations_df))

    for status_key, display_label, color in statuses:
        cnt = int(counts.get(status_key, 0))
        labels.append(display_label)
        values.append(cnt)
        colors.append(color)

    fig = go.Figure(
        data=go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:,} ({v / total * 100:.1f}%)" for v in values],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Records: %{y:,}<extra></extra>",
        )
    )

    max_val = max(values) if values else 1
    _apply_base_layout(
        fig,
        title="Load-Shifting Recommendation Status Breakdown",
        xaxis_title="Recommendation Status",
        yaxis_title="Peak-Hour Record Count",
        height=400,
        hovermode="closest",
    )
    fig.update_yaxes(range=[0, max_val * 1.18 if max_val > 0 else 1])
    return fig


# =============================================================================
# 5. TRAINING METRICS CHARTS
# =============================================================================


def plot_neuralprophet_training_loss(np_metrics_df: pd.DataFrame) -> go.Figure:
    """Plot NeuralProphet per-epoch training and validation loss curves."""
    chart_name = "plot_neuralprophet_training_loss"
    _validate_dataframe_columns(
        np_metrics_df, ["epoch", "train_loss", "Loss"], chart_name
    )

    df = np_metrics_df.sort_values("epoch").copy()
    min_epoch = int(df["epoch"].min())
    max_epoch = int(df["epoch"].max())
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["epoch"],
            y=df["train_loss"],
            mode="lines+markers",
            name="Training Loss (train_loss)",
            line={"color": MODEL_COLORS["NeuralProphet"], "width": 2.5},
            marker={"size": 5},
            hovertemplate="Epoch %{x}<br>Training Loss: %{y:.5f}<extra></extra>",
        )
    )

    if "Loss_val" in df.columns and df["Loss_val"].notna().any():
        val_df = df.dropna(subset=["Loss_val"])
        fig.add_trace(
            go.Scatter(
                x=val_df["epoch"],
                y=val_df["Loss_val"],
                mode="lines+markers",
                name="Validation Loss (Loss_val)",
                line={"color": "#1D4ED8", "width": 2.5, "dash": "dash"},
                marker={"size": 5},
                hovertemplate="Epoch %{x}<br>Validation Loss: %{y:.5f}<extra></extra>",
            )
        )

    _apply_base_layout(
        fig,
        title=f"NeuralProphet Training and Validation Loss (Epochs {min_epoch}–{max_epoch})",
        xaxis_title="Epoch",
        yaxis_title="Normalized Loss (SmoothL1)",
        height=420,
        hovermode="x unified",
    )
    return fig


def plot_cnn_gru_training_loss(cnn_metrics_df: pd.DataFrame) -> go.Figure:
    """Plot CNN-GRU continuation training and validation MSE loss (Epochs 30–36 only)."""
    chart_name = "plot_cnn_gru_training_loss"
    _validate_dataframe_columns(
        cnn_metrics_df, ["epoch", "train_loss", "validation_loss"], chart_name
    )

    df = cnn_metrics_df.sort_values("epoch").copy()
    min_epoch = int(df["epoch"].min())
    max_epoch = int(df["epoch"].max())

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["epoch"],
            y=df["train_loss"],
            mode="lines+markers",
            name="Continuation Training MSE",
            line={"color": MODEL_COLORS["CNN-GRU"], "width": 2.5},
            marker={"size": 7},
            hovertemplate="Epoch %{x}<br>Train MSE: %{y:.5f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["epoch"],
            y=df["validation_loss"],
            mode="lines+markers",
            name="Continuation Validation MSE",
            line={"color": "#059669", "width": 2.5, "dash": "dash"},
            marker={"size": 7},
            hovertemplate="Epoch %{x}<br>Validation MSE: %{y:.5f}<extra></extra>",
        )
    )

    _apply_base_layout(
        fig,
        title=(
            f"CNN-GRU Continuation Loss Only (Epochs {min_epoch}–{max_epoch}; "
            "Prior Epochs 1–29 Not Logged)"
        ),
        xaxis_title="Continuation Epoch",
        yaxis_title="Standardized MSE Loss",
        height=420,
        hovermode="x unified",
    )
    fig.update_xaxes(dtick=1)
    return fig

