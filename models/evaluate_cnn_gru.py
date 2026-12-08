"""Read-only test set evaluation script for the trained PyTorch CNN-GRU model."""

from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

# Ensure the project root is on sys.path when running this script directly on Windows
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_gru_model import CNNGRU

INPUT_LENGTH = 168
FORECAST_HORIZON = 24
INFERENCE_BATCH_SIZE = 256


def load_test_dataset(test_npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load and validate X and y arrays from the untouched test.npz file."""
    if not test_npz_path.exists():
        raise FileNotFoundError(f"Test dataset file not found: {test_npz_path}")

    with np.load(test_npz_path) as data:
        if "X" not in data.files or "y" not in data.files:
            raise ValueError(
                f"Expected 'X' and 'y' arrays in {test_npz_path}, found {data.files}."
            )
        # Load only X and y from the test file
        X_test = np.asarray(data["X"], dtype=np.float32)
        y_test = np.asarray(data["y"], dtype=np.float32)

    if X_test.ndim != 3 or X_test.shape[1:] != (INPUT_LENGTH, 1):
        raise ValueError(
            f"Invalid test X shape {X_test.shape}; expected (samples, {INPUT_LENGTH}, 1)."
        )

    if y_test.ndim != 2 or y_test.shape[1:] != (FORECAST_HORIZON,):
        raise ValueError(
            f"Invalid test y shape {y_test.shape}; expected (samples, {FORECAST_HORIZON})."
        )

    if X_test.shape[0] != y_test.shape[0] or X_test.shape[0] == 0:
        raise ValueError(
            f"Test sample count mismatch or empty dataset: X={X_test.shape}, y={y_test.shape}."
        )

    if not np.isfinite(X_test).all() or not np.isfinite(y_test).all():
        raise ValueError("Test dataset contains NaN or infinite values.")

    return X_test, y_test


def load_trained_model(model_path: Path, device: torch.device) -> CNNGRU:
    """Instantiate CNNGRU and load preserved best weights without modifying them."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model weights not found: {model_path}")

    model = CNNGRU().to(device)

    try:
        loaded_state = torch.load(model_path, map_location=device)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model file '{model_path}': {exc}"
        ) from exc

    if not isinstance(loaded_state, dict):
        raise ValueError(
            f"Incompatible model weights in '{model_path}': expected a state_dict mapping, "
            f"got {type(loaded_state).__name__}."
        )

    try:
        model.load_state_dict(loaded_state, strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Model weights in '{model_path}' are incompatible with CNNGRU: {exc}"
        ) from exc

    model.eval()
    return model


def load_fitted_scaler(scaler_path: Path) -> StandardScaler:
    """Load and validate the training-fitted StandardScaler without modifying it."""
    if not scaler_path.exists():
        raise FileNotFoundError(f"Saved scaler file not found: {scaler_path}")

    try:
        scaler = joblib.load(scaler_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load scaler from '{scaler_path}': {exc}"
        ) from exc

    if not isinstance(scaler, StandardScaler):
        raise ValueError(
            f"Invalid scaler type in '{scaler_path}': expected StandardScaler, "
            f"got {type(scaler).__name__}."
        )

    if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
        raise ValueError(
            f"Scaler in '{scaler_path}' does not appear to be fitted (missing mean_/scale_)."
        )

    if (
        len(scaler.mean_) != 1
        or len(scaler.scale_) != 1
        or not np.isfinite(scaler.mean_[0])
        or not np.isfinite(scaler.scale_[0])
        or scaler.scale_[0] <= 0
    ):
        raise ValueError(
            f"Invalid scaler parameters in '{scaler_path}': "
            f"mean_={getattr(scaler, 'mean_', None)}, scale_={getattr(scaler, 'scale_', None)}."
        )

    return scaler


def run_batched_inference(
    model: CNNGRU,
    X_test: np.ndarray,
    device: torch.device,
    batch_size: int = INFERENCE_BATCH_SIZE,
) -> np.ndarray:
    """Run CPU inference under torch.no_grad() and return standardized predictions."""
    test_dataset = TensorDataset(torch.from_numpy(X_test))
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model.eval()
    prediction_batches: List[np.ndarray] = []

    with torch.no_grad():
        for (batch_X,) in test_loader:
            batch_X = batch_X.to(device)
            batch_preds = model(batch_X)
            prediction_batches.append(batch_preds.cpu().numpy())

    predictions = np.concatenate(prediction_batches, axis=0)
    if predictions.shape != (X_test.shape[0], FORECAST_HORIZON):
        raise ValueError(
            f"Unexpected prediction shape {predictions.shape}; "
            f"expected {(X_test.shape[0], FORECAST_HORIZON)}."
        )
    if not np.isfinite(predictions).all():
        raise ValueError("Model inference produced NaN or infinite predictions.")

    return predictions


def inverse_scale_load(values: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Inverse-transform 2D standardized load values (samples, 24) back to MW."""
    restored = scaler.inverse_transform(values.reshape(-1, 1)).reshape(values.shape)
    if not np.isfinite(restored).all():
        raise ValueError("Inverse-transformed MW values contain NaN or infinite values.")
    return restored


def compute_metrics(y_true_mw: np.ndarray, y_pred_mw: np.ndarray) -> Dict[str, Any]:
    """Calculate MAE (MW), RMSE (MW), and zero-safe MAPE (%) for given arrays."""
    errors = y_pred_mw - y_true_mw
    mae_mw = float(np.mean(np.abs(errors)))
    rmse_mw = float(np.sqrt(np.mean(errors ** 2)))

    nonzero_mask = y_true_mw != 0
    excluded_zero_count = int(y_true_mw.size - np.count_nonzero(nonzero_mask))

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
        "mape_excluded_zero_count": excluded_zero_count,
    }


def build_metrics_dataframe(
    actual_mw: np.ndarray, predicted_mw: np.ndarray
) -> pd.DataFrame:
    """Compute overall and horizon-wise (H01-H24) metrics in a single DataFrame."""
    rows: List[Dict[str, Any]] = []

    overall = compute_metrics(actual_mw, predicted_mw)
    rows.append(
        {
            "scope": "overall",
            "horizon": "ALL",
            "mae_mw": overall["mae_mw"],
            "rmse_mw": overall["rmse_mw"],
            "mape_pct": overall["mape_pct"],
            "mape_excluded_zero_count": overall["mape_excluded_zero_count"],
        }
    )

    for step_idx in range(FORECAST_HORIZON):
        horizon_label = f"H{step_idx + 1:02d}"
        horizon_metrics = compute_metrics(
            actual_mw[:, step_idx], predicted_mw[:, step_idx]
        )
        rows.append(
            {
                "scope": "horizon",
                "horizon": horizon_label,
                "mae_mw": horizon_metrics["mae_mw"],
                "rmse_mw": horizon_metrics["rmse_mw"],
                "mape_pct": horizon_metrics["mape_pct"],
                "mape_excluded_zero_count": horizon_metrics["mape_excluded_zero_count"],
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "scope",
            "horizon",
            "mae_mw",
            "rmse_mw",
            "mape_pct",
            "mape_excluded_zero_count",
        ],
    )


def build_predictions_dataframe(
    actual_mw: np.ndarray, predicted_mw: np.ndarray
) -> pd.DataFrame:
    """Create one-row-per-window DataFrame with actual_h01..h24 and predicted_h01..h24."""
    num_windows = actual_mw.shape[0]
    data: Dict[str, np.ndarray] = {
        "window_index": np.arange(num_windows, dtype=np.int64)
    }

    for step_idx in range(FORECAST_HORIZON):
        data[f"actual_h{step_idx + 1:02d}"] = actual_mw[:, step_idx]

    for step_idx in range(FORECAST_HORIZON):
        data[f"predicted_h{step_idx + 1:02d}"] = predicted_mw[:, step_idx]

    return pd.DataFrame(data)


def main() -> None:
    """Evaluate the preserved best CNN-GRU model on the untouched test dataset."""
    device = torch.device("cpu")

    test_npz_path = PROJECT_ROOT / "dataset" / "processed" / "cnn_gru" / "test.npz"
    model_path = PROJECT_ROOT / "saved_models" / "cnn_gru_model.pth"
    scaler_path = PROJECT_ROOT / "saved_models" / "cnn_gru_scaler.pkl"

    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv_path = outputs_dir / "cnn_gru_test_metrics.csv"
    predictions_csv_path = outputs_dir / "cnn_gru_test_predictions.csv"

    # Load test data, saved best model weights, and training-fitted scaler (read-only)
    X_test, y_test_scaled = load_test_dataset(test_npz_path)
    model = load_trained_model(model_path, device)
    scaler = load_fitted_scaler(scaler_path)

    # Run batched CPU inference without gradients
    y_pred_scaled = run_batched_inference(
        model=model,
        X_test=X_test,
        device=device,
        batch_size=INFERENCE_BATCH_SIZE,
    )

    # Restore original MW scale for both actual and predicted load values
    actual_mw = inverse_scale_load(y_test_scaled, scaler)
    predicted_mw = inverse_scale_load(y_pred_scaled, scaler)

    # Compute and save overall + H01..H24 metrics and window-level predictions
    metrics_df = build_metrics_dataframe(actual_mw, predicted_mw)
    predictions_df = build_predictions_dataframe(actual_mw, predicted_mw)

    metrics_df.to_csv(metrics_csv_path, index=False)
    predictions_df.to_csv(predictions_csv_path, index=False)

    overall_row = metrics_df.iloc[0]
    horizon_rows = metrics_df.iloc[1:]

    print("=" * 72)
    print("CNN-GRU TEST EVALUATION SUMMARY")
    print("=" * 72)
    print(f"Model file used       : {model_path}")
    print(f"Scaler file used      : {scaler_path}")
    print(f"Test dataset file     : {test_npz_path}")
    print(f"Test input X shape    : {X_test.shape}")
    print(f"Test target y shape   : {y_test_scaled.shape}")
    print(f"Number of test windows: {X_test.shape[0]}")
    print("-" * 72)
    print("Overall Test Metrics (MW / %):")
    print(f"  Overall MAE  (MW) : {overall_row['mae_mw']:.4f}")
    print(f"  Overall RMSE (MW) : {overall_row['rmse_mw']:.4f}")
    print(f"  Overall MAPE (%)  : {overall_row['mape_pct']:.4f}%")
    if int(overall_row["mape_excluded_zero_count"]) > 0:
        print(
            f"  Note: Excluded {int(overall_row['mape_excluded_zero_count'])} zero "
            "actual value(s) from overall MAPE calculation."
        )
    else:
        print("  Zero actual values excluded from overall MAPE: 0")

    print("-" * 72)
    print("Horizon-Wise Metrics (H01 to H24):")
    print(
        f"{'Horizon':<8} {'MAE (MW)':>12} {'RMSE (MW)':>12} "
        f"{'MAPE (%)':>12} {'Zero Excl.':>12}"
    )
    for _, row in horizon_rows.iterrows():
        print(
            f"{row['horizon']:<8} "
            f"{row['mae_mw']:>12.4f} "
            f"{row['rmse_mw']:>12.4f} "
            f"{row['mape_pct']:>11.4f}% "
            f"{int(row['mape_excluded_zero_count']):>12d}"
        )

    print("-" * 72)
    print(f"Saved test metrics CSV    : {metrics_csv_path}")
    print(f"Saved test predictions CSV: {predictions_csv_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
