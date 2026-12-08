"""Prepare chronological sliding-window datasets for CNN-GRU electricity load forecasting."""

from pathlib import Path
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_LENGTH = 168
FORECAST_HORIZON = 24
WINDOW_LENGTH = INPUT_LENGTH + FORECAST_HORIZON
TARGET_COLUMN = "PJME_MW"


def load_and_validate_split(csv_path: Path, split_name: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load a prepared split CSV, sort chronologically, and identify strictly observed rows."""
    if not csv_path.exists():
        raise FileNotFoundError(f"[{split_name}] Input dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = {"Datetime", TARGET_COLUMN, "Is_Observed_Target"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"[{split_name}] Missing required column(s): {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(f"[{split_name}] Dataset is empty.")

    # Parse timestamps and sort each split chronologically without mixing splits
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    if df["Datetime"].isna().any():
        raise ValueError(
            f"[{split_name}] Column 'Datetime' contains missing or invalid timestamps."
        )

    df = df.sort_values("Datetime").reset_index(drop=True)

    if df["Datetime"].duplicated().any():
        raise ValueError(
            f"[{split_name}] Duplicate timestamps detected after sorting."
        )

    # Coerce load values to numeric while preserving missing values (no interpolation/filling)
    raw_non_null = int(df[TARGET_COLUMN].notna().sum())
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if int(df[TARGET_COLUMN].notna().sum()) != raw_non_null:
        raise ValueError(
            f"[{split_name}] Column '{TARGET_COLUMN}' contains non-numeric values."
        )

    # Identify strictly observed readings and explicitly exclude aggregated/interpolated rows
    is_observed = df["Is_Observed_Target"].astype(bool).to_numpy()
    is_finite_load = np.isfinite(df[TARGET_COLUMN].to_numpy(dtype=np.float64))
    strictly_observed = is_observed & is_finite_load

    if "Is_Aggregated_Target" in df.columns:
        strictly_observed &= ~df["Is_Aggregated_Target"].astype(bool).to_numpy()
    if "Is_Aggregated" in df.columns:
        strictly_observed &= ~df["Is_Aggregated"].astype(bool).to_numpy()
    if "Is_Interpolated" in df.columns:
        strictly_observed &= ~df["Is_Interpolated"].astype(bool).to_numpy()

    if not strictly_observed.any():
        raise ValueError(f"[{split_name}] No strictly observed '{TARGET_COLUMN}' values found.")

    if (df.loc[strictly_observed, TARGET_COLUMN] < 0).any():
        raise ValueError(
            f"[{split_name}] Negative observed '{TARGET_COLUMN}' values detected."
        )

    return df, strictly_observed


def fit_training_scaler(
    train_df: pd.DataFrame, train_observed_mask: np.ndarray
) -> StandardScaler:
    """Fit a single StandardScaler on strictly observed training PJME_MW values only."""
    observed_train_values = (
        train_df.loc[train_observed_mask, TARGET_COLUMN]
        .to_numpy(dtype=np.float64)
        .reshape(-1, 1)
    )
    scaler = StandardScaler()
    scaler.fit(observed_train_values)
    return scaler


def build_sliding_windows(
    df: pd.DataFrame,
    strictly_observed: np.ndarray,
    scaler: StandardScaler,
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Generate chronological (168 -> 24) sliding windows with strictly observed hourly data."""
    if len(df) < WINDOW_LENGTH:
        raise ValueError(
            f"[{split_name}] Not enough rows ({len(df)}) for window length {WINDOW_LENGTH}."
        )

    # Scale only strictly observed values; non-observed positions remain NaN and are rejected
    scaled_series = np.full(len(df), np.nan, dtype=np.float64)
    observed_values = (
        df.loc[strictly_observed, TARGET_COLUMN]
        .to_numpy(dtype=np.float64)
        .reshape(-1, 1)
    )
    scaled_series[strictly_observed] = scaler.transform(observed_values).ravel()

    # Check consecutive 1-hour spacing between adjacent rows within the split
    timestamps = df["Datetime"].to_numpy()
    hourly_steps = (timestamps[1:] - timestamps[:-1]) == np.timedelta64(1, "h")

    # A window [t, t + 192) is valid iff all 192 values are strictly observed
    # and all 191 step intervals inside the window are exactly 1 hour
    observed_windows = sliding_window_view(strictly_observed, WINDOW_LENGTH).all(axis=1)
    hourly_windows = sliding_window_view(hourly_steps, WINDOW_LENGTH - 1).all(axis=1)
    valid_window_mask = observed_windows & hourly_windows

    all_windows = sliding_window_view(scaled_series, WINDOW_LENGTH)
    valid_windows = all_windows[valid_window_mask]

    if len(valid_windows) == 0:
        raise ValueError(f"[{split_name}] No valid sliding windows generated.")

    # Verify target sub-windows contain 24 strictly observed readings per window
    target_observed_counts = sliding_window_view(strictly_observed, WINDOW_LENGTH)[
        valid_window_mask, INPUT_LENGTH:
    ].sum(axis=1)
    if not (target_observed_counts == FORECAST_HORIZON).all():
        raise ValueError(
            f"[{split_name}] Found target window without {FORECAST_HORIZON} strictly observed readings."
        )

    X = valid_windows[:, :INPUT_LENGTH][..., np.newaxis].astype(np.float32)
    y = valid_windows[:, INPUT_LENGTH:].astype(np.float32)

    rejected_windows = int(len(valid_window_mask) - len(valid_windows))
    return X, y, rejected_windows


def verify_saved_npz(
    npz_path: Path, expected_windows: int, split_name: str
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Reload a saved .npz file and validate keys, shapes, finiteness, and window counts."""
    if not npz_path.exists():
        raise FileNotFoundError(f"[{split_name}] Saved file not found: {npz_path}")

    with np.load(npz_path) as data:
        if "X" not in data.files or "y" not in data.files:
            raise ValueError(
                f"[{split_name}] Expected keys 'X' and 'y' in {npz_path}, got {data.files}."
            )

        X = data["X"]
        y = data["y"]

        if X.ndim != 3 or X.shape[1:] != (INPUT_LENGTH, 1):
            raise ValueError(
                f"[{split_name}] Invalid X shape {X.shape}; expected (samples, {INPUT_LENGTH}, 1)."
            )

        if y.ndim != 2 or y.shape[1:] != (FORECAST_HORIZON,):
            raise ValueError(
                f"[{split_name}] Invalid y shape {y.shape}; expected (samples, {FORECAST_HORIZON})."
            )

        if X.shape[0] != expected_windows or y.shape[0] != expected_windows:
            raise ValueError(
                f"[{split_name}] Sample count mismatch: expected {expected_windows}, "
                f"got X={X.shape[0]}, y={y.shape[0]}."
            )

        if not np.isfinite(X).all():
            raise ValueError(f"[{split_name}] Non-finite values found in X.")

        if not np.isfinite(y).all():
            raise ValueError(f"[{split_name}] Non-finite values found in y.")

        if int(np.isfinite(y).sum(axis=1).min()) != FORECAST_HORIZON:
            raise ValueError(
                f"[{split_name}] Not every target window has {FORECAST_HORIZON} finite values."
            )

        return X.shape, y.shape


def main() -> None:
    """Prepare scaled CNN-GRU sliding-window .npz files and verify all outputs."""
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    cnn_gru_dir = processed_dir / "cnn_gru"
    saved_models_dir = PROJECT_ROOT / "saved_models"

    split_files: Dict[str, Path] = {
        "train": processed_dir / "PJME_train_prepared.csv",
        "validation": processed_dir / "PJME_validation_prepared.csv",
        "test": processed_dir / "PJME_test_prepared.csv",
    }

    # 1. Load and validate all splits chronologically without crossing boundaries
    loaded_splits: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}
    for split_name, csv_path in split_files.items():
        loaded_splits[split_name] = load_and_validate_split(csv_path, split_name)

    # 2. Fit a single StandardScaler on strictly observed training PJME_MW values only
    train_df, train_observed_mask = loaded_splits["train"]
    scaler = fit_training_scaler(train_df, train_observed_mask)

    saved_models_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = saved_models_dir / "cnn_gru_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    print("Fitted StandardScaler on strictly observed training PJME_MW values:")
    print(f"  Scaler mean : {float(scaler.mean_[0]):.6f}")
    print(f"  Scaler scale: {float(scaler.scale_[0]):.6f}")
    print(f"  Saved scaler: {scaler_path}\n")

    # 3. Generate sliding windows per split, save compressed .npz files, and verify
    cnn_gru_dir.mkdir(parents=True, exist_ok=True)

    for split_name, (df, strictly_observed) in loaded_splits.items():
        X, y, rejected_windows = build_sliding_windows(
            df=df,
            strictly_observed=strictly_observed,
            scaler=scaler,
            split_name=split_name,
        )

        output_path = cnn_gru_dir / f"{split_name}.npz"
        np.savez_compressed(output_path, X=X, y=y)

        x_shape, y_shape = verify_saved_npz(
            npz_path=output_path,
            expected_windows=len(X),
            split_name=split_name,
        )

        print(f"Split: {split_name}")
        print(f"  Total rows           : {len(df)}")
        print(f"  Strictly observed    : {int(strictly_observed.sum())}")
        print(f"  Rejected windows     : {rejected_windows}")
        print(f"  Valid windows saved  : {len(X)}")
        print(f"  Verified X shape     : {x_shape}")
        print(f"  Verified y shape     : {y_shape}")
        print(f"  Saved file           : {output_path}\n")

    print("CNN-GRU data preparation and verification: PASS")


if __name__ == "__main__":
    main()
