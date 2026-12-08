"""NeuralProphet model configuration and training data loader for PJME load forecasting."""

import functools
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
from neuralprophet import NeuralProphet, save
from neuralprophet.time_dataset import TimeDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_neuralprophet_model() -> NeuralProphet:
    """Create and return a configured NeuralProphet model without training it."""
    # Configure NeuralProphet for 24-hour ahead forecasting using 168 hourly lags (7 days)
    model = NeuralProphet(
        n_forecasts=24,
        n_lags=168,
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=True,
        impute_missing=False,
        drop_missing=True,
        epochs=50,
        learning_rate=0.01,
        batch_size=256,
        accelerator="cpu",
    )
    return model


def _load_and_validate_dataset(filename: str, dataset_label: str) -> pd.DataFrame:
    """Load and validate a NeuralProphet CSV dataset without interpolating missing targets."""
    # Build the path relative to the project root
    data_path = PROJECT_ROOT / "dataset" / "processed" / filename

    if not data_path.exists():
        raise FileNotFoundError(f"{dataset_label} data file not found: {data_path}")

    # Read the CSV file as-is (do not interpolate or fill missing target values)
    df = pd.read_csv(data_path)

    # 1. Check that required columns 'ds' and 'y' exist
    required_columns = {"ds", "y"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"[{dataset_label}] Missing required column(s): {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(f"[{dataset_label}] Dataset is empty.")

    # 2. Parse timestamps and verify there are no missing or invalid values
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    if df["ds"].isna().any():
        raise ValueError(
            f"[{dataset_label}] Column 'ds' contains missing or invalid timestamps."
        )

    # 3. Verify timestamps have no duplicates and form a continuous hourly timeline
    if df["ds"].duplicated().any():
        raise ValueError(
            f"[{dataset_label}] Duplicate timestamps detected in column 'ds'."
        )

    if len(df) > 1:
        intervals = df["ds"].diff().dropna()
        if not (intervals == pd.Timedelta(hours=1)).all():
            raise ValueError(
                f"[{dataset_label}] Timestamps in column 'ds' are not hourly and continuous."
            )

    # 4. Validate target column 'y' is numeric while preserving genuine missing values (NaN)
    non_null_before = int(df["y"].notna().sum())
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    if int(df["y"].notna().sum()) != non_null_before:
        raise ValueError(
            f"[{dataset_label}] Column 'y' contains non-numeric values."
        )

    # 5. Ensure observed (non-missing) target values are non-negative
    observed_y = df["y"].dropna()
    if (observed_y < 0).any():
        raise ValueError(
            f"[{dataset_label}] Column 'y' contains negative observed values."
        )

    return df


def load_training_data() -> pd.DataFrame:
    """Load and validate the NeuralProphet training dataset."""
    return _load_and_validate_dataset("PJME_neuralprophet_train.csv", "Training")


def load_validation_data() -> pd.DataFrame:
    """Load and validate the NeuralProphet validation dataset."""
    return _load_and_validate_dataset(
        "PJME_neuralprophet_validation.csv", "Validation"
    )


def print_dataset_summary(dataset_label: str, df: pd.DataFrame) -> None:
    """Print record count, target availability, and date range for a validated dataset."""
    total_rows = len(df)
    observed_count = int(df["y"].notna().sum())
    missing_count = int(df["y"].isna().sum())

    print(f"\n{dataset_label} Dataset Summary:")
    print(f"  Validation        : PASS")
    print(f"  Record count      : {total_rows}")
    print(f"  Observed targets  : {observed_count}")
    print(f"  Missing targets   : {missing_count} (kept as NaN, not interpolated)")
    print(f"  Date range        : {df['ds'].min()} to {df['ds'].max()}")


def apply_neuralprophet_compatibility_patch() -> None:
    """Apply an idempotent patch so TimeDataset rebuilds samples after dropping NaN rows."""
    if getattr(TimeDataset.drop_nan_after_init, "_is_np_compat_patched", False):
        return

    original_drop_nan_after_init = TimeDataset.drop_nan_after_init

    @functools.wraps(original_drop_nan_after_init)
    def patched_drop_nan_after_init(self, df, predict_steps, drop_missing):
        original_drop_nan_after_init(self, df, predict_steps, drop_missing)
        if drop_missing:
            # Rebuild sample list so self.samples matches filtered self.inputs
            self.samples = self._split_nested_dict(self.inputs)

    patched_drop_nan_after_init._is_np_compat_patched = True
    TimeDataset.drop_nan_after_init = patched_drop_nan_after_init


def train_neuralprophet_model(
    epochs: Optional[int] = None,
) -> Tuple[NeuralProphet, Optional[pd.DataFrame]]:
    """Load train/validation data, fit a fresh NeuralProphet model, and return model and metrics."""
    # Load validated training and validation datasets (never load the test set here)
    train_df = load_training_data()
    val_df = load_validation_data()

    # Create a fresh configured NeuralProphet model
    model = create_neuralprophet_model()

    # Ensure TimeDataset rebuilds samples after drop_missing filtering before training
    apply_neuralprophet_compatibility_patch()

    # Fit the model on training data and evaluate on validation data per epoch
    metrics = model.fit(
        df=train_df,
        validation_df=val_df,
        freq="h",
        epochs=epochs,
        early_stopping=True,
        progress="bar",
        num_workers=0,
    )

    print("NeuralProphet training completed successfully.")

    # Save the trained NeuralProphet model using NeuralProphet's supported API
    saved_models_dir = PROJECT_ROOT / "saved_models"
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    model_path = saved_models_dir / "neuralprophet_model"
    save(model, str(model_path))

    # Save training metrics DataFrame as CSV
    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = outputs_dir / "neuralprophet_training_metrics.csv"
    if metrics is not None:
        metrics.to_csv(metrics_path, index=False)

    print(f"Saved trained model to   : {model_path}")
    if metrics is not None:
        print(f"Saved training metrics to: {metrics_path}")
    else:
        print("No training metrics returned; metrics CSV was not saved.")

    return model, metrics


def main() -> None:
    """Load training and validation data, initialize NeuralProphet, and print configuration."""
    print("Loading NeuralProphet training and validation datasets...")
    train_df = load_training_data()
    val_df = load_validation_data()

    print_dataset_summary("Training", train_df)
    print_dataset_summary("Validation", val_df)

    print("\nCreating NeuralProphet model...")
    model = create_neuralprophet_model()

    # Print the configured model parameters without starting model.fit()
    print("\nNeuralProphet Model Configuration:")
    print(f"  n_forecasts        : {model.n_forecasts}")
    print(f"  n_lags             : {model.n_lags}")
    print(f"  yearly_seasonality : {model.config_seasonality.yearly_arg}")
    print(f"  weekly_seasonality : {model.config_seasonality.weekly_arg}")
    print(f"  daily_seasonality  : {model.config_seasonality.daily_arg}")
    print(f"  impute_missing     : {model.config_missing.impute_missing}")
    print(f"  drop_missing       : {model.config_missing.drop_missing}")
    print(f"  epochs             : {model.config_train.epochs}")
    print(f"  learning_rate      : {model.config_train.learning_rate}")
    print(f"  batch_size         : {model.config_train.batch_size}")
    print(f"  accelerator        : {model.accelerator}")


if __name__ == "__main__":
    main()
