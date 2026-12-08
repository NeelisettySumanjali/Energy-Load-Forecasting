"""Inspection script to check NeuralProphet training and validation datasets."""

from pathlib import Path
import numpy as np
import pandas as pd


def check_dataset(csv_path: Path, dataset_label: str) -> bool:
    """Inspect a NeuralProphet CSV file and return True if all checks pass."""
    print("=" * 60)
    print(f"Checking {dataset_label}: {csv_path}")
    print("=" * 60)

    if not csv_path.exists():
        print(f"Error: File not found at '{csv_path}'.")
        print(f"Result ({dataset_label}): FAIL\n")
        return False

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"Error reading CSV: {exc}")
        print(f"Result ({dataset_label}): FAIL\n")
        return False

    if "y" not in df.columns:
        print("Error: Column 'y' not found in dataset.")
        print(f"Result ({dataset_label}): FAIL\n")
        return False

    total_rows = len(df)
    raw_non_null = int(df["y"].notna().sum())
    y_numeric = pd.to_numeric(df["y"], errors="coerce")
    non_numeric_count = raw_non_null - int(y_numeric.notna().sum())

    missing_count = int(y_numeric.isna().sum())
    observed_y = y_numeric.dropna()
    observed_count = len(observed_y)

    pos_inf_count = int(np.isposinf(observed_y).sum())
    neg_inf_count = int(np.isneginf(observed_y).sum())
    all_observed_finite = bool(np.isfinite(observed_y).all()) if observed_count > 0 else False

    print(f"Total rows                    : {total_rows}")
    print(f"Missing values in 'y'         : {missing_count}")
    print(f"Observed values in 'y'        : {observed_count}")
    print(f"Positive infinite values in 'y': {pos_inf_count}")
    print(f"Negative infinite values in 'y': {neg_inf_count}")

    if non_numeric_count > 0:
        print(f"Non-numeric values in 'y'     : {non_numeric_count}")

    if observed_count > 0:
        # Pandas skipna=True ignores NaN values when computing summary statistics
        print(f"Minimum of 'y' (non-missing)  : {y_numeric.min():.4f}")
        print(f"Maximum of 'y' (non-missing)  : {y_numeric.max():.4f}")
        print(f"Mean of 'y' (non-missing)     : {y_numeric.mean():.4f}")
        print(f"Std dev of 'y' (non-missing)  : {y_numeric.std():.4f}")
        print(f"First 10 observed 'y' values  : {observed_y.head(10).tolist()}")
    else:
        print("Summary statistics            : N/A (no observed values)")
        print("First 10 observed 'y' values  : []")

    print(f"All observed values finite    : {all_observed_finite}")

    passed = (
        total_rows > 0
        and observed_count > 0
        and non_numeric_count == 0
        and pos_inf_count == 0
        and neg_inf_count == 0
        and all_observed_finite
    )
    status = "PASS" if passed else "FAIL"
    print(f"Result ({dataset_label}): {status}\n")
    return passed


def main() -> None:
    """Resolve dataset paths relative to project root and run checks."""
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "dataset" / "processed"

    datasets = [
        ("Training", processed_dir / "PJME_neuralprophet_train.csv"),
        ("Validation", processed_dir / "PJME_neuralprophet_validation.csv"),
    ]

    results = [check_dataset(path, label) for label, path in datasets]
    overall_status = "PASS" if all(results) else "FAIL"
    print(f"Overall Check Result: {overall_status}")


if __name__ == "__main__":
    main()
