"""Dataset inspection script for PJME_hourly.csv."""

from pathlib import Path
from typing import Optional
import pandas as pd


def find_timestamp_column(df: pd.DataFrame) -> Optional[str]:
    """Return the most likely timestamp column name, or None if not found."""
    # Check for the standard column name in PJME_hourly.csv first
    if "Datetime" in df.columns:
        return "Datetime"

    # Fallback: look for any column name containing "date" or "time"
    for col in df.columns:
        col_lower = str(col).lower()
        if "date" in col_lower or "time" in col_lower:
            return col

    return None


def inspect_dataset(csv_path: Path) -> None:
    """Load the dataset in read-only mode and print summary information."""
    # Step 1: Load the CSV file safely without modifying the original file
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Could not find the dataset file at '{csv_path}'.")
        print("Please make sure 'PJME_hourly.csv' is placed inside 'dataset/raw/'.")
        return
    except pd.errors.EmptyDataError:
        print(f"Error: The file '{csv_path}' is empty and contains no data.")
        return
    except Exception as exc:
        print(f"Error: Failed to read '{csv_path}': {exc}")
        return

    print(f"Successfully loaded dataset from: {csv_path}\n")

    # Step 2: Display the first 10 rows
    print("=" * 60)
    print("1. FIRST 10 ROWS")
    print("=" * 60)
    print(df.head(10))
    print()

    # Step 3: Display the last 10 rows
    print("=" * 60)
    print("2. LAST 10 ROWS")
    print("=" * 60)
    print(df.tail(10))
    print()

    # Step 4: Display the column names
    print("=" * 60)
    print("3. COLUMN NAMES")
    print("=" * 60)
    print(list(df.columns))
    print()

    # Step 5: Display the dataset shape (rows and columns)
    print("=" * 60)
    print("4. DATASET SHAPE (ROWS, COLUMNS)")
    print("=" * 60)
    rows, cols = df.shape
    print(f"Shape: {df.shape} -> {rows} rows, {cols} columns")
    print()

    # Step 6: Display data types of each column
    print("=" * 60)
    print("5. DATA TYPES")
    print("=" * 60)
    print(df.dtypes)
    print()

    # Step 7: Check missing values in each column
    print("=" * 60)
    print("6. MISSING VALUES PER COLUMN")
    print("=" * 60)
    print(df.isna().sum())
    print()

    # Step 8: Check duplicate rows
    print("=" * 60)
    print("7. DUPLICATE ROWS")
    print("=" * 60)
    duplicate_count = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicate_count}")
    print()

    # Step 9: Display basic statistical information
    print("=" * 60)
    print("8. BASIC STATISTICAL SUMMARY")
    print("=" * 60)
    print(df.describe())
    print()

    # Step 10: Display the minimum and maximum timestamps
    print("=" * 60)
    print("9. MINIMUM AND MAXIMUM TIMESTAMPS")
    print("=" * 60)
    timestamp_col = find_timestamp_column(df)

    if timestamp_col is None:
        print("Could not identify a timestamp column in the dataset.")
    else:
        # Parse timestamps into a temporary Series so the DataFrame and CSV stay untouched
        timestamps = pd.to_datetime(df[timestamp_col], errors="coerce").dropna()

        if timestamps.empty:
            print(f"No valid timestamps found in column '{timestamp_col}'.")
        else:
            print(f"Timestamp column : {timestamp_col}")
            print(f"Minimum timestamp: {timestamps.min()}")
            print(f"Maximum timestamp: {timestamps.max()}")


def main() -> None:
    # Build the path relative to this script's folder (project root)
    project_root = Path(__file__).resolve().parent
    csv_path = project_root / "dataset" / "raw" / "PJME_hourly.csv"

    inspect_dataset(csv_path)


if __name__ == "__main__":
    main()
