
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

project_dir = Path(__file__).resolve().parent.parent

raw_path = project_dir / "dataset" / "raw" / "PJME_hourly.csv"

processed_dir = project_dir / "dataset" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

output_path = processed_dir / "PJME_cleaned.csv"


# ==========================================
# STEP 2: LOAD RAW DATA
# ==========================================

print("Loading PJME dataset...")

df = pd.read_csv(raw_path)

print("\nOriginal dataset shape:", df.shape)

df["Datetime"] = pd.to_datetime(
    df["Datetime"],
    errors="coerce"
)

df["PJME_MW"] = pd.to_numeric(
    df["PJME_MW"],
    errors="coerce"
)

if df["Datetime"].isna().any():
    raise ValueError("Invalid timestamps found. Cleaning stopped.")

if df["PJME_MW"].isna().any():
    raise ValueError("Missing load values found in raw data.")

print("Datetime conversion completed.")


# ==========================================
# STEP 3: HANDLE DUPLICATE TIMESTAMPS
# ==========================================

print("\n========== DUPLICATE HANDLING ==========")

grouped = df.groupby("Datetime").agg(
    PJME_MW=("PJME_MW", "mean"),
    Original_Records=("PJME_MW", "size")
)

aggregated_count = int(
    (grouped["Original_Records"] > 1).sum()
)

print("Unique timestamps:", len(grouped))
print("Timestamps with aggregated readings:", aggregated_count)


# ==========================================
# STEP 4: CREATE HOURLY TIMELINE
# ==========================================

print("\n========== HOURLY TIMELINE ==========")

full_timeline = pd.date_range(
    start=grouped.index.min(),
    end=grouped.index.max(),
    freq="h"
)

regularized = grouped.reindex(full_timeline)

regularized.index.name = "Datetime"

# Mark timestamps that were absent from the source.
regularized["Is_Interpolated"] = (
    regularized["Original_Records"].isna()
)

regularized["Is_Aggregated"] = (
    regularized["Original_Records"].fillna(0) > 1
)

regularized["Original_Records"] = (
    regularized["Original_Records"]
    .fillna(0)
    .astype(int)
)

missing_count = int(
    regularized["Is_Interpolated"].sum()
)

print("Expected hourly timestamps:", len(full_timeline))
print("Unavailable source timestamps:", missing_count)


# ==========================================
# STEP 5: PRESERVE MISSING VALUES
# ==========================================

print("\n========== MISSING VALUE HANDLING ==========")

# IMPORTANT:
# Do not interpolate here.
# Keep missing load values as NaN.
# Model-specific preparation will handle them
# without using future observations.

print(
    "Missing load values preserved:",
    regularized["PJME_MW"].isna().sum()
)


# ==========================================
# STEP 6: PREPARE FINAL DATASET
# ==========================================

cleaned_df = regularized.reset_index()

cleaned_df["Is_Interpolated"] = (
    cleaned_df["Is_Interpolated"].astype(bool)
)

cleaned_df["Is_Aggregated"] = (
    cleaned_df["Is_Aggregated"].astype(bool)
)

if cleaned_df["Datetime"].duplicated().any():
    raise ValueError("Duplicate timestamps remain.")

if not cleaned_df["Datetime"].is_monotonic_increasing:
    raise ValueError("Dataset is not chronologically sorted.")


# ==========================================
# STEP 7: SAVE CLEANED DATASET
# ==========================================

cleaned_df.to_csv(output_path, index=False)

print("\n========== CLEANING SUMMARY ==========")

print("Original records:", len(df))
print("Final records:", len(cleaned_df))
print("Aggregated timestamps:", aggregated_count)
print("Unavailable source timestamps:", missing_count)

print(
    "Missing load values preserved:",
    cleaned_df["PJME_MW"].isna().sum()
)

print(
    "Remaining duplicate timestamps:",
    cleaned_df["Datetime"].duplicated().sum()
)

print("\nFirst 5 cleaned records:")
print(cleaned_df.head())

print("\nLast 5 cleaned records:")
print(cleaned_df.tail())

print("\nCleaned dataset saved to:")
print(output_path)

print("\nCLEANING COMPLETED SUCCESSFULLY.")
