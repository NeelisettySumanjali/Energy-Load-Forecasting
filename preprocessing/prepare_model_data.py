
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

project_dir = Path(__file__).resolve().parent.parent
processed_dir = project_dir / "dataset" / "processed"

files = {
    "train": processed_dir / "PJME_train.csv",
    "validation": processed_dir / "PJME_validation.csv",
    "test": processed_dir / "PJME_test.csv",
}

# ==========================================
# STEP 2: DEFINE MODEL FEATURES
# ==========================================

feature_columns = [
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "Quarter",
]

target_column = "PJME_MW"

required_columns = [
    "Datetime",
    target_column,
    "Original_Records",
    *feature_columns,
    "Is_Interpolated",
    "Is_Aggregated",
]

# ==========================================
# STEP 3: PREPARE EACH DATASET
# ==========================================

for split_name, file_path in files.items():

    print(f"\nPreparing {split_name.upper()} dataset...")

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])

    # --------------------------------------
    # Check required columns
    # --------------------------------------

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {split_name}: {missing_columns}"
        )

    # --------------------------------------
    # Verify original record counts
    # --------------------------------------

    if df["Original_Records"].isna().any():
        raise ValueError("Original_Records contains missing values.")

    if (df["Original_Records"] < 0).any():
        raise ValueError("Invalid negative Original_Records value.")

    # --------------------------------------
    # Create target quality indicators
    # --------------------------------------

    df["Is_Observed_Target"] = (
        (df["Original_Records"] == 1)
        & df[target_column].notna()
    )

    df["Is_Aggregated_Target"] = (
        (df["Original_Records"] > 1)
        & df[target_column].notna()
    )

    df["Is_Missing_Target"] = df[target_column].isna()

    # --------------------------------------
    # Verify target classifications
    # --------------------------------------

    if (
        df["Is_Interpolated"] != df["Is_Missing_Target"]
    ).any():
        raise ValueError(
            f"Missing target flag mismatch in {split_name}."
        )

    if (
        df["Is_Aggregated"]
        != (df["Original_Records"] > 1)
    ).any():
        raise ValueError(
            f"Aggregation flag mismatch in {split_name}."
        )

    if (
        df["Is_Observed_Target"]
        & df["Is_Aggregated_Target"]
    ).any():
        raise ValueError("Target classifications overlap.")

    classified_records = (
        df["Is_Observed_Target"].sum()
        + df["Is_Aggregated_Target"].sum()
        + df["Is_Missing_Target"].sum()
    )

    if classified_records != len(df):
        raise ValueError(
            f"Some targets are not classified in {split_name}."
        )

    # --------------------------------------
    # Select model preparation columns
    # --------------------------------------

    model_columns = [
        "Datetime",
        target_column,
        "Original_Records",
        *feature_columns,
        "Is_Interpolated",
        "Is_Aggregated",
        "Is_Observed_Target",
        "Is_Aggregated_Target",
        "Is_Missing_Target",
    ]

    model_df = df[model_columns].copy()

    # --------------------------------------
    # Save prepared dataset
    # --------------------------------------

    output_path = (
        processed_dir / f"PJME_{split_name}_prepared.csv"
    )

    model_df.to_csv(output_path, index=False)

    # ======================================
    # STEP 4: DISPLAY PREPARATION SUMMARY
    # ======================================

    print("\n========== DATA QUALITY SUMMARY ==========")

    print("Total records:", len(model_df))

    print(
        "Strictly observed targets:",
        int(model_df["Is_Observed_Target"].sum())
    )

    print(
        "Aggregated targets:",
        int(model_df["Is_Aggregated_Target"].sum())
    )

    print(
        "Missing targets:",
        int(model_df["Is_Missing_Target"].sum())
    )

    print(
        "Missing load values preserved:",
        int(model_df[target_column].isna().sum())
    )

    print("Target classification: PASS")

    print("\nSaved:", output_path)

# ==========================================
# STEP 5: COMPLETION
# ==========================================

print("\n==========================================")
print("ALL DATASETS PREPARED SUCCESSFULLY.")
print("MODEL DATA PREPARATION COMPLETED.")
print("==========================================")
