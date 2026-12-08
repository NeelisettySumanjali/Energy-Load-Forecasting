
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

project_dir = Path(__file__).resolve().parent.parent
processed_dir = project_dir / "dataset" / "processed"

files = {
    "Training": "PJME_train_prepared.csv",
    "Validation": "PJME_validation_prepared.csv",
    "Testing": "PJME_test_prepared.csv",
}

target_column = "PJME_MW"

feature_columns = [
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "Quarter",
]

quality_columns = [
    "Is_Interpolated",
    "Is_Aggregated",
    "Is_Observed_Target",
    "Is_Aggregated_Target",
    "Is_Missing_Target",
]

total_records = 0
total_observed = 0
total_aggregated = 0
total_missing = 0

# ==========================================
# STEP 2: VERIFY EACH PREPARED DATASET
# ==========================================

for name, filename in files.items():

    print(f"\n========== {name.upper()} DATASET ==========")

    file_path = processed_dir / filename

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    df["Datetime"] = pd.to_datetime(df["Datetime"])

    # --------------------------------------
    # Check required columns
    # --------------------------------------

    required_columns = [
        "Datetime",
        target_column,
        "Original_Records",
        *feature_columns,
        *quality_columns,
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # --------------------------------------
    # Basic dataset checks
    # --------------------------------------

    print("Shape:", df.shape)

    assert len(df) > 0
    assert df["Datetime"].notna().all()
    assert df["Datetime"].is_monotonic_increasing
    assert df["Datetime"].is_unique

    print("Chronological order: PASS")
    print("Duplicate timestamps:", df["Datetime"].duplicated().sum())

    # --------------------------------------
    # Missing-value verification
    # --------------------------------------

    missing_by_column = df.isna().sum()

    print("\nMissing values by column:")
    print(missing_by_column)

    non_target_missing = missing_by_column.drop(target_column).sum()

    assert non_target_missing == 0, (
        "Unexpected missing values outside target column."
    )

    missing_targets = int(df[target_column].isna().sum())

    assert (
        df["Is_Missing_Target"] == df[target_column].isna()
    ).all()

    assert (
        df["Is_Interpolated"] == df["Is_Missing_Target"]
    ).all()

    print("Missing target flags: PASS")

    # --------------------------------------
    # Target classification verification
    # --------------------------------------

    observed = int(df["Is_Observed_Target"].sum())
    aggregated = int(df["Is_Aggregated_Target"].sum())

    assert (
        df["Is_Observed_Target"]
        == (
            (df["Original_Records"] == 1)
            & df[target_column].notna()
        )
    ).all()

    assert (
        df["Is_Aggregated_Target"]
        == (
            (df["Original_Records"] > 1)
            & df[target_column].notna()
        )
    ).all()

    assert (
        df["Is_Aggregated"]
        == (df["Original_Records"] > 1)
    ).all()

    assert (
        observed + aggregated + missing_targets
    ) == len(df)

    print("\nStrictly observed targets:", observed)
    print("Aggregated targets:", aggregated)
    print("Missing targets:", missing_targets)
    print("Target classification: PASS")

    # --------------------------------------
    # Calendar feature verification
    # --------------------------------------

    assert df[feature_columns].notna().all().all()
    assert df["Hour"].between(0, 23).all()
    assert df["Month"].between(1, 12).all()
    assert df["DayOfWeek"].between(0, 6).all()
    assert df["Quarter"].between(1, 4).all()

    assert (
        df["IsWeekend"]
        == (df["DayOfWeek"] >= 5).astype(int)
    ).all()

    print("Calendar features: PASS")

    # --------------------------------------
    # Hourly continuity verification
    # --------------------------------------

    intervals = df["Datetime"].diff().dropna()

    assert (
        intervals == pd.Timedelta(hours=1)
    ).all()

    print("Hourly continuity: PASS")

    # --------------------------------------
    # Update overall totals
    # --------------------------------------

    total_records += len(df)
    total_observed += observed
    total_aggregated += aggregated
    total_missing += missing_targets

# ==========================================
# STEP 3: DISPLAY FINAL VERIFICATION
# ==========================================

print("\n==========================================")
print("FINAL MODEL DATA VERIFICATION")
print("==========================================")

print("Total records:", total_records)
print("Strictly observed targets:", total_observed)
print("Aggregated targets:", total_aggregated)
print("Missing targets:", total_missing)

assert total_records == 145392
assert total_observed == 145358
assert total_aggregated == 4
assert total_missing == 30

print("\nALL PREPARED DATASETS VERIFIED SUCCESSFULLY.")
