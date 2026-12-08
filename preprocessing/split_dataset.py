
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

project_dir = Path(__file__).resolve().parent.parent

input_path = (
    project_dir / "dataset" / "processed" / "PJME_features.csv"
)

output_dir = project_dir / "dataset" / "processed"

# ==========================================
# STEP 2: LOAD FEATURE DATASET
# ==========================================

print("Loading feature dataset...")

df = pd.read_csv(input_path)
df["Datetime"] = pd.to_datetime(df["Datetime"])

required_columns = [
    "Datetime",
    "PJME_MW",
    "Original_Records",
    "Is_Interpolated",
    "Is_Aggregated"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

total_records = len(df)

# ==========================================
# STEP 3: VERIFY DATASET BEFORE SPLITTING
# ==========================================

print("\n========== INPUT DATA VERIFICATION ==========")

if total_records == 0:
    raise ValueError("Dataset is empty.")

if df["Datetime"].isna().any():
    raise ValueError("Datetime contains missing values.")

if not df["Datetime"].is_monotonic_increasing:
    raise ValueError("Dataset is not chronologically sorted.")

if df["Datetime"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

hourly_intervals = df["Datetime"].diff().dropna()

if not (hourly_intervals == pd.Timedelta(hours=1)).all():
    raise ValueError("Dataset does not have continuous hourly intervals.")

if (df["Is_Interpolated"] != df["PJME_MW"].isna()).any():
    raise ValueError("Missing load values and missing flags do not match.")

if (df["Is_Aggregated"] != (df["Original_Records"] > 1)).any():
    raise ValueError("Aggregation flags do not match original record counts.")

print("Chronological order: PASS")
print("Duplicate timestamps: 0")
print("Hourly intervals: PASS")
print("Missing-value flags: PASS")
print("Aggregation flags: PASS")

# ==========================================
# STEP 4: CALCULATE SPLIT SIZES
# ==========================================

train_end = int(total_records * 0.70)
validation_end = int(total_records * 0.85)

# ==========================================
# STEP 5: SPLIT WITHOUT SHUFFLING
# ==========================================

train_df = df.iloc[:train_end].copy()

validation_df = df.iloc[train_end:validation_end].copy()

test_df = df.iloc[validation_end:].copy()

# ==========================================
# STEP 6: VERIFY SPLIT CONTENTS
# ==========================================

splits = {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}

print("\n========== CHRONOLOGICAL DATA SPLIT ==========")

for name, data in splits.items():

    print(f"\n{name} dataset:")
    print("Records:", len(data))
    print("Start:", data["Datetime"].min())
    print("End:", data["Datetime"].max())

    print("Missing load values:", int(data["PJME_MW"].isna().sum()))

    print(
        "Aggregated timestamps:",
        int(data["Is_Aggregated"].sum())
    )

    print(
        "Observed target records:",
        int((data["Original_Records"] == 1).sum())
    )

# ==========================================
# STEP 7: VERIFY SPLIT BOUNDARIES
# ==========================================

print("\n========== SPLIT BOUNDARY CHECK ==========")

assert len(train_df) > 0
assert len(validation_df) > 0
assert len(test_df) > 0

assert train_df["Datetime"].max() < validation_df["Datetime"].min()

assert validation_df["Datetime"].max() < test_df["Datetime"].min()

assert (
    validation_df["Datetime"].iloc[0]
    - train_df["Datetime"].iloc[-1]
) == pd.Timedelta(hours=1)

assert (
    test_df["Datetime"].iloc[0]
    - validation_df["Datetime"].iloc[-1]
) == pd.Timedelta(hours=1)

print("Training → Validation boundary: PASS")
print("Validation → Testing boundary: PASS")

# ==========================================
# STEP 8: VERIFY RECORD COUNTS
# ==========================================

assert len(train_df) + len(validation_df) + len(test_df) == total_records

assert len(train_df) == train_end
assert len(validation_df) == validation_end - train_end
assert len(test_df) == total_records - validation_end

print("\nRecord count verification: PASS")

# ==========================================
# STEP 9: SAVE SPLIT DATASETS
# ==========================================

train_path = output_dir / "PJME_train.csv"
validation_path = output_dir / "PJME_validation.csv"
test_path = output_dir / "PJME_test.csv"

train_df.to_csv(train_path, index=False)
validation_df.to_csv(validation_path, index=False)
test_df.to_csv(test_path, index=False)

# ==========================================
# STEP 10: FINAL SUMMARY
# ==========================================

print("\n========== SPLITTING SUMMARY ==========")

print("Total records:", total_records)
print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Testing records:", len(test_df))

print("\nSaved files:")
print(train_path)
print(validation_path)
print(test_path)

print("\nALL CHRONOLOGICAL SPLIT CHECKS PASSED.")
print("CHRONOLOGICAL DATA SPLITTING COMPLETED.")
