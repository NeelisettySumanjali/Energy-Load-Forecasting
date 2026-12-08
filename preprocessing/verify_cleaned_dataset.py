
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: DEFINE PATH
# ==========================================

project_dir = Path(__file__).resolve().parent.parent

file_path = (
    project_dir
    / "dataset"
    / "processed"
    / "PJME_cleaned.csv"
)

# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

df = pd.read_csv(file_path)

df["Datetime"] = pd.to_datetime(df["Datetime"])

print("========== CLEANED DATASET VERIFICATION ==========")

# ==========================================
# STEP 3: BASIC INFORMATION
# ==========================================

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

# ==========================================
# STEP 4: DATA QUALITY CHECKS
# ==========================================

print("\n========== DATA QUALITY ==========")

print("\nOriginal records:")
print(df["Original_Records"].sum())

print("\nAggregated timestamps:")
print(df["Is_Aggregated"].sum())

print("\nUnavailable source timestamps:")
print(df["Is_Interpolated"].sum())

print("\nMissing load values:")
print(df["PJME_MW"].isna().sum())

print("\nMissing values by column:")
print(df.isna().sum())

# ==========================================
# STEP 5: TIMESTAMP VALIDATION
# ==========================================

print("\n========== TIMESTAMP VALIDATION ==========")

print("\nDuplicate timestamps:")
print(df["Datetime"].duplicated().sum())

print("\nChronologically sorted:")
print(df["Datetime"].is_monotonic_increasing)

print("\nHourly interval check:")
print(df["Datetime"].diff().value_counts().head())

# ==========================================
# STEP 6: VERIFY MISSING VALUE FLAGS
# ==========================================

print("\n========== MISSING VALUE FLAG CHECK ==========")

flag_mismatch = (
    df["Is_Interpolated"] != df["PJME_MW"].isna()
).sum()

print("Missing-value flag mismatches:")
print(flag_mismatch)

# ==========================================
# STEP 7: VERIFY AGGREGATED RECORDS
# ==========================================

print("\n========== AGGREGATION CHECK ==========")

aggregation_mismatch = (
    df["Is_Aggregated"] != (df["Original_Records"] > 1)
).sum()

print("Aggregation flag mismatches:")
print(aggregation_mismatch)

# ==========================================
# STEP 8: AUTOMATIC VALIDATION
# ==========================================

print("\n========== FINAL VALIDATION ==========")

checks = {
    "No duplicate timestamps": not df["Datetime"].duplicated().any(),
    "Chronologically sorted": df["Datetime"].is_monotonic_increasing,
    "Missing flags correct": flag_mismatch == 0,
    "Aggregation flags correct": aggregation_mismatch == 0,
    "No missing Original_Records": df["Original_Records"].notna().all(),
    "No missing Datetime": df["Datetime"].notna().all(),
    "No negative load values": (df["PJME_MW"].dropna() >= 0).all(),
}

for check_name, passed in checks.items():
    print(f"{check_name}: {'PASS' if passed else 'FAIL'}")

if not all(checks.values()):
    raise ValueError("Dataset verification failed. Check the errors above.")

print("\nALL CLEANED DATASET CHECKS PASSED.")
