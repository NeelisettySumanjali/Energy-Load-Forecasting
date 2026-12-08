
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

project_dir = Path(__file__).resolve().parent.parent

input_path = (
    project_dir
    / "dataset"
    / "processed"
    / "PJME_cleaned.csv"
)

output_path = (
    project_dir
    / "dataset"
    / "processed"
    / "PJME_features.csv"
)


# ==========================================
# STEP 2: LOAD CLEANED DATASET
# ==========================================

print("Loading cleaned PJME dataset...")

df = pd.read_csv(input_path)

df["Datetime"] = pd.to_datetime(df["Datetime"])

print("\nOriginal dataset shape:")
print(df.shape)


# ==========================================
# STEP 3: EXTRACT CALENDAR FEATURES
# ==========================================

print("\nExtracting calendar features...")

df["Year"] = df["Datetime"].dt.year
df["Month"] = df["Datetime"].dt.month
df["Day"] = df["Datetime"].dt.day
df["Hour"] = df["Datetime"].dt.hour

df["DayOfWeek"] = df["Datetime"].dt.dayofweek

df["IsWeekend"] = (
    df["DayOfWeek"] >= 5
).astype(int)

df["Quarter"] = df["Datetime"].dt.quarter


# ==========================================
# STEP 4: VERIFY FEATURE VALUES
# ==========================================

print("\n========== FEATURE VERIFICATION ==========")

# Calendar features must not contain missing values.
calendar_columns = [
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "Quarter"
]

if df[calendar_columns].isna().any().any():
    raise ValueError("Missing calendar feature values detected.")

if not df["Hour"].between(0, 23).all():
    raise ValueError("Invalid hour values detected.")

if not df["Month"].between(1, 12).all():
    raise ValueError("Invalid month values detected.")

if not df["DayOfWeek"].between(0, 6).all():
    raise ValueError("Invalid day-of-week values detected.")

if not df["Quarter"].between(1, 4).all():
    raise ValueError("Invalid quarter values detected.")

if not (
    df["IsWeekend"] == (df["DayOfWeek"] >= 5).astype(int)
).all():
    raise ValueError("Weekend feature verification failed.")

# Preserve the missing load values.
missing_load_count = int(df["PJME_MW"].isna().sum())

missing_flag_mismatch = (
    df["Is_Interpolated"] != df["PJME_MW"].isna()
).sum()

if missing_flag_mismatch != 0:
    raise ValueError("Missing load flags do not match missing values.")

print("Calendar features verified.")
print("Missing load values preserved:", missing_load_count)

print("\nNew columns:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head())

print("\nMissing values:")
print(df.isna().sum())

print("\nWeekend distribution:")
print(df["IsWeekend"].value_counts())

print("\nHour range:")
print(df["Hour"].min(), "to", df["Hour"].max())

print("\nMonth range:")
print(df["Month"].min(), "to", df["Month"].max())


# ==========================================
# STEP 5: SAVE FEATURE DATASET
# ==========================================

df.to_csv(output_path, index=False)

print("\n========== FEATURE ENGINEERING SUMMARY ==========")

print("Final dataset shape:", df.shape)
print("Missing load values:", missing_load_count)
print("Calendar feature count:", len(calendar_columns))

print("\nSaved to:")
print(output_path)

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY.")
