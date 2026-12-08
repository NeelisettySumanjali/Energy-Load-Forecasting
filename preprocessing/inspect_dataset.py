
import pandas as pd
from pathlib import Path

# Locate the project directory
project_dir = Path(__file__).resolve().parent.parent

# Dataset location
dataset_path = project_dir / "dataset" / "raw" / "PJME_hourly.csv"

# Check whether the dataset exists
if not dataset_path.exists():
    print("Dataset not found!")
    raise FileNotFoundError(dataset_path)

# Load the dataset
df = pd.read_csv(dataset_path)

print("\n========== DATASET INFORMATION ==========")

# Display first five records
print("\nFirst 5 records:")
print(df.head())

# Display column names
print("\nColumn names:")
print(df.columns.tolist())

# Display dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Display data types
print("\nData types:")
print(df.dtypes)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate records:")
print(df.duplicated().sum())

print("\n========== INSPECTION COMPLETED ==========")


# ==========================================
# TIME SERIES VALIDATION
# ==========================================

print("\n========== TIME SERIES VALIDATION ==========")

# Convert Datetime column into datetime format
df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")

# Check date range
print("\nStarting date:")
print(df["Datetime"].min())

print("\nEnding date:")
print(df["Datetime"].max())

# Check invalid timestamps
print("\nInvalid timestamps:")
print(df["Datetime"].isna().sum())

# Check chronological order
print("\nChronologically sorted:")
print(df["Datetime"].is_monotonic_increasing)

# Check duplicate timestamps
print("\nDuplicate timestamps:")
print(df["Datetime"].duplicated().sum())

# Check missing hourly intervals
sorted_dates = df["Datetime"].dropna().sort_values()

time_differences = sorted_dates.diff()

missing_intervals = (time_differences > pd.Timedelta(hours=1)).sum()

print("\nGaps between hourly records:")
print(missing_intervals)

print("\n========== VALIDATION COMPLETED ==========")


# ==========================================
# INVESTIGATE DATASET ISSUES
# ==========================================

print("\n========== INVESTIGATING ISSUES ==========")

# Sort records chronologically
df_sorted = df.sort_values("Datetime").reset_index(drop=True)

# Investigate duplicate timestamps
duplicates = df_sorted[
    df_sorted["Datetime"].duplicated(keep=False)
]

print("\nDuplicate timestamp records:")
print(duplicates.to_string(index=False))

# Calculate consecutive timestamp differences
df_sorted["Previous_Datetime"] = df_sorted["Datetime"].shift(1)

df_sorted["Gap_Duration"] = (
    df_sorted["Datetime"] - df_sorted["Previous_Datetime"]
)

# Identify gaps greater than one hour
gaps = df_sorted[
    df_sorted["Gap_Duration"] > pd.Timedelta(hours=1)
]

print("\n========== TIME GAP INVESTIGATION ==========")

print(
    gaps[
        ["Previous_Datetime", "Datetime", "Gap_Duration"]
    ].to_string(index=False)
)

print("\nTotal detected time gaps:", len(gaps))

print("\n========== INVESTIGATION COMPLETED ==========")


# ==========================================
# INVESTIGATE UNUSUAL GAP AND ROW ORDER
# ==========================================

df_sorted = df.sort_values("Datetime").reset_index(drop=True)

# Inspect records around December 10, 2010
print("\n========== DECEMBER 2010 INVESTIGATION ==========")

start_date = pd.Timestamp("2010-12-09")
end_date = pd.Timestamp("2010-12-11")

december_records = df_sorted[
    (df_sorted["Datetime"] >= start_date) &
    (df_sorted["Datetime"] < end_date)
]

print(december_records.to_string(index=False))

# Check original row order
print("\n========== ORIGINAL DATASET ORDER ==========")

print("\nFirst 10 original records:")
print(df[["Datetime", "PJME_MW"]].head(10).to_string(index=False))

print("\nLast 10 original records:")
print(df[["Datetime", "PJME_MW"]].tail(10).to_string(index=False))

# Find places where timestamps move backwards
original_diff = df["Datetime"].diff()

backward_records = df.loc[
    original_diff < pd.Timedelta(0),
    ["Datetime", "PJME_MW"]
].copy()

print("\nNumber of backward timestamp transitions:")
print(len(backward_records))

print("\nFirst 10 backward transitions:")
print(backward_records.head(10).to_string(index=False))

print("\n========== INVESTIGATION COMPLETED ==========")


# ==========================================
# INVESTIGATE DUPLICATE DATE DETAILS
# ==========================================

print("\n========== DUPLICATE DATE DETAILS ==========")

duplicate_dates = [
    "2014-11-02",
    "2015-11-01",
    "2016-11-06",
    "2017-11-05"
]

for date in duplicate_dates:
    print(f"\nRecords around {date}:")

    target_date = pd.Timestamp(date)

    start = target_date
    end = target_date + pd.Timedelta(days=1)

    records = df_sorted[
        (df_sorted["Datetime"] >= start) &
        (df_sorted["Datetime"] < end)
    ]

    print(records.to_string(index=False))

print("\n========== DUPLICATE DATE INVESTIGATION COMPLETED ==========")

# ==========================================
# CHECK AUTUMN TRANSITION DAILY RECORD COUNTS
# ==========================================

print("\n========== AUTUMN TRANSITION RECORD COUNTS ==========")

autumn_dates = [
    "2002-10-27",
    "2003-10-26",
    "2004-10-31",
    "2005-10-30",
    "2006-10-29",
    "2007-11-04",
    "2008-11-02",
    "2009-11-01",
    "2010-11-07",
    "2011-11-06",
    "2012-11-04",
    "2013-11-03",
    "2014-11-02",
    "2015-11-01",
    "2016-11-06",
    "2017-11-05"
]

for date in autumn_dates:
    target_date = pd.Timestamp(date).date()

    day_records = df_sorted[
        df_sorted["Datetime"].dt.date == target_date
    ]

    print(f"{date}: {len(day_records)} records")

print("\n========== CHECK COMPLETED ==========")
