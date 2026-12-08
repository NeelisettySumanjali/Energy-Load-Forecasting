
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

project_dir = Path(__file__).resolve().parent.parent
processed_dir = project_dir / "dataset" / "processed"

files = {
    "train": processed_dir / "PJME_train_prepared.csv",
    "validation": processed_dir / "PJME_validation_prepared.csv",
    "test": processed_dir / "PJME_test_prepared.csv",
}

# ==========================================
# STEP 2: PREPARE EACH DATASET
# ==========================================

for split_name, file_path in files.items():

    print(f"\nPreparing NeuralProphet {split_name} data...")

    df = pd.read_csv(file_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])

    # Preserve every timestamp.
    # Only genuine observations are retained as target labels.
    model_df = pd.DataFrame({
        "ds": df["Datetime"],
        "y": df["PJME_MW"].where(
            df["Is_Observed_Target"].astype(bool)
        )
    })

    model_df = model_df.sort_values("ds").reset_index(drop=True)

    # ======================================
    # STEP 3: VERIFY HOURLY TIMELINE
    # ======================================

    if model_df["ds"].isna().any():
        raise ValueError("Missing timestamps detected.")

    if model_df["ds"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    intervals = model_df["ds"].diff().dropna()

    if not (intervals == pd.Timedelta(hours=1)).all():
        raise ValueError("Hourly timeline is not continuous.")

    # ======================================
    # STEP 4: VERIFY TARGET VALUES
    # ======================================

    missing_targets = int(model_df["y"].isna().sum())
    observed_targets = int(model_df["y"].notna().sum())

    if (model_df["y"].dropna() < 0).any():
        raise ValueError("Negative load values detected.")

    # ======================================
    # STEP 5: SAVE DATASET
    # ======================================

    output_path = (
        processed_dir
        / f"PJME_neuralprophet_{split_name}.csv"
    )

    model_df.to_csv(output_path, index=False)

    print("Total hourly timestamps:", len(model_df))
    print("Observed targets:", observed_targets)
    print("Unavailable targets:", missing_targets)
    print("Missing timestamps:", int(intervals.ne(
        pd.Timedelta(hours=1)
    ).sum()))
    print("Hourly continuity: PASS")
    print("Saved:", output_path)

print("\nNEURALPROPHET DATA PREPARATION COMPLETED.")
