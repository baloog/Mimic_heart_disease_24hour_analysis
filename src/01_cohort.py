import pandas as pd

from config import (
    RAW_FILES,
    COHORT_24H_CSV,
)

def main():
    # --------------------------------------------------
    # 1. Load ICUSTAYS
    # --------------------------------------------------
    icu = pd.read_csv(
        RAW_FILES["ICUSTAYS"],
        usecols=["ICUSTAY_ID", "SUBJECT_ID", "HADM_ID", "INTIME", "OUTTIME"]
    )

    # --------------------------------------------------
    # 2. Convert timestamps
    # --------------------------------------------------
    icu["INTIME"] = pd.to_datetime(icu["INTIME"])
    icu["OUTTIME"] = pd.to_datetime(icu["OUTTIME"])

    # --------------------------------------------------
    # 3. Drop invalid ICU stays
    # --------------------------------------------------
    icu = icu.dropna(subset=["INTIME"])

    # --------------------------------------------------
    # 4. Sort for cleanliness
    # --------------------------------------------------
    icu = icu.sort_values(["SUBJECT_ID", "INTIME"]).reset_index(drop=True)

    # --------------------------------------------------
    # 5. Save cohort
    # --------------------------------------------------
    icu.to_csv(COHORT_24H_CSV, index=False)

    # --------------------------------------------------
    # 6. Basic sanity checks
    # --------------------------------------------------
    print("=== STEP 1: COHORT CREATION COMPLETE ===")
    print(f"Total ICU stays: {len(icu)}")
    print(f"Unique patients: {icu['SUBJECT_ID'].nunique()}")
    print(f"Saved to: {COHORT_24H_CSV}")

if __name__ == "__main__":
    main()
