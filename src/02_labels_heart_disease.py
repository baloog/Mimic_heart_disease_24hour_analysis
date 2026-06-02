import pandas as pd

from config import (
    RAW_DATA_DIR,
    COHORT_24H_CSV,
    PROCESSED_DATA_DIR,
)

def is_heart_disease(icd9_code: str) -> bool:
    """
    Returns True if ICD-9 code corresponds to heart / circulatory disease.
    ICD-9 range: 390–459
    """
    if pd.isna(icd9_code):
        return False

    try:
        code_num = float(icd9_code)
        return 390 <= code_num <= 459
    except ValueError:
        return False

def main():
    # --------------------------------------------------
    # 1. Load cohort
    # --------------------------------------------------
    cohort = pd.read_csv(COHORT_24H_CSV)

    # --------------------------------------------------
    # 2. Load ICD diagnoses
    # --------------------------------------------------
    diagnoses = pd.read_csv(
        RAW_DATA_DIR / "DIAGNOSES_ICD.csv",
        usecols=["HADM_ID", "ICD9_CODE"]
    )

    # --------------------------------------------------
    # 3. Identify heart disease admissions
    # --------------------------------------------------
    diagnoses["heart_disease"] = diagnoses["ICD9_CODE"].apply(is_heart_disease)

    hadm_with_hd = (
        diagnoses.groupby("HADM_ID")["heart_disease"]
        .any()
        .reset_index()
    )

    # --------------------------------------------------
    # 4. Merge labels with cohort
    # --------------------------------------------------
    labels = cohort.merge(
        hadm_with_hd,
        on="HADM_ID",
        how="left"
    )

    # Admissions with no ICD info → no heart disease
    labels["heart_disease"] = labels["heart_disease"].fillna(False).astype(int)

    # --------------------------------------------------
    # 5. Save label file
    # --------------------------------------------------
    output_path = PROCESSED_DATA_DIR / "labels_heart_disease.csv"
    labels[["ICUSTAY_ID", "HADM_ID", "heart_disease"]].to_csv(
        output_path,
        index=False
    )

    # --------------------------------------------------
    # 6. Sanity check
    # --------------------------------------------------
    print("=== STEP 02: HEART DISEASE LABELS CREATED ===")
    print(labels["heart_disease"].value_counts())
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    main()
