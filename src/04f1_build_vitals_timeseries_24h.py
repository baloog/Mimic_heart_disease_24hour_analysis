import pandas as pd
import numpy as np

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR


# ------------------------------------
# ITEMIDs for common vitals in MIMIC-III
# ------------------------------------
VITAL_ITEMIDS = {
    "heart_rate": [211, 220045],
    "mean_bp": [456, 52, 6702, 220052],
    "respiratory_rate": [618, 220210],
    "spo2": [646, 220277],
    "temperature_c": [223761, 676]
}


def main():
    print("=== STEP 04f-1: Build 24h vitals time-series ===")

    # Load cohort ICU stays
    cohort = pd.read_csv(
        PROCESSED_DATA_DIR / "cohort_24h.csv",
        usecols=["ICUSTAY_ID", "INTIME"]
    )
    cohort["INTIME"] = pd.to_datetime(cohort["INTIME"])

    icu_ids = set(cohort["ICUSTAY_ID"].unique())

    # Map ITEMID -> vital name
    itemid_to_vital = {}
    for vital, ids in VITAL_ITEMIDS.items():
        for i in ids:
            itemid_to_vital[i] = vital

    keep_itemids = set(itemid_to_vital.keys())

    out_rows = []

    chunksize = 2_000_000
    path = RAW_DATA_DIR / "CHARTEVENTS.csv"

    print("Reading CHARTEVENTS in chunks...")

    for chunk in pd.read_csv(
        path,
        usecols=["ICUSTAY_ID", "ITEMID", "CHARTTIME", "VALUENUM"],
        chunksize=chunksize
    ):
        chunk = chunk.dropna(subset=["ICUSTAY_ID", "ITEMID", "VALUENUM"])
        chunk = chunk[chunk["ICUSTAY_ID"].isin(icu_ids)]
        chunk = chunk[chunk["ITEMID"].isin(keep_itemids)]

        if chunk.empty:
            continue

        chunk["CHARTTIME"] = pd.to_datetime(chunk["CHARTTIME"])
        chunk = chunk.merge(cohort, on="ICUSTAY_ID", how="left")

        # Compute hours since ICU admission
        chunk["hours_from_intime"] = (
            (chunk["CHARTTIME"] - chunk["INTIME"]).dt.total_seconds() / 3600
        )

        # Keep only first 24h
        chunk = chunk[(chunk["hours_from_intime"] >= 0) & (chunk["hours_from_intime"] <= 24)]

        if chunk.empty:
            continue

        chunk["vital"] = chunk["ITEMID"].map(itemid_to_vital)
        chunk = chunk[["ICUSTAY_ID", "hours_from_intime", "vital", "VALUENUM"]]
        chunk.rename(columns={"VALUENUM": "value"}, inplace=True)

        out_rows.append(chunk)

        print(f"Processed chunk, rows kept: {len(chunk)}")

    if not out_rows:
        raise RuntimeError("No vitals extracted — check CHARTEVENTS path or ITEMIDs")

    vitals_df = pd.concat(out_rows, ignore_index=True)

    out_file = PROCESSED_DATA_DIR / "vitals_timeseries_24h.csv"
    vitals_df.to_csv(out_file, index=False)

    print(f"[OK] Saved: {out_file}")
    print("=== DONE ===")


if __name__ == "__main__":
    main()
