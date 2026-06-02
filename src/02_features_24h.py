import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from config import (
    COHORT_24H_CSV,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
)

# ------------------------------------------------------------
# ITEMID mapping (MIMIC-III common ITEMIDs)
# NOTE: multiple ITEMIDs can represent the same clinical variable.
# ------------------------------------------------------------
ITEMID_TO_VAR = {
    # Heart rate
    211: "heart_rate",
    220045: "heart_rate",

    # Respiratory rate
    618: "respiratory_rate",
    615: "respiratory_rate",
    220210: "respiratory_rate",
    224690: "respiratory_rate",

    # SpO2
    646: "spo2",
    220277: "spo2",

    # Systolic BP
    51: "systolic_bp",
    442: "systolic_bp",
    455: "systolic_bp",
    6701: "systolic_bp",
    220179: "systolic_bp",
    220050: "systolic_bp",

    # Diastolic BP
    8368: "diastolic_bp",
    8440: "diastolic_bp",
    8441: "diastolic_bp",
    8555: "diastolic_bp",
    220180: "diastolic_bp",
    220051: "diastolic_bp",

    # Mean arterial pressure
    456: "mean_bp",
    52: "mean_bp",
    6702: "mean_bp",
    443: "mean_bp",
    220052: "mean_bp",
    220181: "mean_bp",

    # Temperature (C and F; we'll normalize F→C)
    223762: "temperature_c",  # Celsius
    676: "temperature_c",
    223761: "temperature_f",  # Fahrenheit
    678: "temperature_f",
}

VARS = sorted(set(ITEMID_TO_VAR.values()))

def safe_slope_from_sums(n, sum_t, sum_y, sum_tt, sum_ty):
    """
    Compute slope of y vs t using aggregated sums:
    slope = (n*sum_ty - sum_t*sum_y) / (n*sum_tt - sum_t^2)
    Returns NaN if denominator is 0 or n < 2.
    """
    denom = (n * sum_tt) - (sum_t ** 2)
    numer = (n * sum_ty) - (sum_t * sum_y)
    slope = np.where((n >= 2) & (denom != 0), numer / denom, np.nan)
    return slope

def main():
    # --------------------------------------------------
    # 1) Load cohort and build time window map
    # --------------------------------------------------
    cohort = pd.read_csv(COHORT_24H_CSV)
    cohort["INTIME"] = pd.to_datetime(cohort["INTIME"])
    cohort["OUTTIME"] = pd.to_datetime(cohort["OUTTIME"], errors="coerce")

    cohort["window_end"] = cohort["INTIME"] + pd.Timedelta(hours=24)

    intime_map = dict(zip(cohort["ICUSTAY_ID"], cohort["INTIME"]))
    end_map = dict(zip(cohort["ICUSTAY_ID"], cohort["window_end"]))
    icu_set = set(cohort["ICUSTAY_ID"].tolist())

    # --------------------------------------------------
    # 2) Stream CHARTEVENTS in chunks
    # --------------------------------------------------
    chartevents_path = RAW_DATA_DIR / "CHARTEVENTS.csv"

    usecols = ["ICUSTAY_ID", "ITEMID", "CHARTTIME", "VALUENUM"]
    itemids = set(ITEMID_TO_VAR.keys())

    chunk_stats_list = []

    reader = pd.read_csv(
        chartevents_path,
        usecols=usecols,
        chunksize=1_000_000,          # adjust if needed
        low_memory=True
    )

    for i, chunk in enumerate(reader, start=1):
        # Keep only rows for our cohort ICU stays
        chunk = chunk[chunk["ICUSTAY_ID"].isin(icu_set)]

        # Keep only our selected ITEMIDs
        chunk = chunk[chunk["ITEMID"].isin(itemids)]

        # Drop rows without numeric value
        chunk = chunk.dropna(subset=["VALUENUM"])

        # Parse charttime
        chunk["CHARTTIME"] = pd.to_datetime(chunk["CHARTTIME"], errors="coerce")
        chunk = chunk.dropna(subset=["CHARTTIME"])

        # Map intime/endtime for each row’s ICU stay
        chunk["INTIME"] = chunk["ICUSTAY_ID"].map(intime_map)
        chunk["ENDTIME"] = chunk["ICUSTAY_ID"].map(end_map)

        # Filter to first 24 hours
        chunk = chunk[(chunk["CHARTTIME"] >= chunk["INTIME"]) & (chunk["CHARTTIME"] <= chunk["ENDTIME"])]

        if chunk.empty:
            continue

        # Map ITEMID → clinical variable name
        chunk["var"] = chunk["ITEMID"].map(ITEMID_TO_VAR)

        # Normalize temperature: Fahrenheit → Celsius
        # C = (F - 32) * 5/9
        is_temp_f = chunk["var"].eq("temperature_f")
        chunk.loc[is_temp_f, "VALUENUM"] = (chunk.loc[is_temp_f, "VALUENUM"] - 32) * (5.0 / 9.0)
        chunk.loc[is_temp_f, "var"] = "temperature_c"

        # Compute hours since ICU admission (t)
        chunk["t_hours"] = (chunk["CHARTTIME"] - chunk["INTIME"]).dt.total_seconds() / 3600.0
        y = chunk["VALUENUM"].astype(float)
        t = chunk["t_hours"].astype(float)

        # Per (ICUSTAY_ID, var) aggregated sums for mean/min/max + slope
        stats = chunk.groupby(["ICUSTAY_ID", "var"]).agg(
            n=("VALUENUM", "count"),
            sum_y=("VALUENUM", "sum"),
            min_y=("VALUENUM", "min"),
            max_y=("VALUENUM", "max"),
            sum_t=("t_hours", "sum"),
            sum_tt=("t_hours", lambda s: np.sum(np.square(s))),
            sum_ty=("VALUENUM", lambda s: np.nan)  # placeholder
        )

        # Compute sum_ty manually with aligned t and y
        # (groupby apply is heavy; we do a quick regroup on original chunk)
        sum_ty_df = chunk.assign(ty=t * y).groupby(["ICUSTAY_ID", "var"])["ty"].sum()
        stats["sum_ty"] = sum_ty_df

        chunk_stats_list.append(stats)

        if i % 5 == 0:
            print(f"[INFO] Processed {i} chunks... (stats blocks collected: {len(chunk_stats_list)})")

    if not chunk_stats_list:
        raise RuntimeError("No data found in CHARTEVENTS for the selected itemids within the first 24 hours.")

    # --------------------------------------------------
    # 3) Combine chunk-level stats into final stats
    # --------------------------------------------------
    all_stats = pd.concat(chunk_stats_list)

    final_stats = all_stats.groupby(["ICUSTAY_ID", "var"]).agg(
        n=("n", "sum"),
        sum_y=("sum_y", "sum"),
        min_y=("min_y", "min"),
        max_y=("max_y", "max"),
        sum_t=("sum_t", "sum"),
        sum_tt=("sum_tt", "sum"),
        sum_ty=("sum_ty", "sum"),
    ).reset_index()

    # Derived features
    final_stats["mean_y"] = final_stats["sum_y"] / final_stats["n"]
    final_stats["trend"] = safe_slope_from_sums(
        final_stats["n"].values,
        final_stats["sum_t"].values,
        final_stats["sum_y"].values,
        final_stats["sum_tt"].values,
        final_stats["sum_ty"].values,
    )

    # --------------------------------------------------
    # 4) Pivot to wide feature table
    # --------------------------------------------------
    feat = final_stats.pivot(index="ICUSTAY_ID", columns="var")

    # Create a flat column naming scheme
    wide = pd.DataFrame(index=feat.index)

    for var in sorted(final_stats["var"].unique()):
        wide[f"{var}_mean"] = feat["mean_y"][var]
        wide[f"{var}_min"] = feat["min_y"][var]
        wide[f"{var}_max"] = feat["max_y"][var]
        wide[f"{var}_trend"] = feat["trend"][var]
        wide[f"{var}_count"] = feat["n"][var]
        wide[f"{var}_missing"] = wide[f"{var}_count"].isna().astype(int)

    wide = wide.reset_index()

    # Join with cohort to keep all ICU stays (even if some have no measurements)
    wide = cohort[["ICUSTAY_ID"]].merge(wide, on="ICUSTAY_ID", how="left")

    # Save
    out_path = PROCESSED_DATA_DIR / "features_24h.csv"
    wide.to_csv(out_path, index=False)

    print("=== STEP 02 COMPLETE ===")
    print(f"Saved features to: {out_path}")
    print(f"Rows (ICU stays) : {len(wide)}")
    print(f"Columns (features): {wide.shape[1]}")

    # --------------------------------------------------
    # 5) Simple sanity visualization: missing values by feature
    # --------------------------------------------------
    missing_cols = [c for c in wide.columns if c.endswith("_missing")]
    missing_counts = wide[missing_cols].sum().sort_values(ascending=False)

    plt.figure(figsize=(10, 5))
    plt.bar(missing_counts.index, missing_counts.values)
    plt.xlabel("Feature")
    plt.ylabel("Number of ICU stays missing this feature")
    plt.title("Missing data summary for 24-hour features")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "missing_values_by_feature.png")
    plt.close()

    print(f"Saved figure: {FIGURES_DIR / 'missing_values_by_feature.png'}")

if __name__ == "__main__":
    main()
