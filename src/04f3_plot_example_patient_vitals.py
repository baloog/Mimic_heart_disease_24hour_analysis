import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from config import PROCESSED_DATA_DIR, FIGURES_DIR


VITAL_ORDER = ["heart_rate", "mean_bp", "respiratory_rate", "spo2", "temperature_c"]
BIN_EDGES = [0, 4, 8, 12, 16, 20, 24]
BIN_LABELS = ["0-4", "4-8", "8-12", "12-16", "16-20", "20-24"]


def hour_bin(h):
    # h in [0,24]
    for i in range(len(BIN_EDGES) - 1):
        if BIN_EDGES[i] <= h < BIN_EDGES[i + 1]:
            return BIN_LABELS[i]
    if h == 24:
        return BIN_LABELS[-1]
    return np.nan


def main():
    print("=== STEP 04f-3: Plot example patient vitals in 4-hour bins ===")

    examples = pd.read_csv(PROCESSED_DATA_DIR / "example_patients_trajectory_24h.csv")
    vitals = pd.read_csv(PROCESSED_DATA_DIR / "vitals_timeseries_24h.csv")

    keep_ids = set(examples["ICUSTAY_ID"].astype(int).tolist())
    vitals = vitals[vitals["ICUSTAY_ID"].isin(keep_ids)].copy()

    if vitals.empty:
        raise RuntimeError("No vitals found for selected example ICUSTAY_IDs.")

    # Bin hours
    vitals["bin"] = vitals["hours_from_intime"].apply(hour_bin)
    vitals = vitals.dropna(subset=["bin"])

    # Aggregate mean per bin/vital/patient
    agg = (
        vitals.groupby(["ICUSTAY_ID", "vital", "bin"])["value"]
        .mean()
        .reset_index()
    )

    # Pivot to a clean table for export
    wide = agg.pivot_table(index=["ICUSTAY_ID", "bin"], columns="vital", values="value").reset_index()

    # Add group labels
    wide = wide.merge(examples[["ICUSTAY_ID", "group"]], on="ICUSTAY_ID", how="left")

    # Ensure bin ordering
    wide["bin"] = pd.Categorical(wide["bin"], categories=BIN_LABELS, ordered=True)
    wide = wide.sort_values(["group", "ICUSTAY_ID", "bin"])

    out_csv = PROCESSED_DATA_DIR / "example_patient_vitals_4h_bins.csv"
    wide.to_csv(out_csv, index=False)
    print(f"[OK] Saved binned vitals table: {out_csv}")

    # ---------------------------------------
    # Plot style A: One plot per vital (3 lines)
    # ---------------------------------------
    for vital in VITAL_ORDER:
        if vital not in wide.columns:
            print(f"[WARN] Vital not present in binned table: {vital}")
            continue

        plt.figure(figsize=(8, 4))

        for _, row in examples.iterrows():
            pid = int(row["ICUSTAY_ID"])
            group = row["group"]

            sub = wide[wide["ICUSTAY_ID"] == pid]
            x = list(range(len(BIN_LABELS)))
            y = sub.set_index("bin").reindex(BIN_LABELS)[vital].values

            plt.plot(x, y, marker="o", label=f"{group} (ICU {pid})")

        plt.xticks(range(len(BIN_LABELS)), BIN_LABELS)
        plt.xlabel("Time since ICU admission (hours)")
        plt.ylabel(vital.replace("_", " "))
        plt.title(f"{vital.replace('_',' ').title()} over first 24 hours (4-hour bins)")
        plt.legend(fontsize=8)
        plt.tight_layout()

        out_fig = FIGURES_DIR / f"example_patients_{vital}_4h_bins.png"
        plt.savefig(out_fig)
        plt.close()
        print(f"[OK] Saved: {out_fig}")

    # ---------------------------------------
    # Plot style B: One plot per patient (5 vitals)
    # ---------------------------------------
    for _, row in examples.iterrows():
        pid = int(row["ICUSTAY_ID"])
        group = row["group"]

        sub = wide[wide["ICUSTAY_ID"] == pid].set_index("bin").reindex(BIN_LABELS)

        plt.figure(figsize=(9, 5))
        x = list(range(len(BIN_LABELS)))

        for vital in VITAL_ORDER:
            if vital in sub.columns:
                plt.plot(x, sub[vital].values, marker="o", label=vital.replace("_", " "))

        plt.xticks(range(len(BIN_LABELS)), BIN_LABELS)
        plt.xlabel("Time since ICU admission (hours)")
        plt.ylabel("Value (raw units)")
        plt.title(f"All vitals over 24h (4-hour bins) — {group} example (ICU {pid})")
        plt.legend(fontsize=8)
        plt.tight_layout()

        out_fig = FIGURES_DIR / f"example_patient_all_vitals_{group}_ICU{pid}.png"
        plt.savefig(out_fig)
        plt.close()
        print(f"[OK] Saved: {out_fig}")

    print("=== DONE ===")


if __name__ == "__main__":
    main()
