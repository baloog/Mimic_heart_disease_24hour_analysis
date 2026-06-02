import pandas as pd
import matplotlib.pyplot as plt

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR

def main():
    # Inputs
    cohort = pd.read_csv(PROCESSED_DATA_DIR / "cohort_24h.csv", usecols=["ICUSTAY_ID", "HADM_ID"])
    clusters = pd.read_csv(PROCESSED_DATA_DIR / "cluster_assignments_24h.csv")
    admissions = pd.read_csv(RAW_DATA_DIR / "ADMISSIONS.csv", usecols=["HADM_ID", "HOSPITAL_EXPIRE_FLAG"])

    # Merge: ICU stay -> cluster -> mortality
    df = cohort.merge(clusters, on="ICUSTAY_ID", how="inner").merge(admissions, on="HADM_ID", how="left")

    # Clean mortality
    df["HOSPITAL_EXPIRE_FLAG"] = df["HOSPITAL_EXPIRE_FLAG"].fillna(0).astype(int)

    # Summary
    summary = df.groupby("cluster").agg(
        n_icu_stays=("ICUSTAY_ID", "count"),
        deaths=("HOSPITAL_EXPIRE_FLAG", "sum"),
        mortality_rate=("HOSPITAL_EXPIRE_FLAG", "mean"),
    ).reset_index()

    summary["mortality_percent"] = summary["mortality_rate"] * 100

    out_csv = PROCESSED_DATA_DIR / "cluster_mortality_summary.csv"
    summary.to_csv(out_csv, index=False)

    print("=== Mortality by cluster ===")
    print(summary)

    # Plot
    plt.figure(figsize=(7, 5))
    plt.bar(summary["cluster"].astype(str), summary["mortality_percent"])
    plt.xlabel("Cluster")
    plt.ylabel("In-hospital mortality (%)")
    plt.title("Mortality rate by physiology phenotype (cluster)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "cluster_mortality_bar.png")
    plt.close()

    print(f"\nSaved: {out_csv}")
    print(f"Saved: {FIGURES_DIR / 'cluster_mortality_bar.png'}")

if __name__ == "__main__":
    main()
