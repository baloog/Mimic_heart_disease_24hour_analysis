import pandas as pd
import matplotlib.pyplot as plt

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR


def main():
    print("=== STEP 04d: Mortality vs Trajectory (overall + per cluster) ===")

    # Inputs
    cohort = pd.read_csv(PROCESSED_DATA_DIR / "cohort_24h.csv", usecols=["ICUSTAY_ID", "HADM_ID"])
    clusters = pd.read_csv(PROCESSED_DATA_DIR / "cluster_assignments_24h.csv")
    traj = pd.read_csv(PROCESSED_DATA_DIR / "patient_trajectory_labels_24h.csv")
    admissions = pd.read_csv(RAW_DATA_DIR / "ADMISSIONS.csv", usecols=["HADM_ID", "HOSPITAL_EXPIRE_FLAG"])

    # Merge to get mortality per ICU stay
    df = (cohort.merge(clusters, on="ICUSTAY_ID", how="inner")
                .merge(traj, on="ICUSTAY_ID", how="inner")
                .merge(admissions, on="HADM_ID", how="left"))

    df["HOSPITAL_EXPIRE_FLAG"] = df["HOSPITAL_EXPIRE_FLAG"].fillna(0).astype(int)

    # -------------------------
    # 1) Overall mortality by trajectory
    # -------------------------
    overall = (df.groupby("trajectory_label")
                 .agg(n=("ICUSTAY_ID", "count"),
                      deaths=("HOSPITAL_EXPIRE_FLAG", "sum"),
                      mortality_rate=("HOSPITAL_EXPIRE_FLAG", "mean"))
                 .reset_index())

    overall["mortality_percent"] = (overall["mortality_rate"] * 100).round(3)
    overall = overall.sort_values("mortality_percent", ascending=False)

    out_overall = PROCESSED_DATA_DIR / "mortality_by_trajectory_overall.csv"
    overall.to_csv(out_overall, index=False)

    print("\n[Overall] Mortality by trajectory:")
    print(overall)

    # Plot overall
    plt.figure(figsize=(7, 4))
    plt.bar(overall["trajectory_label"].astype(str), overall["mortality_percent"])
    plt.xlabel("Trajectory label")
    plt.ylabel("In-hospital mortality (%)")
    plt.title("Mortality by 24h trajectory (overall)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "mortality_by_trajectory_overall.png")
    plt.close()

    # -------------------------
    # 2) Mortality by trajectory within each cluster
    # -------------------------
    by_cluster_traj = (df.groupby(["cluster", "trajectory_label"])
                         .agg(n=("ICUSTAY_ID", "count"),
                              deaths=("HOSPITAL_EXPIRE_FLAG", "sum"),
                              mortality_rate=("HOSPITAL_EXPIRE_FLAG", "mean"))
                         .reset_index())
    by_cluster_traj["mortality_percent"] = (by_cluster_traj["mortality_rate"] * 100).round(3)

    out_detail = PROCESSED_DATA_DIR / "mortality_by_cluster_and_trajectory.csv"
    by_cluster_traj.to_csv(out_detail, index=False)

    print("\n[By cluster + trajectory] Mortality table saved.")
    print(out_detail)

    # Pivot to heatmap-like matrix (clusters as rows, trajectories as columns)
    pivot = by_cluster_traj.pivot(index="cluster", columns="trajectory_label", values="mortality_percent").fillna(0)

    # Ensure column order (if present)
    col_order = [c for c in ["improved", "stable", "deteriorated"] if c in pivot.columns]
    pivot = pivot[col_order]

    out_pivot = PROCESSED_DATA_DIR / "mortality_heatmap_cluster_x_trajectory.csv"
    pivot.to_csv(out_pivot)

    # Heatmap plot (matplotlib only)
    plt.figure(figsize=(7, 4))
    plt.imshow(pivot.values, aspect="auto")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=20)
    plt.yticks(range(len(pivot.index)), [f"Cluster {i}" for i in pivot.index])
    plt.colorbar(label="Mortality (%)")
    plt.xlabel("Trajectory label")
    plt.ylabel("Cluster")
    plt.title("Mortality (%) by cluster and trajectory")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "mortality_heatmap_cluster_x_trajectory.png")
    plt.close()

    print("\n[OK] Saved figures:")
    print(FIGURES_DIR / "mortality_by_trajectory_overall.png")
    print(FIGURES_DIR / "mortality_heatmap_cluster_x_trajectory.png")
    print("=== DONE ===")


if __name__ == "__main__":
    main()
