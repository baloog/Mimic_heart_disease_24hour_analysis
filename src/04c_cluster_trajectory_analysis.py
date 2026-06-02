import pandas as pd
import matplotlib.pyplot as plt

from config import PROCESSED_DATA_DIR, FIGURES_DIR


def main():
    print("=== STEP 04c: Cluster × Trajectory analysis (24h) ===")

    clusters = pd.read_csv(PROCESSED_DATA_DIR / "cluster_assignments_24h.csv")
    traj = pd.read_csv(PROCESSED_DATA_DIR / "patient_trajectory_labels_24h.csv")

    df = clusters.merge(traj, on="ICUSTAY_ID", how="inner")

    # -----------------------------
    # 1) Count table
    # -----------------------------
    count_table = (
        df.groupby(["cluster", "trajectory_label"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    print("\nCluster × trajectory counts:")
    print(count_table)

    out_counts = PROCESSED_DATA_DIR / "cluster_trajectory_counts_24h.csv"
    count_table.to_csv(out_counts)

    # -----------------------------
    # 2) Percentage table (within cluster)
    # -----------------------------
    pct_table = count_table.div(count_table.sum(axis=1), axis=0) * 100
    pct_table = pct_table.round(2)

    print("\nCluster × trajectory percentages:")
    print(pct_table)

    out_pct = PROCESSED_DATA_DIR / "cluster_trajectory_percentages_24h.csv"
    pct_table.to_csv(out_pct)

    # -----------------------------
    # 3) Stacked bar plot
    # -----------------------------
    pct_table[["improved", "stable", "deteriorated"]].plot(
        kind="bar",
        stacked=True,
        figsize=(8, 5)
    )

    plt.xlabel("Cluster ID")
    plt.ylabel("Percentage of patients")
    plt.title("24h trajectory distribution by cluster")
    plt.legend(title="Trajectory", loc="upper right")
    plt.tight_layout()

    out_bar = FIGURES_DIR / "cluster_trajectory_stacked_bar_24h.png"
    plt.savefig(out_bar)
    plt.close()

    print(f"[OK] Saved stacked bar plot: {out_bar}")

    # -----------------------------
    # 4) Heatmap-style visualization (matplotlib only)
    # -----------------------------
    plt.figure(figsize=(6, 4))
    plt.imshow(pct_table.values, aspect="auto")

    plt.xticks(
        range(len(pct_table.columns)),
        pct_table.columns,
        rotation=30
    )
    plt.yticks(
        range(len(pct_table.index)),
        [f"Cluster {i}" for i in pct_table.index]
    )

    plt.colorbar(label="Percentage (%)")
    plt.title("Cluster × trajectory heatmap (24h)")
    plt.tight_layout()

    out_heat = FIGURES_DIR / "cluster_trajectory_heatmap_24h.png"
    plt.savefig(out_heat)
    plt.close()

    print(f"[OK] Saved heatmap: {out_heat}")

    print("\n[OK] Tables saved:")
    print(out_counts)
    print(out_pct)
    print("=== DONE ===")


if __name__ == "__main__":
    main()
