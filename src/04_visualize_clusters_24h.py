import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from config import PROCESSED_DATA_DIR, FIGURES_DIR


KEY_VITALS = [
    "heart_rate_mean",
    "mean_bp_mean",
    "respiratory_rate_mean",
    "spo2_mean",
    "temperature_c_mean",
]

BOXPLOT_VITALS = [
    "heart_rate_mean",
    "mean_bp_mean",
    "respiratory_rate_mean",
    "spo2_mean",
    "temperature_c_mean",
]


def safe_get_cols(df, cols):
    return [c for c in cols if c in df.columns]


def main():
    print("=== STEP 04: Cluster visualization pack (24h) ===")

    # -----------------------------
    # Load inputs
    # -----------------------------
    features = pd.read_csv(PROCESSED_DATA_DIR / "features_24h.csv")
    clusters = pd.read_csv(PROCESSED_DATA_DIR / "cluster_assignments_24h.csv")

    df = features.merge(clusters, on="ICUSTAY_ID", how="inner")

    # -----------------------------
    # 1) Cluster size bar chart
    # -----------------------------
    counts = df["cluster"].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(counts.index.astype(str), counts.values)
    plt.xlabel("Cluster ID")
    plt.ylabel("Number of ICU stays")
    plt.title("Cluster size distribution (24h physiology)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "cluster_size_distribution_24h.png")
    plt.close()
    print("[OK] Saved cluster_size_distribution_24h.png")

    # -----------------------------
    # 2) Mortality by cluster (uses ADMISSIONS-derived file if available)
    # If you already ran 04a_mortality_by_cluster.py, this file exists:
    # data/processed/cluster_mortality_summary.csv
    # -----------------------------
    mort_path = PROCESSED_DATA_DIR / "cluster_mortality_summary.csv"
    if mort_path.exists():
        mort = pd.read_csv(mort_path)

        plt.figure(figsize=(6, 4))
        plt.bar(mort["cluster"].astype(str), mort["mortality_percent"])
        plt.xlabel("Cluster ID")
        plt.ylabel("In-hospital mortality (%)")
        plt.title("Mortality rate by cluster")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "cluster_mortality_bar_24h.png")
        plt.close()
        print("[OK] Saved cluster_mortality_bar_24h.png")

    else:
        print("[WARN] cluster_mortality_summary.csv not found. Run Step 04a first if you want mortality plots.")

    # -----------------------------
    # 3) Key vitals: cluster mean profile (easy for report)
    # -----------------------------
    vitals = safe_get_cols(df, KEY_VITALS)
    if len(vitals) > 0:
        mean_profile = df.groupby("cluster")[vitals].mean().sort_index()

        mean_profile.plot(kind="bar", figsize=(10, 5))
        plt.xlabel("Cluster ID")
        plt.ylabel("Mean value (raw units)")
        plt.title("Mean vital profile by cluster (first 24h)")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "cluster_mean_vital_profile_24h.png")
        plt.close()
        print("[OK] Saved cluster_mean_vital_profile_24h.png")
    else:
        print("[WARN] None of KEY_VITALS found in features_24h.csv")

    # -----------------------------
    # 4) Boxplots by cluster (distribution, not just mean)
    # Matplotlib-only boxplots (no seaborn dependency)
    # -----------------------------
    for col in safe_get_cols(df, BOXPLOT_VITALS):
        plt.figure(figsize=(7, 4))

        data_by_cluster = []
        labels = []
        for cid in sorted(df["cluster"].unique()):
            vals = df.loc[df["cluster"] == cid, col].dropna().values
            data_by_cluster.append(vals)
            labels.append(str(cid))

        plt.boxplot(data_by_cluster, labels=labels, showfliers=False)
        plt.xlabel("Cluster ID")
        plt.ylabel(col.replace("_", " "))
        plt.title(f"{col.replace('_',' ')} distribution by cluster (24h)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"boxplot_{col}_by_cluster_24h.png")
        plt.close()

    print("[OK] Saved boxplots for key vitals")

    # -----------------------------
    # 5) PCA scatter of ALL features used in clustering
    # Use same rule: drop *_missing + ICUSTAY_ID
    # -----------------------------
    feature_cols = [c for c in features.columns if c != "ICUSTAY_ID" and not c.endswith("_missing")]
    X = df[feature_cols].copy()

    # Impute + scale
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(7, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df["cluster"].values, s=6)
    plt.xlabel("PCA component 1 (compressed physiology)")
    plt.ylabel("PCA component 2 (compressed physiology)")
    plt.title("Clusters projected into PCA space (24h)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pca_clusters_scatter_24h.png")
    plt.close()
    print("[OK] Saved pca_clusters_scatter_24h.png")

    # -----------------------------
    # 6) Cluster mean heatmap (cluster visualization, not feature-only)
    # We standardize each feature so heatmap shows differences clearly.
    # -----------------------------
    cluster_means = df.groupby("cluster")[feature_cols].mean().sort_index()

    scaler = StandardScaler()
    cluster_means_z = pd.DataFrame(
        scaler.fit_transform(cluster_means),
        index=cluster_means.index,
        columns=cluster_means.columns
    )

    # Order features by variance across clusters for readability
    feat_order = cluster_means_z.var(axis=0).sort_values(ascending=False).index.tolist()
    cluster_means_z = cluster_means_z[feat_order]

    plt.figure(figsize=(12, 4))
    plt.imshow(cluster_means_z.values, aspect="auto")
    plt.yticks(range(len(cluster_means_z.index)), [str(i) for i in cluster_means_z.index])
    plt.xticks([])  # too many features; keep clean
    plt.xlabel("Features (standardized, ordered by between-cluster variance)")
    plt.ylabel("Cluster ID")
    plt.title("Cluster mean signature heatmap (standardized)")
    plt.colorbar(label="Z-score")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "cluster_signature_heatmap_24h.png")
    plt.close()
    print("[OK] Saved cluster_signature_heatmap_24h.png")

    # -----------------------------
    # 7) Save a compact numeric summary table (nice for reports)
    # -----------------------------
    summary_cols = safe_get_cols(df, KEY_VITALS)
    summary = df.groupby("cluster")[summary_cols].agg(["mean", "median", "std"]).round(3)
    summary.to_csv(PROCESSED_DATA_DIR / "cluster_vital_summary_stats_24h.csv")
    print("[OK] Saved cluster_vital_summary_stats_24h.csv")

    print("=== DONE: Cluster visualization pack generated ===")


if __name__ == "__main__":
    main()
