import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from config import PROCESSED_DATA_DIR, FIGURES_DIR


# -----------------------------
# Physiological ranges (medical sanity)
# Anything outside gets set to NaN
# -----------------------------
PHYS_RANGES = {
    "heart_rate": (20, 250),           # bpm
    "respiratory_rate": (5, 60),       # breaths/min
    "spo2": (50, 100),                 # %
    "systolic_bp": (50, 300),          # mmHg
    "diastolic_bp": (20, 200),         # mmHg
    "mean_bp": (30, 200),              # mmHg
    "temperature_c": (30, 43),         # Celsius
}


def base_signal(col: str) -> str:
    """Extract base signal from engineered columns like heart_rate_max -> heart_rate."""
    for suffix in ["_mean", "_min", "_max", "_trend", "_count"]:
        if col.endswith(suffix):
            return col[: -len(suffix)]
    return col


def apply_physiological_clipping(X: pd.DataFrame) -> pd.DataFrame:
    """
    For each column with a known base signal range:
    - Set out-of-range values to NaN
    - Print how many were clipped
    """
    clipped_report = {}

    for col in X.columns:
        base = base_signal(col)

        # Don't clip counts or trends (not raw units)
        if col.endswith("_count") or col.endswith("_trend"):
            continue

        if base in PHYS_RANGES:
            lo, hi = PHYS_RANGES[base]
            before = X[col].notna().sum()

            mask_bad = (X[col] < lo) | (X[col] > hi)
            bad_count = int(mask_bad.sum())

            if bad_count > 0:
                X.loc[mask_bad, col] = np.nan

            after = X[col].notna().sum()
            clipped_report[col] = {
                "bad_values_set_to_nan": bad_count,
                "non_null_before": int(before),
                "non_null_after": int(after),
            }

    if clipped_report:
        rep_df = (
            pd.DataFrame(clipped_report).T
            .sort_values("bad_values_set_to_nan", ascending=False)
        )
        print("\n[CLIPPING REPORT] Top columns with out-of-range values:")
        print(rep_df.head(15))
    else:
        print("\n[CLIPPING REPORT] No out-of-range values found (unexpected).")

    return X


def save_pca_plot(X_scaled: np.ndarray, labels: np.ndarray, k: int, suffix: str = ""):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(7, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, s=6)
    plt.xlabel("PCA component 1 (compressed physiology)")
    plt.ylabel("PCA component 2 (compressed physiology)")
    plt.title(f"PCA projection of 24h clusters (K={k})")
    plt.tight_layout()

    out_path = FIGURES_DIR / f"pca_clusters_k{k}{suffix}.png"
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] PCA plot saved: {out_path}")


def main():
    print("=== STEP 03: Clustering with multi-K comparison (clipped) ===")

    # -----------------------------
    # 1) Load
    # -----------------------------
    df = pd.read_csv(PROCESSED_DATA_DIR / "features_24h.csv")
    if "ICUSTAY_ID" not in df.columns:
        raise ValueError("ICUSTAY_ID column not found in features_24h.csv")

    icu_ids = df["ICUSTAY_ID"].copy()

    # -----------------------------
    # 2) Select clustering cols
    # -----------------------------
    feature_cols = [c for c in df.columns if c != "ICUSTAY_ID" and not c.endswith("_missing")]
    X = df[feature_cols].copy()

    print(f"[INFO] Rows (ICU stays): {len(df)}")
    print(f"[INFO] Total cols in file: {df.shape[1]}")
    print(f"[INFO] Cols used for clustering: {len(feature_cols)}")

    # -----------------------------
    # 3) Clip + Impute + Scale
    # -----------------------------
    X = apply_physiological_clipping(X)
    X = X.fillna(X.median(numeric_only=True)).fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # -----------------------------
    # 4) Try multiple K values
    # -----------------------------
    K_VALUES = list(range(2, 9))  # 2..8
    results = []

    print("\n=== Testing K values ===")
    for k in K_VALUES:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        # silhouette
        sil = silhouette_score(X_scaled, labels)
        counts = pd.Series(labels).value_counts().sort_index()
        perc = (counts / counts.sum() * 100).round(3)

        results.append({
            "k": k,
            "silhouette": sil,
            "inertia": kmeans.inertia_,
            "min_cluster_size": int(counts.min()),
            "max_cluster_size": int(counts.max()),
            "cluster_sizes": counts.to_dict(),
            "cluster_percents": perc.to_dict()
        })

        print(f"K={k} | silhouette={sil:.4f} | inertia={kmeans.inertia_:.2f} | "
              f"min={counts.min()} max={counts.max()}")

        # save PCA per K
        save_pca_plot(X_scaled, labels, k, suffix="_clipped")

    # -----------------------------
    # 5) Save summary CSV (human readable)
    # -----------------------------
    summary_rows = []
    for r in results:
        row = {
            "k": r["k"],
            "silhouette": r["silhouette"],
            "inertia": r["inertia"],
            "min_cluster_size": r["min_cluster_size"],
            "max_cluster_size": r["max_cluster_size"],
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values("k")
    out_summary = PROCESSED_DATA_DIR / "kmeans_multiK_summary_24h.csv"
    summary_df.to_csv(out_summary, index=False)
    print(f"\n[OK] Saved summary: {out_summary}")

    # -----------------------------
    # 6) Save elbow + silhouette plots
    # -----------------------------
    ks = summary_df["k"].values
    inertias = summary_df["inertia"].values
    sils = summary_df["silhouette"].values

    plt.figure(figsize=(7, 4))
    plt.plot(ks, inertias, marker="o")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia (within-cluster SSE)")
    plt.title("Elbow curve (clipped data)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "elbow_curve_multiK_24h.png")
    plt.close()
    print("[OK] Saved elbow_curve_multiK_24h.png")

    plt.figure(figsize=(7, 4))
    plt.plot(ks, sils, marker="o")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette score")
    plt.title("Silhouette scores (clipped data)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "silhouette_multiK_24h.png")
    plt.close()
    print("[OK] Saved silhouette_multiK_24h.png")

    # -----------------------------
    # 7) Choose best K automatically (highest silhouette)
    # -----------------------------
    best_idx = int(np.argmax(sils))
    best_k = int(ks[best_idx])
    print(f"\n[BEST] Best K by silhouette: {best_k} (score={sils[best_idx]:.4f})")

    # Fit again and save assignments for best K
    kmeans_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    best_labels = kmeans_best.fit_predict(X_scaled)

    out_assign = PROCESSED_DATA_DIR / f"cluster_assignments_24h_k{best_k}.csv"
    pd.DataFrame({"ICUSTAY_ID": icu_ids, "cluster": best_labels}).to_csv(out_assign, index=False)
    print(f"[OK] Saved best-K assignments: {out_assign}")

    counts = pd.Series(best_labels).value_counts().sort_index()
    print("\nCluster counts (best K):")
    print(counts)

    # Also save one PCA for best K
    save_pca_plot(X_scaled, best_labels, best_k, suffix="_best_clipped")

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
