import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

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

        # Don't clip counts or trends (they are not raw physiological units)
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

    # Print summary (top clipped columns)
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


def main():
    print("=== STEP 03: Clustering (Physiology-only + Medical Clipping, K=3) ===")

    # --------------------------------------------------
    # 1) Load feature table
    # --------------------------------------------------
    df = pd.read_csv(PROCESSED_DATA_DIR / "features_24h.csv")

    if "ICUSTAY_ID" not in df.columns:
        raise ValueError("ICUSTAY_ID column not found in features_24h.csv")

    icu_ids = df["ICUSTAY_ID"].copy()

    # --------------------------------------------------
    # 2) Select clustering columns (drop *_missing + identifiers)
    # --------------------------------------------------
    feature_cols = [
        c for c in df.columns
        if c != "ICUSTAY_ID" and not c.endswith("_missing")
    ]

    X = df[feature_cols].copy()

    print(f"[INFO] Rows (ICU stays): {len(df)}")
    print(f"[INFO] Total cols in file: {df.shape[1]}")
    print(f"[INFO] Cols used for clustering (no *_missing): {len(feature_cols)}")

    # --------------------------------------------------
    # 3) Medical sanity clipping (remove impossible values)
    # --------------------------------------------------
    X = apply_physiological_clipping(X)

    # --------------------------------------------------
    # 4) Impute remaining missing values
    # --------------------------------------------------
    X = X.fillna(X.median(numeric_only=True)).fillna(0)

    # --------------------------------------------------
    # 5) Scale features
    # --------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --------------------------------------------------
    # 6) Cluster with manual K
    # --------------------------------------------------
    best_k = 3
    print("\nManually setting number of clusters to:", best_k)

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # --------------------------------------------------
    # 7) Save assignments
    # --------------------------------------------------
    out_assign = PROCESSED_DATA_DIR / "cluster_assignments_24h.csv"
    pd.DataFrame({"ICUSTAY_ID": icu_ids, "cluster": labels}).to_csv(out_assign, index=False)
    print(f"[OK] Cluster assignments saved to: {out_assign}")

    # Print cluster counts
    counts = pd.Series(labels).value_counts().sort_index()
    print("\nCluster counts:")
    print(counts)

    # --------------------------------------------------
    # 8) PCA plot
    # --------------------------------------------------
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(7, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, s=6)
    plt.xlabel("PCA component 1 (physiology signal)")
    plt.ylabel("PCA component 2 (physiology signal)")
    plt.title("PCA projection of 24h physiology clusters (K=3, clipped)")
    plt.tight_layout()

    out_pca = FIGURES_DIR / "pca_cluster_projection_k3_phys_clipped.png"
    plt.savefig(out_pca)
    plt.close()

    print(f"[OK] PCA plot saved to: {out_pca}")
    print("=== DONE ===")


if __name__ == "__main__":
    main()
