import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import PROCESSED_DATA_DIR, FIGURES_DIR

def main():

    # --------------------------------------------------
    # 1. Load features
    # --------------------------------------------------
    df = pd.read_csv(PROCESSED_DATA_DIR / "features_24h.csv")

    print("Rows (ICU stays):", len(df))
    print("Columns:", df.shape[1])

    # --------------------------------------------------
    # 2. Distribution of mean features
    # --------------------------------------------------
    mean_cols = [c for c in df.columns if c.endswith("_mean")]

    plt.figure(figsize=(12, 8))
    for i, col in enumerate(mean_cols[:6]):
        plt.subplot(3, 2, i + 1)
        sns.histplot(df[col], kde=True, bins=50)
        plt.xlabel(col.replace("_", " "))
        plt.ylabel("Number of ICU stays")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_distributions.png")
    plt.close()

    # --------------------------------------------------
    # 3. Distribution of trend features
    # --------------------------------------------------
    trend_cols = [c for c in df.columns if c.endswith("_trend")]

    plt.figure(figsize=(12, 8))
    for i, col in enumerate(trend_cols[:6]):
        plt.subplot(3, 2, i + 1)
        sns.histplot(df[col], kde=True, bins=50)
        plt.xlabel(col.replace("_", " "))
        plt.ylabel("Number of ICU stays")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "trend_distributions.png")
    plt.close()

    # --------------------------------------------------
    # 4. Correlation heatmap
    # --------------------------------------------------
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png")
    plt.close()

    # --------------------------------------------------
    # 5. Missingness heatmap (sample 300 rows)
    # --------------------------------------------------
    sample = df.sample(n=min(300, len(df)), random_state=42)
    missing_matrix = sample.isna().astype(int)

    plt.figure(figsize=(12, 6))
    sns.heatmap(missing_matrix, cbar=False)
    plt.xlabel("Features")
    plt.ylabel("Sample ICU stays")
    plt.title("Missing Data Pattern (Sample)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "missingness_heatmap.png")
    plt.close()

    # --------------------------------------------------
    # 6. Feature standard deviation plot
    # --------------------------------------------------
    std_vals = numeric_df.std().sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    plt.bar(std_vals.index[:15], std_vals.values[:15])
    plt.xticks(rotation=90)
    plt.ylabel("Standard deviation")
    plt.title("Top 15 Most Variable Features")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_standard_deviation.png")
    plt.close()

    print("All visualization figures saved to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
