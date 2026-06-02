import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from config import PROCESSED_DATA_DIR, FIGURES_DIR

# -----------------------------
# Human-friendly feature meanings
# -----------------------------
FEATURE_MEANINGS = {
    "heart_rate": "Heart beats per minute. Higher can indicate stress, fever, pain, shock, or arrhythmia.",
    "respiratory_rate": "Breaths per minute. Higher can indicate respiratory distress, metabolic acidosis, pain, or sepsis.",
    "spo2": "Oxygen saturation percentage. Low values indicate hypoxemia and respiratory compromise.",
    "systolic_bp": "Top blood pressure number (mmHg). Low values can suggest shock; very high can indicate hypertension.",
    "diastolic_bp": "Bottom blood pressure number (mmHg). Low values can indicate poor vascular tone; high can reflect hypertension.",
    "mean_bp": "Mean arterial pressure (mmHg). Key perfusion metric; low MAP suggests poor organ perfusion/shock.",
    "temperature_c": "Body temperature in Celsius. High suggests fever/infection; low suggests hypothermia/severe illness.",
}

def infer_base_feature(col: str) -> str:
    """
    From columns like 'heart_rate_mean', 'mean_bp_trend', 'spo2_missing'
    infer the base signal: heart_rate, mean_bp, spo2, etc.
    """
    for suffix in ["_mean", "_min", "_max", "_trend", "_count", "_missing"]:
        if col.endswith(suffix):
            return col[: -len(suffix)]
    return col

def describe_column(col: str) -> str:
    """
    Explain what each derived feature means in simple English.
    """
    base = infer_base_feature(col)
    base_meaning = FEATURE_MEANINGS.get(base, "Clinical measurement extracted from ICU chart events.")

    if col.endswith("_mean"):
        derived = "Average value during the first 24 hours."
    elif col.endswith("_min"):
        derived = "Lowest value during the first 24 hours."
    elif col.endswith("_max"):
        derived = "Highest value during the first 24 hours."
    elif col.endswith("_trend"):
        derived = "Trend (slope) over the first 24 hours. Positive means increasing, negative means decreasing."
    elif col.endswith("_count"):
        derived = "Number of recorded measurements in the first 24 hours."
    elif col.endswith("_missing"):
        derived = "Missing indicator (1 means this measurement was not available for that ICU stay)."
    else:
        derived = "Derived feature."

    return f"{base_meaning} {derived}"

def main():
    features_path = PROCESSED_DATA_DIR / "features_24h.csv"
    df = pd.read_csv(features_path)

    # Exclude identifiers
    id_cols = {"ICUSTAY_ID"}
    feature_cols = [c for c in df.columns if c not in id_cols]

    # Present/missing counts
    present_count = df[feature_cols].notna().sum()
    missing_count = df[feature_cols].isna().sum()
    total_rows = len(df)

    missing_pct = (missing_count / total_rows) * 100

    # Basic variability stats for numeric columns (optional but useful)
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    # avoid missing flags dominating suggestions
    numeric_cols_non_missingflag = [c for c in numeric_cols if not c.endswith("_missing")]

    std = df[numeric_cols_non_missingflag].std(numeric_only=True)
    nunique = df[numeric_cols_non_missingflag].nunique(dropna=True)

    summary = pd.DataFrame({
        "feature": feature_cols,
        "present_count": present_count.values,
        "missing_count": missing_count.values,
        "missing_percent": missing_pct.values,
    }).sort_values("missing_percent", ascending=False)

    out_summary = PROCESSED_DATA_DIR / "feature_missingness_summary.csv"
    summary.to_csv(out_summary, index=False)

    # Feature dictionary
    dictionary = pd.DataFrame({
        "feature": feature_cols,
        "base_signal": [infer_base_feature(c) for c in feature_cols],
        "description": [describe_column(c) for c in feature_cols],
    })
    out_dict = PROCESSED_DATA_DIR / "feature_dictionary.csv"
    dictionary.to_csv(out_dict, index=False)

    # -----------------------------
    # Suggestions (simple rules)
    # -----------------------------
    suggestions = []
    suggestions.append("Feature Quality Suggestions (based on missingness + variability)\n")

    high_missing = summary[summary["missing_percent"] >= 50]
    if len(high_missing) > 0:
        suggestions.append("1) High-missing features (>= 50% missing): consider dropping OR keeping with missing-indicator only.")
        suggestions.append("   Features:")
        for f in high_missing["feature"].head(30):
            suggestions.append(f"   - {f}")
        suggestions.append("")

    low_variability = pd.DataFrame({"std": std, "nunique": nunique}).dropna()
    low_variability = low_variability[(low_variability["nunique"] <= 3) | (low_variability["std"] == 0)]
    if len(low_variability) > 0:
        suggestions.append("2) Low-variability features: may not help clustering (almost constant). Consider dropping.")
        for f in low_variability.index[:30]:
            suggestions.append(f"   - {f} (std={low_variability.loc[f,'std']:.4f}, unique={int(low_variability.loc[f,'nunique'])})")
        suggestions.append("")

    # Scaling reminder
    suggestions.append("3) Before clustering, scale numeric features (e.g., StandardScaler or RobustScaler),")
    suggestions.append("   otherwise large-scale features (like blood pressure) can dominate distance-based clustering.\n")

    # Missingness handling reminder
    suggestions.append("4) Missingness is informative in ICU data. Keep '*_missing' flags and consider simple imputation")
    suggestions.append("   (median per feature) for clustering so that missing values don’t break algorithms.\n")

    out_sugg = PROCESSED_DATA_DIR / "feature_quality_suggestions.txt"
    out_sugg.write_text("\n".join(suggestions), encoding="utf-8")

    # -----------------------------
    # Visualizations
    # -----------------------------
    # Bar: missing count
    top = summary.head(25).iloc[::-1]  # reverse for horizontal display
    plt.figure(figsize=(10, 7))
    plt.barh(top["feature"], top["missing_count"])
    plt.xlabel("Number of ICU stays with missing values")
    plt.ylabel("Feature name")
    plt.title("Top features by missing count (first 24 hours)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "missing_values_by_feature.png")
    plt.close()

    # Bar: missing percent
    plt.figure(figsize=(10, 7))
    plt.barh(top["feature"], top["missing_percent"])
    plt.xlabel("Percent of ICU stays missing this feature")
    plt.ylabel("Feature name")
    plt.title("Top features by missing percentage (first 24 hours)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "missing_percentage_by_feature.png")
    plt.close()

    print("=== STEP 02b COMPLETE ===")
    print(f"Saved missingness summary: {out_summary}")
    print(f"Saved feature dictionary : {out_dict}")
    print(f"Saved suggestions file   : {out_sugg}")
    print(f"Saved figures to         : {FIGURES_DIR}")

if __name__ == "__main__":
    main()
