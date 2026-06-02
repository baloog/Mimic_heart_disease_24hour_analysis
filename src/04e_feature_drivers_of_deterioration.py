import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from config import PROCESSED_DATA_DIR, FIGURES_DIR


TREND_COLS = [
    "heart_rate_trend",
    "mean_bp_trend",
    "spo2_trend",
    "respiratory_rate_trend",
]


def main():
    print("=== STEP 04e: Feature drivers of deterioration ===")

    features = pd.read_csv(PROCESSED_DATA_DIR / "features_24h.csv", usecols=["ICUSTAY_ID"] + TREND_COLS)
    traj = pd.read_csv(PROCESSED_DATA_DIR / "patient_trajectory_labels_24h.csv", usecols=["ICUSTAY_ID", "trajectory_label", "trajectory_score"])

    df = features.merge(traj, on="ICUSTAY_ID", how="inner")

    # -------------------------
    # Part A: Rule-based contribution summary
    # -------------------------
    # For each trend feature: how often does it point "worse" in deteriorated group vs others?
    # Worse directions:
    # HR trend > 0 is worse
    # MAP trend < 0 is worse
    # SpO2 trend < 0 is worse
    # RR trend > 0 is worse
    worse_rule = {
        "heart_rate_trend": lambda s: s > 0,
        "mean_bp_trend": lambda s: s < 0,
        "spo2_trend": lambda s: s < 0,
        "respiratory_rate_trend": lambda s: s > 0,
    }

    rule_rows = []
    for col in TREND_COLS:
        det = df[df["trajectory_label"] == "deteriorated"][col].dropna()
        nodet = df[df["trajectory_label"] != "deteriorated"][col].dropna()

        det_worse = worse_rule[col](det).mean() * 100 if len(det) else 0
        nodet_worse = worse_rule[col](nodet).mean() * 100 if len(nodet) else 0

        rule_rows.append({
            "feature": col,
            "worse_rate_in_deteriorated_percent": round(det_worse, 3),
            "worse_rate_in_non_deteriorated_percent": round(nodet_worse, 3),
            "gap_percent": round(det_worse - nodet_worse, 3),
        })

    rule_df = pd.DataFrame(rule_rows).sort_values("gap_percent", ascending=False)
    out_rule = PROCESSED_DATA_DIR / "deterioration_rule_feature_gaps.csv"
    rule_df.to_csv(out_rule, index=False)

    print("\n[Rule-based] Feature worse-direction gaps (deteriorated vs others):")
    print(rule_df)

    # Plot gaps
    plt.figure(figsize=(8, 4))
    plt.bar(rule_df["feature"], rule_df["gap_percent"])
    plt.xlabel("Trend feature")
    plt.ylabel("Worse-direction gap (%)")
    plt.title("Which trend signals differ most in deteriorated patients?")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "deterioration_rule_gap_bar.png")
    plt.close()

    # -------------------------
    # Part B: Model-based (LogReg) — Predict deteriorated vs not
    # -------------------------
    df["is_deteriorated"] = (df["trajectory_label"] == "deteriorated").astype(int)

    X = df[TREND_COLS].copy()
    X = X.fillna(X.median(numeric_only=True)).fillna(0)

    y = df["is_deteriorated"].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Class imbalance exists; use balanced weighting
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    model.fit(Xs, y)

    coefs = pd.DataFrame({
        "feature": TREND_COLS,
        "coef": model.coef_[0],
        "abs_coef": np.abs(model.coef_[0])
    }).sort_values("abs_coef", ascending=False)

    out_coef = PROCESSED_DATA_DIR / "deterioration_logreg_coefficients.csv"
    coefs.to_csv(out_coef, index=False)

    print("\n[Model-based] Logistic regression coefficients (scaled features):")
    print(coefs)

    # Plot abs coefficients
    plt.figure(figsize=(8, 4))
    plt.bar(coefs["feature"], coefs["abs_coef"])
    plt.xlabel("Trend feature")
    plt.ylabel("Absolute coefficient (importance)")
    plt.title("Top drivers of deterioration (LogReg on trends)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "deterioration_logreg_importance.png")
    plt.close()

    print("\n[OK] Saved:")
    print(out_rule)
    print(out_coef)
    print(FIGURES_DIR / "deterioration_rule_gap_bar.png")
    print(FIGURES_DIR / "deterioration_logreg_importance.png")
    print("=== DONE ===")


if __name__ == "__main__":
    main()
