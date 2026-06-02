import pandas as pd
import numpy as np

from config import PROCESSED_DATA_DIR


TREND_COLS = {
    "heart_rate_trend": -1,        # lower is better
    "mean_bp_trend": +1,           # higher is better
    "spo2_trend": +1,              # higher is better
    "respiratory_rate_trend": -1,  # lower is better
}


def trend_score(val, direction, eps=1e-3):
    if pd.isna(val):
        return 0
    if val > eps:
        return direction
    if val < -eps:
        return -direction
    return 0


def main():
    print("=== STEP 04b: Patient trajectory labeling (24h) ===")

    df = pd.read_csv(PROCESSED_DATA_DIR / "features_24h.csv")

    scores = []

    for col, direction in TREND_COLS.items():
        if col not in df.columns:
            raise ValueError(f"Missing required trend column: {col}")

        scores.append(df[col].apply(lambda x: trend_score(x, direction)))

    df["trajectory_score"] = np.sum(scores, axis=0)

    df["trajectory_label"] = pd.cut(
        df["trajectory_score"],
        bins=[-10, -2, 2, 10],
        labels=["deteriorated", "stable", "improved"]
    )

    out_file = PROCESSED_DATA_DIR / "patient_trajectory_labels_24h.csv"
    df[["ICUSTAY_ID", "trajectory_score", "trajectory_label"]].to_csv(out_file, index=False)

    print("\nTrajectory label counts:")
    print(df["trajectory_label"].value_counts())

    print(f"\n[OK] Saved trajectory labels to: {out_file}")
    print("=== DONE ===")


if __name__ == "__main__":
    main()
