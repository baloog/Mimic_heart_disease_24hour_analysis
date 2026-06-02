import pandas as pd
from config import PROCESSED_DATA_DIR

def pick_closest(df, label, target_score):
    sub = df[df["trajectory_label"] == label].copy()
    sub["dist"] = (sub["trajectory_score"] - target_score).abs()
    return sub.sort_values("dist").iloc[0]

def main():
    print("=== STEP 04f-2: Pick example ICU stays for each trajectory pool ===")

    traj = pd.read_csv(PROCESSED_DATA_DIR / "patient_trajectory_labels_24h.csv")

    improved = pick_closest(traj, "improved", 2)
    stable = pick_closest(traj, "stable", 0)
    deteriorated = pick_closest(traj, "deteriorated", -2)

    examples = pd.DataFrame([
        {"group": "improved", "ICUSTAY_ID": int(improved["ICUSTAY_ID"]), "trajectory_score": float(improved["trajectory_score"])},
        {"group": "stable", "ICUSTAY_ID": int(stable["ICUSTAY_ID"]), "trajectory_score": float(stable["trajectory_score"])},
        {"group": "deteriorated", "ICUSTAY_ID": int(deteriorated["ICUSTAY_ID"]), "trajectory_score": float(deteriorated["trajectory_score"])},
    ])

    out_file = PROCESSED_DATA_DIR / "example_patients_trajectory_24h.csv"
    examples.to_csv(out_file, index=False)

    print("\nSelected example patients:")
    print(examples)
    print(f"\n[OK] Saved: {out_file}")
    print("=== DONE ===")

if __name__ == "__main__":
    main()
