import pandas as pd
import matplotlib.pyplot as plt

from config import (
    COHORT_24H_CSV,
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
)

def main():
    # --------------------------------------------------
    # 1. Load cohort data
    # --------------------------------------------------
    cohort = pd.read_csv(COHORT_24H_CSV)
    cohort["INTIME"] = pd.to_datetime(cohort["INTIME"])
    cohort["OUTTIME"] = pd.to_datetime(cohort["OUTTIME"])

    # --------------------------------------------------
    # 2. Compute ICU stay duration (hours)
    # --------------------------------------------------
    cohort["icu_stay_hours"] = (
        cohort["OUTTIME"] - cohort["INTIME"]
    ).dt.total_seconds() / 3600

    cohort = cohort.dropna(subset=["icu_stay_hours"])

    # --------------------------------------------------
    # 3. Console summary
    # --------------------------------------------------
    total_stays = len(cohort)
    less_24h = (cohort["icu_stay_hours"] < 24).sum()
    more_24h = (cohort["icu_stay_hours"] >= 24).sum()

    print("=== STEP 01a: ICU STAY SANITY CHECK ===")
    print(f"Total ICU stays              : {total_stays}")
    print(f"ICU stays shorter than 24 h  : {less_24h} ({less_24h/total_stays:.2%})")
    print(f"ICU stays 24 h or longer     : {more_24h} ({more_24h/total_stays:.2%})")

    # --------------------------------------------------
    # 4. Histogram of ICU stay duration
    # --------------------------------------------------
    plt.figure(figsize=(8, 5))
    plt.hist(cohort["icu_stay_hours"], bins=100)
    plt.axvline(24, linestyle="--")
    plt.xlabel("Length of ICU stay (hours)")
    plt.ylabel("Number of ICU stays")
    plt.title("Distribution of ICU stay duration")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "icu_stay_duration_distribution_24h.png")
    plt.close()
    # Zoomed-in histogram (first 72 hours) for readability
    plt.figure(figsize=(8, 5))
    plt.hist(cohort["icu_stay_hours"], bins=100)
    plt.axvline(24, linestyle="--")
    plt.xlim(0, 72)
    plt.xlabel("Length of ICU stay (hours)")
    plt.ylabel("Number of ICU stays")
    plt.title("ICU stay duration (zoomed to first 72 hours)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "icu_stay_duration_zoom_0_72h.png")
    plt.close()

    # --------------------------------------------------
    # 5. ICU stay threshold comparison (<24h vs ≥24h)
    # --------------------------------------------------
    plt.figure(figsize=(6, 4))
    plt.bar(
        ["Shorter than 24 hours", "24 hours or longer"],
        [less_24h, more_24h]
    )
    plt.ylabel("Number of ICU stays")
    plt.title("ICU stays by 24-hour threshold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "icu_stay_threshold_comparison_24h.png")
    plt.close()

    # --------------------------------------------------
    # 6. Cumulative distribution of ICU stay duration
    # --------------------------------------------------
    sorted_hours = cohort["icu_stay_hours"].sort_values()
    cumulative_fraction = sorted_hours.rank(pct=True)

    plt.figure(figsize=(8, 5))
    plt.plot(sorted_hours, cumulative_fraction)
    plt.axvline(12, linestyle="--")
    plt.axvline(24, linestyle="--")
    plt.xlabel("Length of ICU stay (hours)")
    plt.ylabel("Fraction of ICU stays")
    plt.title("Cumulative fraction of ICU stays by duration")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "icu_stay_cdf_24h.png")
    plt.close()

    # --------------------------------------------------
    # 7. Boxplot by 4-hour ICU stay windows (<24h)
    # --------------------------------------------------
    bins = [0, 4, 8, 12, 16, 20, 24]
    labels = [
        "0–4 hours",
        "4–8 hours",
        "8–12 hours",
        "12–16 hours",
        "16–20 hours",
        "20–24 hours",
    ]

    cohort["time_window"] = pd.cut(
        cohort["icu_stay_hours"],
        bins=bins,
        labels=labels,
        right=False
    )

    boxplot_data = [
        cohort.loc[cohort["time_window"] == label, "icu_stay_hours"]
        for label in labels
    ]

    plt.figure(figsize=(10, 5))
    plt.boxplot(boxplot_data, tick_labels=labels, showfliers=False)
    plt.xlabel("ICU stay duration window")
    plt.ylabel("Length of ICU stay (hours)")
    plt.title("ICU stay duration by 4-hour windows (less than 24 hours)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "icu_stay_boxplot_by_4h_windows.png")
    plt.close()

    # --------------------------------------------------
    # 8. Patient count trend by 4-hour windows (CSV + plot)
    # --------------------------------------------------
    trend_df = (
        cohort["time_window"]
        .value_counts()
        .sort_index()
        .reset_index()
    )
    trend_df.columns = ["icu_stay_duration_window", "number_of_icu_stays"]

    trend_csv = PROCESSED_DATA_DIR / "icu_stay_count_by_4h_window.csv"
    trend_df.to_csv(trend_csv, index=False)

    plt.figure(figsize=(8, 5))
    plt.bar(
        trend_df["icu_stay_duration_window"],
        trend_df["number_of_icu_stays"]
    )
    plt.xlabel("ICU stay duration window (hours)")
    plt.ylabel("Number of ICU stays")
    plt.title("Number of ICU stays by 4-hour duration window")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "icu_stay_trend_by_4h_window.png")
    plt.close()

    print(f"All figures saved to: {FIGURES_DIR}")
    print(f"Trend CSV saved to : {trend_csv}")

if __name__ == "__main__":
    main()
