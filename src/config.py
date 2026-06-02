# src/config.py
# Central configuration for the 24-hour MIMIC-III ICU Heart Disease Phenotype project.

from pathlib import Path

# =========================================================
# 1) Project root
# =========================================================
# PROJECT_ROOT is the folder that contains: data/, outputs/, src/, etc.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# =========================================================
# 2) Shared raw MIMIC-III data (from your existing 12h project)
# =========================================================
# This folder is READ-ONLY and shared across projects.
# Your path (Windows) as shown in the screenshot:
RAW_DATA_DIR = Path(r"F:\PythonProject\Heart_Cluster_MIMIC\data\raw")

# Optional: if your raw folder uses .csv extension with uppercase names,
# we keep exact filenames here for clarity and to avoid typos.
RAW_FILES = {
    "ADMISSIONS": RAW_DATA_DIR / "ADMISSIONS.csv",
    "ICUSTAYS": RAW_DATA_DIR / "ICUSTAYS.csv",
    "PATIENTS": RAW_DATA_DIR / "PATIENTS.csv",
    "CHARTEVENTS": RAW_DATA_DIR / "CHARTEVENTS.csv",
    "D_ITEMS": RAW_DATA_DIR / "D_ITEMS.csv",
}

# =========================================================
# 3) Processed data (intermediate, reusable)
# =========================================================
# This folder lives INSIDE the new 24h project.
# We store intermediate CSVs here (cohort, labels, filtered events, features, final ML table).
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Create folders if they don't exist
DATA_DIR.mkdir(exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 4) Outputs (results only)
# =========================================================
# This folder is for experiment artifacts: models, metrics, figures, cluster outputs.
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Output subfolders
MODELS_DIR = OUTPUT_DIR / "models"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURES_DIR = OUTPUT_DIR / "figures"
CLUSTERS_DIR = OUTPUT_DIR / "clusters"
LOGS_DIR = OUTPUT_DIR / "logs"

for d in [MODELS_DIR, METRICS_DIR, FIGURES_DIR, CLUSTERS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# =========================================================
# 5) Experiment configuration
# =========================================================
TIME_WINDOW_HOURS = 24
RANDOM_SEED = 42

# =========================================================
# 6) File naming conventions (so every step writes predictable files)
# =========================================================
# Processed / intermediate files (data/processed)
COHORT_24H_CSV = PROCESSED_DATA_DIR / "cohort_24h.csv"
LABELS_24H_CSV = PROCESSED_DATA_DIR / "labels_heart_disease.csv"

VITALS_24H_RAW_CSV = PROCESSED_DATA_DIR / "vitals_24h_raw.csv"
LABS_24H_RAW_CSV = PROCESSED_DATA_DIR / "labs_24h_raw.csv"

FEATURES_24H_CSV = PROCESSED_DATA_DIR / "features_24h.csv"
ML_TABLE_24H_CSV = PROCESSED_DATA_DIR / "ml_table_24h.csv"

# Outputs (outputs/)
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_rf_24h.pkl"
PHENO_MODEL_PATH = MODELS_DIR / "phenotype_rf_24h.pkl"

BASELINE_METRICS_JSON = METRICS_DIR / "baseline_metrics_24h.json"
PHENO_METRICS_JSON = METRICS_DIR / "phenotype_metrics_24h.json"

CLUSTER_ASSIGNMENTS_CSV = CLUSTERS_DIR / "cluster_assignments_24h.csv"
CLUSTER_METRICS_CSV = CLUSTERS_DIR / "cluster_internal_metrics_24h.csv"

# Figures (outputs/figures)
FIG_CLASS_BALANCE = FIGURES_DIR / "class_balance_24h.png"
FIG_MISSINGNESS = FIGURES_DIR / "missingness_24h.png"
FIG_FEATURE_DISTS = FIGURES_DIR / "feature_distributions_24h.png"

FIG_ROC_BASELINE = FIGURES_DIR / "roc_baseline_24h.png"
FIG_CM_BASELINE = FIGURES_DIR / "confusion_baseline_24h.png"

FIG_ROC_PHENO = FIGURES_DIR / "roc_pheno_24h.png"
FIG_CM_PHENO = FIGURES_DIR / "confusion_pheno_24h.png"

FIG_TSNE_CLUSTERS = FIGURES_DIR / "tsne_clusters_24h.png"
FIG_CLUSTER_PREVALENCE = FIGURES_DIR / "cluster_prevalence_24h.png"

# =========================================================
# 7) Feature configuration (what we will engineer)
# =========================================================
# We keep these lists here so the whole pipeline stays consistent.
# You can expand these later without changing code in multiple places.

VITAL_FEATURES = [
    "Heart Rate",
    "Respiratory Rate",
    "SpO2",
    "Systolic BP",
    "Diastolic BP",
]

LAB_FEATURES = [
    "Creatinine",
    "Glucose",
    "WBC",
    "Hemoglobin",
]

# Aggregations over the 24h window
AGG_FUNCTIONS = ["mean", "min", "max"]

# =========================================================
# 8) Safety checks (optional but recommended)
# =========================================================
# These checks help catch setup issues early. We don't raise by default
# because some users want to run partial steps, but we keep helpers ready.

def assert_raw_files_exist() -> None:
    """Raise a clear error if required raw MIMIC files are missing."""
    missing = [name for name, path in RAW_FILES.items() if not path.exists()]
    if missing:
        msg = (
            "Missing required raw MIMIC files in RAW_DATA_DIR:\n"
            f"RAW_DATA_DIR = {RAW_DATA_DIR}\n"
            "Missing: " + ", ".join(missing) + "\n"
            "Fix: confirm the path and filenames (e.g., ADMISSIONS.csv)."
        )
        raise FileNotFoundError(msg)

def print_config_summary() -> None:
    """Print a quick summary to verify paths/time window."""
    print("=== CONFIG SUMMARY ===")
    print(f"PROJECT_ROOT       : {PROJECT_ROOT}")
    print(f"RAW_DATA_DIR       : {RAW_DATA_DIR}")
    print(f"PROCESSED_DATA_DIR : {PROCESSED_DATA_DIR}")
    print(f"OUTPUT_DIR         : {OUTPUT_DIR}")
    print(f"TIME_WINDOW_HOURS  : {TIME_WINDOW_HOURS}")
    print("======================")
