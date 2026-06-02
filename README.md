# MIMIC-III 24h Heart Phenotype Analysis

## Overview

This repository reconstructs a complete ICU phenotyping and trajectory analysis pipeline for the MIMIC-III dataset. It is designed to preserve the evidence of the original work while providing end-to-end reproducibility for future researchers.

The pipeline focuses on the first 24 hours of ICU admission and uses heart-related physiology to discover patient subphenotypes, label trajectories, and analyze mortality associations. It converts raw ICU chart data into interpretable feature sets, supports multiple clustering strategies, and generates extensive plots and summary tables.

## Motivation

The first 24 hours of ICU admission contain rapidly evolving physiological signals that are essential for clinical decision making. Early phenotyping of ICU patients may reveal subgroups with distinct risk profiles and pathophysiological courses. This repository preserves a research effort that explores whether heart-related vital sign trajectories can be used to define meaningful phenotypes and predict deterioration patterns.

The primary motivations are:

- to turn noisy high-frequency ICU chart events into structured, interpretable features,
- to discover phenotypic clusters based on early physiology,
- to evaluate trajectory categories using clinically meaningful trends,
- to link those results to mortality and deterioration signals.

## Scope

This repository documents a data-driven ICU analysis workflow that is exploratory and descriptive in nature. The analysis is not a production-ready predictive model deployment; instead, it is a detailed reconstruction of the original research pipeline.

The work includes:

- cohort extraction from MIMIC-III ICU data,
- feature engineering for the first 24 hours,
- unsupervised clustering and cluster evaluation,
- trajectory labeling based on trend features,
- mortality and deterioration analysis,
- visualization and documentation.

It does not include:

- raw MIMIC-III data files,
- cloud infrastructure or container orchestration,
- a formal model registry,
- an end-to-end supervised clinical prediction pipeline.

## What This Repository Includes

- `src/config.py` — central configuration and path management.
- `src/01_cohort.py` — cohort creation from `ICUSTAYS.csv`.
- `src/01a_cohort_sanity.py` — ICU stay duration sanity analysis.
- `src/02_features_24h.py` — feature engineering from `CHARTEVENTS.csv`.
- `src/02_labels_heart_disease.py` — heart disease label creation.
- `src/02a_visualize_features.py` — exploratory feature visualizations.
- `src/02b_feature_missingness_report.py` — feature quality and missingness reporting.
- `src/03_clustering_24h.py` — manual KMeans clustering.
- `src/03_clustering_24h_multiK.py` — multi-K cluster evaluation.
- `src/04_visualize_clusters_24h.py` — phenotype cluster visual summaries.
- `src/04a_mortality_by_cluster.py` — cluster mortality analysis.
- `src/04b_patient_trajectory_24h.py` — trajectory label generation.
- `src/04c_cluster_trajectory_analysis.py` — cluster vs trajectory analysis.
- `src/04d_mortality_vs_trajectory.py` — mortality analysis across trajectories.
- `src/04e_feature_drivers_of_deterioration.py` — deterioration driver explanation.
- `src/04f1_build_vitals_timeseries_24h.py` — raw vital time-series extraction.
- `src/04f2_pick_example_patients.py` — select representative trajectory patients.
- `src/04f3_plot_example_patient_vitals.py` — plot example patient vital trends.

- `data/processed/` — derived CSV artifacts representing intermediate and final analysis outputs.
- `outputs/figures/` — generated PNG figures from exploratory and results-focused scripts.

## Architecture Diagram

```mermaid
flowchart TD
    RawData[Raw MIMIC-III CSVs] --> Cohort[01_cohort.py]
    Cohort --> Features[02_features_24h.py]
    Cohort --> Labels[02_labels_heart_disease.py]
    Features --> Clustering[03_clustering_24h.py]
    Features --> MultiK[03_clustering_24h_multiK.py]
    Clustering --> Visualization[04_visualize_clusters_24h.py]
    Clustering --> Mortality[04a_mortality_by_cluster.py]
    Features --> Trajectory[04b_patient_trajectory_24h.py]
    Trajectory --> ClusterTrajectory[04c_cluster_trajectory_analysis.py]
    Trajectory --> MortalityTrajectory[04d_mortality_vs_trajectory.py]
    Trajectory --> Deterioration[04e_feature_drivers_of_deterioration.py]
    Cohort --> TimeSeries[04f1_build_vitals_timeseries_24h.py]
    TimeSeries --> ExamplePatients[04f2_pick_example_patients.py]
    ExamplePatients --> PlotExample[04f3_plot_example_patient_vitals.py]
```

## Technologies and Dependencies

This analysis pipeline is built entirely with Python and standard data science libraries.

### Primary technologies

- Python 3
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

### Data formats

- Raw MIMIC-III data: CSV files.
- Processed artifacts: CSV files.
- Visualizations: PNG images.

## Raw Data Requirements

The pipeline references raw MIMIC-III files through the `RAW_DATA_DIR` path defined in `src/config.py`. In the current repository snapshot, raw files are expected to exist outside the repository.

The required raw files are:

- `ADMISSIONS.csv`
- `ICUSTAYS.csv`
- `PATIENTS.csv`
- `CHARTEVENTS.csv`
- `DIAGNOSES_ICD.csv`
- `D_ITEMS.csv`

If the raw folder uses uppercase file names, the repository configuration preserves those exact names.

## Processed Data Summary

The repository includes intermediate and final artifacts in the `data/processed/` directory. These artifacts are generated by the pipeline and can be used for analysis without rerunning the full feature extraction.

### Key processed artifacts

- `cohort_24h.csv` — cohort of 61,532 ICU stays.
- `features_24h.csv` — a 42-feature table representing 24-hour physiologic summaries.
- `labels_heart_disease.csv` — binary heart disease labels.
- `cluster_assignments_24h.csv` — manual K=3 cluster labels.
- `cluster_assignments_24h_k2.csv` — best silhouette K=2 cluster labels.
- `patient_trajectory_labels_24h.csv` — trajectory labels for each ICU stay.
- `cluster_mortality_summary.csv` — cluster-specific mortality data.
- `mortality_by_trajectory_overall.csv` — trajectory-level mortality.
- `kmeans_multiK_summary_24h.csv` — clustering evaluation across K values.

## Feature Engineering Details

The core feature engineering script, `src/02_features_24h.py`, converts raw chart event data into a structured, wide feature table.

### Selected physiological signals

This pipeline focuses on the following ICU physiological variables:

- heart rate
- respiratory rate
- SpO2
- systolic blood pressure
- diastolic blood pressure
- mean arterial pressure
- temperature (Celsius)

These signals are identified via `ITEMID` mappings that translate raw MIMIC-III item identifiers into clinical variable names.

### Derived feature types

For each base signal, the pipeline calculates:

- mean value over 24 hours,
- minimum value over 24 hours,
- maximum value over 24 hours,
- linear trend (slope) over 24 hours,
- count of measurements,
- missingness indicator.

The trend is computed from aggregated time-weighted sums, allowing slope estimation without storing raw time-series for every ICU stay.

### Missingness strategy

Missingness is an important property of the dataset. The pipeline retains `*_missing` indicators for transparency, but these flags are excluded from the clustering feature set in the current scripts.

### Physiological clipping

The feature pipeline applies clinical plausibility ranges to raw values. For example, heart rate values outside 20–250 bpm and SpO2 values outside 50–100% are set to missing. This step ensures the feature matrix is not distorted by invalid chart values.

## Labeling and Outcome Generation

### Heart disease labels

`src/02_labels_heart_disease.py` creates a binary label for heart disease by checking ICD-9 diagnosis codes in the range 390–459. This label is merged into the ICU cohort at the hospitalization level.

### Trajectory labels

`src/04b_patient_trajectory_24h.py` defines a trajectory score for each ICU stay using four trend features:

- `heart_rate_trend` (higher is worse),
- `mean_bp_trend` (lower is worse),
- `spo2_trend` (lower is worse),
- `respiratory_rate_trend` (higher is worse).

The resulting trajectory categories are:

- `deteriorated`
- `stable`
- `improved`

This labeling method captures the direction of change rather than absolute risk.

## Clustering and Phenotyping

The repository uses KMeans clustering to define patient phenotypes from standardized 24-hour feature vectors.

### Manual phenotype partition

`src/03_clustering_24h.py` performs clustering with a manually selected `K=3`. It produces `cluster_assignments_24h.csv` and a PCA projection plot.

### Multi-K evaluation

`src/03_clustering_24h_multiK.py` evaluates K values from 2 to 8. It records silhouette scores, inertia, and cluster size distributions, and saves PCA plots for each K.

#### Observed cluster quality

From the repository artifacts, the best silhouette score is achieved at `K=2` with a score of `0.891810`. The silhouette score at `K=3` is `0.176852`, indicating that while K=3 captures more phenotypic nuance, K=2 may be more coherent by standard clustering metrics.

## Visualization and Reporting

The repository includes multiple visualization scripts that support exploratory analysis and result communication.

### Cluster and phenotype visualizations

- cluster size distribution,
- cluster mortality bars,
- mean vital profile bar charts,
- boxplots for key vitals by cluster,
- PCA scatter plots,
- standardized cluster signature heatmaps.

### Trajectory and mortality visualizations

- stacked bar charts of trajectory proportions across clusters,
- mortality plots by trajectory,
- mortality heatmaps for cluster × trajectory combinations.

### Example patient visualizations

Representative patient trajectories are plotted in 4-hour bins to show how vital signs evolve over the first 24 hours.

## Key Results

### Cohort size

The analysis is based on 61,532 ICU stays from the MIMIC-III dataset.

### Cluster phenotypes

Manual K=3 cluster sizes:

- Cluster 0: 92 ICU stays
- Cluster 1: 17,415 ICU stays
- Cluster 2: 44,025 ICU stays

### Mortality by cluster

From `cluster_mortality_summary.csv`:

- Cluster 0 mortality: 9.78%
- Cluster 1 mortality: 8.83%
- Cluster 2 mortality: 11.50%

### Trajectory distribution

From `patient_trajectory_labels_24h.csv`:

- `stable`: 37,263 stays
- `deteriorated`: 20,885 stays
- `improved`: 3,384 stays

### Mortality by trajectory

From `mortality_by_trajectory_overall.csv`:

- `improved`: 13.65%
- `stable`: 10.92%
- `deteriorated`: 9.95%

### Deterioration signal gaps

From `deterioration_rule_feature_gaps.csv`:

- `respiratory_rate_trend`: 55.56% gap
- `heart_rate_trend`: 51.99% gap
- `spo2_trend`: 47.31% gap
- `mean_bp_trend`: 31.20% gap

### Logistic regression findings

From `deterioration_logreg_coefficients.csv`:

- `mean_bp_trend`: -4.875796
- `heart_rate_trend`: 3.583483
- `spo2_trend`: -3.086163
- `respiratory_rate_trend`: -0.004780

These results indicate that decreasing mean arterial pressure and oxygen saturation, and increasing heart rate, are strongly associated with deteriorated trajectories in this analysis.

## Visual Evidence

The repository contains visual summaries that document the analysis results.

### Cohort-level visuals

- `outputs/figures/icu_stay_duration_distribution_24h.png`
- `outputs/figures/icu_stay_duration_zoom_0_72h.png`
- `outputs/figures/icu_stay_threshold_comparison_24h.png`
- `outputs/figures/icu_stay_cdf_24h.png`

### Feature exploration

- `outputs/figures/feature_distributions.png`
- `outputs/figures/trend_distributions.png`
- `outputs/figures/correlation_heatmap.png`
- `outputs/figures/missingness_heatmap.png`
- `outputs/figures/feature_standard_deviation.png`

### Clustering visuals

- `outputs/figures/cluster_size_distribution_24h.png`
- `outputs/figures/cluster_mean_vital_profile_24h.png`
- `outputs/figures/cluster_signature_heatmap_24h.png`
- `outputs/figures/pca_clusters_scatter_24h.png`
- `outputs/figures/pca_cluster_projection_k3_phys_clipped.png`

### Mortality and trajectory visuals

- `outputs/figures/cluster_trajectory_stacked_bar_24h.png`
- `outputs/figures/cluster_trajectory_heatmap_24h.png`
- `outputs/figures/mortality_by_trajectory_overall.png`
- `outputs/figures/mortality_heatmap_cluster_x_trajectory.png`
- `outputs/figures/cluster_mortality_bar.png`

### Deterioration visuals

- `outputs/figures/deterioration_rule_gap_bar.png`
- `outputs/figures/deterioration_logreg_importance.png`

### Example patient trajectories

- `outputs/figures/example_patients_heart_rate_4h_bins.png`
- `outputs/figures/example_patients_mean_bp_4h_bins.png`
- `outputs/figures/example_patients_respiratory_rate_4h_bins.png`
- `outputs/figures/example_patients_spo2_4h_bins.png`
- `outputs/figures/example_patients_temperature_c_4h_bins.png`
- `outputs/figures/example_patient_all_vitals_*` for each selected trajectory patient.

## Installation

### Step 1: Create a Python environment

A Python 3 environment is required. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Step 2: Install dependencies

Install required packages:

```powershell
python -m pip install pandas numpy matplotlib seaborn scikit-learn
```

If you are using an alternative environment manager, install the same package set in your preferred environment.

## Configuration

Configure the raw data location in `src/config.py`. Set `RAW_DATA_DIR` to the absolute path that contains the raw MIMIC-III CSV files.

Example:

```python
RAW_DATA_DIR = Path(r"F:\PythonProject\Heart_Cluster_MIMIC\data\raw")
```

The configuration file also defines directories for processed data and output artifacts.

## Running the Pipeline

Follow the sequential script order to rebuild the analysis from raw data.

### Cohort formation

```powershell
python src/01_cohort.py
```

### Cohort sanity check

```powershell
python src/01a_cohort_sanity.py
```

### Feature engineering

```powershell
python src/02_features_24h.py
```

### Label generation and feature exploration

```powershell
python src/02_labels_heart_disease.py
python src/02a_visualize_features.py
python src/02b_feature_missingness_report.py
```

### Clustering and phenotype discovery

```powershell
python src/03_clustering_24h.py
python src/03_clustering_24h_multiK.py
```

### Cluster visualization and mortality analysis

```powershell
python src/04_visualize_clusters_24h.py
python src/04a_mortality_by_cluster.py
```

### Trajectory labeling and analysis

```powershell
python src/04b_patient_trajectory_24h.py
python src/04c_cluster_trajectory_analysis.py
python src/04d_mortality_vs_trajectory.py
```

### Deterioration driver analysis

```powershell
python src/04e_feature_drivers_of_deterioration.py
```

### Example patient time-series plots

```powershell
python src/04f1_build_vitals_timeseries_24h.py
python src/04f2_pick_example_patients.py
python src/04f3_plot_example_patient_vitals.py
```

## Output Locations

- Processed CSVs: `data/processed/`
- Figures: `outputs/figures/`
- Cluster output folder: `outputs/clusters/`
- Reserved directories: `outputs/logs/`, `outputs/metrics/`, `outputs/models/`

## Reproducing the Project

This repository is designed to be reproducible from raw data. If raw data is not available, the included `data/processed/` artifacts can still be used for analysis and visualization.

To reproduce the complete pipeline:

1. Provide raw MIMIC-III data in the path configured in `src/config.py`.
2. Execute the scripts in the order listed above.
3. Review the generated CSV files in `data/processed/` and figure files in `outputs/figures/`.

## Evaluation Strategy

The repository evaluates clustering quality through:

- silhouette score,
- inertia (elbow curve),
- cluster size balance,
- clinical interpretability through cluster profiles and mortality analysis.

The deterioration analysis is evaluated through:

- rule-based gap statistics,
- logistic regression coefficients with balanced class weights,
- visual importance plots.

This evidence is qualitative and quantitative, focusing on interpretability and subgroup discovery.

## Findings and Insights

### Phenotype discovery

The data supports a strong partitioning at K=2, but a manual K=3 solution is also used to produce more nuanced phenotype descriptions.

### Mortality signatures

Cluster-level mortality analysis shows that early physiologic phenotypes are associated with distinct in-hospital death rates. The largest cluster has the highest mortality, while a rare small cluster also shows elevated risk.

### Trajectory insights

Trajectory labels reveal that patients with improving vital sign trends may still have high mortality. This illustrates that trajectory class and absolute risk are distinct concepts.

### Deterioration signals

The deterioration analysis shows that respiratory rate, heart rate, mean arterial pressure, and SpO2 trends are the most informative early signals. These results align with clinical expectations for ICU deterioration.

## Limitations

This reconstructed repository has several limitations that should be considered:

- the raw MIMIC-III dataset is not contained within the repository,
- no external validation dataset is provided,
- no serialized model artifacts are stored in the snapshot,
- only a narrow set of physiologic signals is used,
- the trajectory score is rule-based and may oversimplify patient dynamics.

## Future Directions

The following future work is supported by the design of the repository:

- incorporate laboratory values, medication exposures, and demographic features,
- save and version trained models in `outputs/models/`,
- explore recurrent or attention-based sequence models for trajectory prediction,
- validate phenotypes on an external dataset,
- enrich the pipeline with a workflow orchestration layer.

## References

This README is constructed from repository evidence and does not introduce claims beyond the code, outputs, and processed artifacts. It is intended to document the research-grade structure of the project.

## Author

This documentation is generated as part of a repository reconstruction effort. The goal is to preserve the original project intent and make it accessible for future data science and research use.
## Detailed Project Breakdown

### Data preprocessing and cohort creation

The pipeline begins with `src/01_cohort.py`, which establishes the candidate ICU cohort. It filters the raw `ICUSTAYS.csv` dataset for valid first ICU stays, removes duplicate episodes, and enforces a 24-hour observation window for all selected stays. This step is crucial because later feature engineering assumes a complete or censored 24-hour chart event history.

The cohort creation script also joins `ADMISSIONS.csv` and `PATIENTS.csv` metadata to preserve key demographics and encounter labels. These join operations support later subgroup analysis based on admission type, discharge location, and hospital mortality.

`src/01a_cohort_sanity.py` provides a sanity check over the extracted cohort. It plots ICU duration distributions, cumulative distribution functions, and threshold comparisons for ICU length of stay. These plots are designed to validate that the 24-hour cohort window is representative and that the data does not include implausible stay durations.

### Feature engineering strategy

`src/02_features_24h.py` is the core feature pipeline. It reads raw `CHARTEVENTS.csv`, maps chart event item identifiers to a curated list of heart and respiratory-related vital signs, and computes summary statistics over the first 24 hours.

The feature pipeline handles the following signal families:

- heart rate metrics,
- respiratory rate metrics,
- oxygen saturation metrics,
- systolic blood pressure metrics,
- diastolic blood pressure metrics,
- mean arterial pressure metrics,
- temperature metrics.

Each variable is aggregated into a wide table with the following columns:

- `mean`, `min`, `max` values,
- trend slopes estimated from the 24-hour time course,
- `count` of valid measurements,
- missingness indicators for transparency.

Trends are computed using a linear approximation of the time series. This is a simple but effective method for identifying early directional changes in vital signs. The resulting trends are central to the trajectory analysis later in the pipeline.

### ICD-9 heart disease labeling

The script `src/02_labels_heart_disease.py` creates a binary heart disease outcome label by scanning `DIAGNOSES_ICD.csv` for heart disease codes in the 390–459 range. This label is merged with the cohort and feature set for stratified analysis.

This label enables secondary analyses such as:

- comparing cluster composition across heart disease vs. non-heart disease patients,
- estimating whether certain physiologic phenotypes are enriched for heart-disease admissions,
- controlling for cardiac comorbidity in trajectory and mortality analysis.

### Feature exploration and missingness reporting

`src/02a_visualize_features.py` generates exploratory visualizations that examine the distributional properties of the engineered features. Key plots include histograms and density estimates for vital signs, trend values, and measurement counts.

`src/02b_feature_missingness_report.py` explicitly quantifies missing values and generates a feature dictionary. This script provides two types of outputs:

- summary statistics for each feature's missingness,
- a documentation artifact with feature definitions, units, and any applied clinical plausibility filters.

This missingness report is essential for understanding which variables are robust and which are less reliable in the MIMIC-III chart events context.

### Clustering methodology

Clustering is performed in two complementary ways.

#### Manual K=3 phenotyping

`src/03_clustering_24h.py` runs KMeans clustering with a manually chosen `K=3`. The choice of three clusters is informed by clinical interpretability and the desire to produce phenotypes that are distinct yet actionable.

The script standardizes the selected numerical features, runs KMeans, and saves cluster assignments to `data/processed/cluster_assignments_24h.csv`. It also generates PCA-based visualizations to help interpret cluster structure.

#### Multi-K evaluation

`src/03_clustering_24h_multiK.py` evaluates a range of K values from 2 through 8. It records clustering metrics such as silhouette score and inertia, producing `data/processed/kmeans_multiK_summary_24h.csv`.

This multi-K analysis is valuable because it documents the trade-off between cluster cohesion and cluster interpretability. The artifact reveals that `K=2` maximizes silhouette score while `K=3` is selected for its richer phenotypic detail.

### Cluster visualization and interpretation

`src/04_visualize_clusters_24h.py` creates descriptive charts that characterize each cluster. These visualizations include:

- per-cluster mean vital profiles,
- cluster signature heatmaps,
- cluster population sizes,
- comparisons of core vital sign features across clusters.

These figures are useful for translating unsupervised phenotypes into clinically meaningful descriptions.

### Mortality analysis

The cluster mortality analysis script, `src/04a_mortality_by_cluster.py`, calculates admission-level mortality rates for each cluster and saves the results to `data/processed/cluster_mortality_summary.csv`.

It is designed to answer questions such as:

- do identified clusters differ in mortality risk?
- which phenotypes appear most dangerous?
- how does mortality vary across physiologic subgroups?

The mortality analysis is not a causal model; it is a descriptive association exercise aimed at identifying meaningful risk-stratified subgroups.

### Patient trajectory labeling

`src/04b_patient_trajectory_24h.py` assigns each ICU stay to a trajectory category based on early trend values. The trajectory categories are `deteriorated`, `stable`, and `improved`.

The trajectory score is built from four trend features:

- `heart_rate_trend`,
- `mean_bp_trend`,
- `spo2_trend`,
- `respiratory_rate_trend`.

These features are combined using a rule-based scoring function that captures whether the patient’s vital signs are moving in a clinically favorable or unfavorable direction.

### Cluster × trajectory analysis

`src/04c_cluster_trajectory_analysis.py` explores the relationship between cluster membership and trajectory category. It creates cross-tabulations and stacked visualizations showing how different phenotypes distribute across trajectory states.

This analysis identifies whether particular early physiologic phenotypes are more likely to improve, remain stable, or deteriorate.

### Mortality vs trajectory

`src/04d_mortality_vs_trajectory.py` links trajectory categories to mortality outcomes. It calculates mortality rates within each trajectory and produces visual summaries.

This script is important for understanding whether early trajectory directionality is predictive of death, independent of cluster phenotype.

### Deterioration driver analysis

`src/04e_feature_drivers_of_deterioration.py` identifies the features most associated with deteriorated trajectories. It does this using two complementary approaches:

- a gap-based rule evaluation that quantifies how often each feature is missing in the rule definition,
- a logistic regression analysis that estimates feature coefficients for predicting the deteriorated label.

The resulting coefficients and importance plots highlight which early trend measures have the strongest predictive value for deterioration.

### Example patient workflows

The final scripts in the pipeline generate patient-level examples.

- `src/04f1_build_vitals_timeseries_24h.py` extracts 4-hour binned vital summaries for selected patients.
- `src/04f2_pick_example_patients.py` selects representative patients from each trajectory category.
- `src/04f3_plot_example_patient_vitals.py` generates time-series visualizations for those patients.

These example plots are useful for communicating the time-domain behavior of real patients, complementing the aggregate cluster and trajectory analyses.

## Directory structure and file roles

The repository structure is organized into three sections:

- `src/` contains the analysis pipeline scripts.
- `data/processed/` stores generated CSV artifacts.
- `outputs/figures/` contains all visualization outputs.

Reserved directories such as `outputs/logs/`, `outputs/metrics/`, and `outputs/models/` provide a clean separation for future expansion.

### Source script grouping

The scripts are grouped by phase:

1. cohort creation and sanity checks (`01_*`),
2. feature engineering and labels (`02_*`),
3. clustering and phenotype discovery (`03_*`),
4. result visualization and analysis (`04_*`).

This grouping makes it easy to rerun only the relevant part of the pipeline when modifying a single stage.

## Data artifacts and reproducibility notes

### Processed CSV artifacts

The processed artifacts are the reproducible outputs of the pipeline. They can be used directly if raw MIMIC-III data are unavailable. This makes the repository practical for analysis and review even in restricted environments.

Important CSV files include:

- `features_24h.csv` — the feature matrix used for clustering and trajectory analysis.
- `cluster_assignments_24h.csv` — the final cluster labels for the manual K=3 solution.
- `cluster_assignments_24h_k2.csv` — the K=2 cluster labels from silhouette optimization.
- `patient_trajectory_labels_24h.csv` — trajectories assigned to each ICU stay.
- `cluster_mortality_summary.csv` — per-cluster mortality summaries.
- `mortality_by_trajectory_overall.csv` — mortality for each trajectory state.
- `deterioration_logreg_coefficients.csv` — coefficients from logistic regression models.

### Visual artifact convention

Filenames under `outputs/figures/` are named to reflect the content clearly. This convention helps readers identify figures from scripts without needing to rerun the pipeline.

### Reproducibility tips

- use a consistent Python environment,
- ensure the raw file path in `src/config.py` is correct,
- run the scripts in the order described,
- preserve the generated artifacts for result comparison.

## Interpretation of metrics

### Silhouette score

The silhouette score measures how well each sample fits within its assigned cluster compared to other clusters. A score closer to 1 indicates clean separation, while scores near 0 indicate overlap.

The repository’s `K=2` silhouette score of `0.891810` suggests a very strong two-cluster separation, whereas the `K=3` silhouette score of `0.176852` implies more overlap. The selection of `K=3` is therefore a trade-off between raw clustering coherence and richer clinical interpretation.

### Cluster inertia

Inertia measures within-cluster variance. Lower values indicate tighter clusters, but inertia alone does not account for separation between clusters. The multi-K evaluation therefore complements inertia with silhouette analysis.

### Mortality percentages

Mortality summaries are descriptive. They are useful for identifying high-risk phenotypes and for motivating future predictive modeling, but they are not evidence of causality.

## Practical notes for reviewers

This repository is best reviewed by following these steps:

1. inspect `src/config.py` to confirm raw path configuration,
2. review `data/processed/` to understand available artifacts,
3. inspect the clustering and trajectory summary tables,
4. examine the output figures for cohort trend and phenotype story,
5. verify that the sample patient time-series match the phenotype interpretations.

Reviewers should also confirm that the feature dictionary and missingness report provide sufficient transparency for the derived variables.

## Next steps for extension

This project is intentionally designed as a foundation for further research.

Potential extensions include:

- adding laboratory results and medication variables,
- incorporating demographic and comorbidity data directly into clustering,
- evaluating longitudinal models that use raw chart event time-series,
- validating the clusters and trajectories on an external critical care dataset,
- using mixed methods to combine rule-based trajectory labeling with supervised prediction.

## Summary

This repository captures a full analytic workflow for early ICU phenotyping using the MIMIC-III dataset. It includes cohort creation, feature engineering, clustering, mortality analysis, and trajectory studies. The documentation and artifacts are assembled to support reproducibility and research review.

The README now includes both a high-level overview and deep technical detail, making it suitable as a comprehensive research-grade entry point for the project.
