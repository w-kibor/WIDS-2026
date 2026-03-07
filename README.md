# WiDS 2026 — Wildfire Evacuation Prediction

Predicting whether a wildfire will reach an evacuation zone within 72 hours and estimating time-to-hit, using early fire perimeter signals (0–5 h window).

**Competition:** [WiDS Datathon 2026](https://www.kaggle.com/competitions/widsdatathon2026)

## Problem

Given fire behavior observations from the first 5 hours after ignition (growth rates, distance to evacuation zones, spread direction, centroid kinematics), predict:
- **`event`** — binary flag: will the fire hit within 72 h? (1 = hit, 0 = censored)
- **`time_to_hit_hours`** — time from t₀+5 h until the fire comes within 5 km of the evacuation zone

Submissions provide hit probabilities at 4 time horizons: 12 h, 24 h, 48 h, 72 h.

## Data

| File | Description |
|---|---|
| `data/train (4).csv` | 221 fire events with 34 features + 2 targets |
| `data/test (3).csv` | 95 fire events (features only) |
| `data/sample_submission.csv` | Submission format: `prob_12h, prob_24h, prob_48h, prob_72h` |
| `data/metaData.csv` | Column descriptions, types, and categories |

### Feature Categories

| Category | Examples |
|---|---|
| **Temporal coverage** | `num_perimeters_0_5h`, `dt_first_last_0_5h`, `low_temporal_resolution_0_5h` |
| **Growth** | `area_first_ha`, `area_growth_rate_ha_per_h`, `radial_growth_m`, `log1p_growth` |
| **Centroid kinematics** | `centroid_speed_m_per_h`, `spread_bearing_deg/sin/cos` |
| **Distance** | `dist_min_ci_0_5h`, `closing_speed_m_per_h`, `projected_advance_m` |
| **Directionality** | `alignment_cos`, `alignment_abs`, `cross_track_component` |
| **Temporal metadata** | `event_start_hour`, `event_start_dayofweek`, `event_start_month` |

## Project Structure

```
WIDS-2026/
├── data/
│   ├── train (4).csv
│   ├── test (3).csv
│   ├── sample_submission.csv
│   └── metaData.csv
├── phase1_eda_baseline.ipynb   # EDA, correlation mapping, CV setup, baseline LR
├── phase2_feature_engineering.ipynb  # Physics-based feature engineering + CV validation
├── env/                        # Python 3.14 virtual environment
└── README.md
```

## Phase 1 — EDA & Baseline

Notebook: `phase1_eda_baseline.ipynb`

### Key Findings

- **Class balance:** 31.2% hit, 68.8% censored
- **Target separation:** hit events cluster early (median 3.5 h), censored events late (median 61.2 h); KS stat = 0.75, p ≈ 5e-27
- **Top features by mutual information:** `dist_min_ci_0_5h`, `alignment_abs`, `alignment_cos`, `num_perimeters_0_5h`
- **Non-linear signals:** `alignment_cos` and `event_start_month` show high MI but low linear correlation

### Baseline Results (Logistic Regression, Stratified 5-Fold CV)

| Metric | Mean ± Std |
|---|---|
| AUC-ROC | 0.8947 ± 0.0577 |
| Avg Precision | 0.7932 ± 0.0930 |
| Brier Score | 0.1257 ± 0.0297 |
| Log Loss | 0.4251 ± 0.1269 |
| **Hybrid Score (OOF)** | **0.8802** |

## Phase 2 — Feature Engineering

Notebook: `phase2_feature_engineering.ipynb`

### Engineered Features (11 new)

| Category | Feature | Intuition |
|---|---|---|
| **Kinematic** | `eti_hours` | Estimated time of impact = distance ÷ closing speed |
| | `log_eti` | Log-ETI for heavy-tail compression |
| | `threat_momentum` | Growth rate × closing speed — fire's kinetic energy |
| | `closing_over_radial` | Ratio of closing speed to radial growth |
| **Spatial-Temporal** | `hour_sin`, `hour_cos` | Cyclic encoding of fire start hour |
| | `is_afternoon_fire` | Binary flag for 12–18 h (diurnal wind peak) |
| | `rapid_approach` | Binary flag: closing speed > 500 m/h |
| | `threat_score` | Composite: growth rate × closing speed ÷ distance² |
| **Data Quality** | `dist_confidence` | Inverse of distance CI width — narrower = more certain |
| | `coverage_quality` | Perimeter count × time span of observations |

### Results (Logistic Regression, Stratified 5-Fold CV)

| Pipeline | Features | AUC-ROC | Brier | Hybrid Score |
|---|---|---|---|---|
| A) Raw (Phase 1 baseline) | 34 | 0.8947 ± 0.0577 | 0.1257 ± 0.0297 | 0.8802 |
| B) Raw + Engineered | 45 | 0.8905 ± 0.0647 | 0.1261 ± 0.0374 | 0.8774 |
| **C) Engineered only** | **11** | **0.8984 ± 0.0432** | **0.1256 ± 0.0137** | **0.8920** |

**Best Hybrid Score: 0.8920 (+0.0118 over Phase 1 baseline)**

Key insights:
- 11 physics-based features outperform 34 raw features with a simpler, more stable model
- Variance reduction is significant: AUC std dropped from 0.058 → 0.043, Brier std from 0.030 → 0.014
- Adding engineered features *on top* of raw features hurt: curse of dimensionality with N=221
- `threat_momentum` shows strong monotonic signal (Spearman ρ = −0.399 with survival time)

## Setup

```bash
python -m venv env
env\Scripts\activate
pip install numpy pandas matplotlib seaborn scikit-learn scipy statsmodels lightgbm xgboost jupyter
```