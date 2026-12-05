# OpenDecoy Notebooks Guide

The five notebooks in this folder trace the full research pipeline from exploratory zero-shot anomaly detection to the formalized Dodgers × SAGB deliverable (`../docs/Dodgers_x_SAGB_Final_Presentation.pdf`).

| Notebook | Stage & Presentation Mapping | Primary Inputs | Key Outputs & Findings |
| :--- | :--- | :--- | :--- |
| [`01_lof_baseline_eda.ipynb`](01_lof_baseline_eda.ipynb) | **Zero-Shot LOF Baseline** (Slides 10–14) | OpenCommand 103-game subset (`configs/lof-baseline-v1.json`) | 14-feature Manhattan LOF (`k=50`); reproduces 4,449 validation scores; illustrates slow false positives (31%) & `1.11×` R2 lift motivating catcher baselines. |
| [`02_catcher_analysis_core.ipynb`](02_catcher_analysis_core.ipynb) | **Core Pipeline, Tradeoffs & Sign-Threat Index** (Slides 7–8, 15–18, 26–28, 34–35) | `pitches_2024_2026_onehot.csv`, `targets.parquet`, `holdout_opencommand_joined.parquet`, OpenCommand 90-game spatial subset | 1.78M-pitch audit, GMM 4-cluster (`1.96×`) & 8-comp (`2.35×`) lift, 98.5% 2B speedup, 2D FPCA, Command TOST (`+0.043 in`, `p=0.016`), Framing cost (`0.0007 wOBA/PA`), 30-club Sign-Threat Index (`#1 LAD +0.256 ft/s`), camera drift audit. |
| [`03_eb_priors_anomaly_scoring.ipynb`](03_eb_priors_anomaly_scoring.ipynb) | **Empirical Bayes Priors & Directional Refinement** (Slides 17–23) | `pitches_2024_2026_onehot.csv`, `targets.parquet` | 8-base-state & 64-state EB shrinkage priors, Higashioka vs. Realmuto profiles, `hw_velo_fps` (5.7:1 lateral weighting) pop-up suppression (`dx/dz` `0.74 → 2.60`), and pre-pitch logistic ablation. |
| [`04_shadow_zone_framing_economics.ipynb`](04_shadow_zone_framing_economics.ipynb) | **RE24/RE288 Shadow Framing Economics** (Slides 26–27) | `holdout_opencommand_joined.parquet` (or built-in summary fallback) | Full 288-state count × base-out run-value framework (`0.214–0.265` runs/strike on R2 vs. `0.125` flat) and revealed-preference break-even frontier. |
| [`05_gmm_yoy_trend_analysis.ipynb`](05_gmm_yoy_trend_analysis.ipynb) | **GMM Context Exploration & YoY Trends** (Exploratory) | `pitches_2024_2026_li.csv`, `catcher_game_trends.csv`, `games.parquet` | BIC-tuned context GMM stability, 2024–2026 YoY catcher movement shifts, and exploratory high-leverage club slice (reconciled with Slide 28's authoritative index). |

## Execution Notes

- **Environment:** Install the repo locally (`pip install -e ".[dev]"` or `pip install -r requirements.txt`).
- **Data location:** Place derived tables under `../data/` (or set `OPENDECOY_DATA_DIR=/path/to/data`).
- **Frozen LOF Verification (`01_lof_baseline_eda.ipynb`):** Uses `configs/notebook-source-manifest.json` to verify source integrity before running the 103-game LOF reproduction. Do not edit `src/opendecoy/{features,preprocessing,contracts,lof,colab_pipeline}.py` without updating the manifest.
