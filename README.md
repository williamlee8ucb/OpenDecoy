# OpenDecoy: Detecting Anomalous Catcher Glove Movement

**Los Angeles Dodgers × Sports Analytics Group @ Berkeley (SAGB)**  
[![Final Presentation PDF](https://img.shields.io/badge/Deliverable-Final%20Presentation%20PDF-005A9C)](docs/Dodgers_x_SAGB_Final_Presentation.pdf)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![Dataset: OpenCommand 2024-2026](https://img.shields.io/badge/Data-OpenCommand%201.78M%20Pitches-informational)](docs/DATA_SCHEMA.md)

**OpenDecoy** is a **post-pitch anomaly scoring framework** and Python toolkit for isolating intentional, anomalous **pre-release (`[-2.00s, -0.25s]`)** catcher glove movements (sign-defense feints and sweeps) from routine receiving mechanics and broadcast tracking noise—and quantifying their downstream impact on pitcher command, umpire framing, and opposing-team perceived sign threat.

> **Why Post-Pitch Anomaly Scoring?** Rather than predicting decoy intent before the pitch (where game-state-only logistic models achieve ~0.51 ROC-AUC), OpenDecoy scores **observed pre-release glove velocity after each pitch is tracked** against that catcher's trailing 365-day Catcher × Base-State Empirical Bayes baseline.

---

## Executive Summary & Key Findings

Trained and audited across **1.78M eligible MLB pitches** (`6,664` games, `145` catchers, `1,143` pitchers, 2024–2026) from [OpenCommand](https://github.com/tomdoyo/open-command) with strict game-level chronological splits and anti-leakage controls (`[-2.00s, -0.25s]` pre-release window, `≥ 45 fps`, `li_match == 'exact'`):

| Finding | Core Metric | Details |
| :--- | :--- | :--- |
| **Near-Universal 2B Adjustment** | **98.5%** of catchers speed up | `+0.43 ft/s` mean shift on 2B vs. 1B/3B across 133 paired catchers ($p < 10^{-22}$). |
| **GMM Decoy Archetypes** | **1.96×** / **2.35×** R2 lift | Cluster 3 (`High-Velo Surge`) more than doubles on 2B (`24.2%` vs. `11.6%` on 1B/3B); directional 8-comp GMM hits `2.35×` Top-100 R2 lift (`0%` slow false positives). |
| **Catcher-Specific EB Baselines** | **881** priors · Peak **$z = +8.83$** | Trailing 365-day Catcher × Base-State EB shrinkage (`κ ≈ 1.1–1.5`) flags `1.1%` of `371.6K` 2026 test pitches (`z > 3.0`), cuts Kyle Higashioka's R2 false flags by **~56% (to 0.9%)**, and peaks at Carson Kelly (`z = +8.83`). |
| **Zero Pitcher Command Penalty** | **`+0.043 in`** (TOST $p = 0.016$) | Statistically equivalent to zero dispersion shift within $\pm 0.35\text{ in}$ (SE = `0.143`; `+0.052 in` with break controls). |
| **Minimal Realized Framing Cost** | **0.0007 wOBA/PA** (~0.7 pts) | Shadow-zone opposite-side cross-ups reduce called strikes by `6.2%` ($p = 0.0008$), occurring on only ~11% of R2 pitches. |
| **Opposing Catcher Sign-Threat Index** | **#1 in MLB: LAD (`+0.256 ft/s`)** | Controlling for each catcher's own season R2 baseline, opposing catchers add `+0.256 ft/s` against the Dodgers (`441` games, SE = `0.027`), ahead of SF (`+0.179`) and TEX (`+0.135`). |

---

## Narrative & Visual Highlights

### 1. From Zero-Shot LOF to Catcher-Specific Baselines
Unsupervised zero-shot baselines (`Local Outlier Factor`, `Isolation Forest`) surfaced dramatic sweeps in game film, but global density scoring penalized naturally active catchers (e.g., Kyle Higashioka) and produced `~31%` slow-pitch false positives (`1.11×` Top-100 R2 lift). Orienting detectors directionally and clustering movement into four GMM archetypes exposed how strongly glove tempo escalates with a runner on second base—while individual catcher baselines still span a `2×` range (Higashioka `1.21 ft/s` vs. J.T. Realmuto `2.45 ft/s` bases empty) and split into **unimodal habitual shifters** vs. **bimodal selective movers**.

<p align="center">
  <img src="assets/figures/gmm_archetypes_and_lift.png" alt="Directional Weighted Triad vs Two-Tailed LOF and 4-Cluster GMM Archetype Lift" width="90%"/>
</p>

<p align="center">
  <img src="assets/figures/regime_escalation_and_catchers.png" alt="Regime Escalation, Top Catcher Contrasts, and Historical Count Entropy" width="90%"/>
</p>

<p align="center">
  <img src="assets/figures/near_universal_2b_adjustment.png" alt="Near-Universal Catcher Adjustment Across MLB: 98.5% Speed Up on 2B" width="76%"/>
</p>

### 2. Case Study: Kyle Higashioka (Unimodal) vs. J.T. Realmuto (Bimodal)

Global anomaly thresholds fail because routine baselines span a **2× range** across catchers and follow fundamentally different distributional shapes:

| Catcher | Profile Type | Bases-Empty / 1B Baseline | Runner-on-2B Distribution | OpenDecoy Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **Kyle Higashioka** | **Habitual Unimodal Shifter** | `1.21 ft/s` | Single shifted peak (`2.23 ft/s` mean, `SD = 0.53`, `n = 689`) | Global LOF misflagged routine R2 setups; personal EB baselines cut his R2 false flags **~56% (to 0.9%)**. |
| **J.T. Realmuto** | **Selective Bimodal Mover** | `2.45 ft/s` | Widest MLB spread (`SD = 1.22`, `n = 2,175`): quiet mode (`~2.45 ft/s`) + surge mode (`~4.45 ft/s`) | Mode switching persists even within the same battery (Cristopher Sánchez); separated via a **per-catcher 2-component GMM**. |

<p align="center">
  <img src="assets/figures/higashioka_vs_realmuto_case_study.png" alt="Kyle Higashioka Unimodal vs J.T. Realmuto Selective Bimodal R2 Velocity Distributions" width="78%"/>
</p>

<p align="center">
  <img src="assets/figures/eb_priors_and_shrinkage.png" alt="Empirical Bayes Shrinkage Weight and Horizontal-Weighted Catcher Baselines Across All 8 Base States" width="90%"/>
</p>

### 3. Command vs. Shadow-Zone Framing Tradeoff
Sign obscuration carries negligible on-field cost: excess R2 glove movement passes TOST equivalence for pitcher plate dispersion (`+0.043 in`, $p = 0.016$), shows zero `2026 × two-strike` confounding across `1,797` spatial pitches ($p = 0.108\text{–}0.905$), and costs only **0.0007 wOBA/PA** in shadow-zone framing (`0.214–0.265` runs/framed strike under full RE288 state weighting).

<p align="center">
  <img src="assets/figures/command_tost_and_framing.png" alt="Non-Circular Plate Execution TOST and Cross-Up Framing Penalty" width="90%"/>
</p>

### 4. Opposing Catcher Sign-Threat Index
Using within-catcher-season demeaned R2 velocity shrunk via Empirical Bayes across all 30 MLB clubs, opposing catchers adjust their pre-pitch movement most aggressively when the **Los Angeles Dodgers** are at bat (`+0.256 ft/s`, #1 in MLB).

<p align="center">
  <img src="assets/figures/opposing_club_sign_threat.png" alt="Opposing Batting-Club R2 Movement Response Across All 30 MLB Clubs" width="82%"/>
</p>

---

## Repository Structure

```text
OpenDecoy/
├── assets/figures/                  # Publication charts extracted from final notebooks
├── configs/                         # Frozen LOF baseline config & source integrity manifest
├── docs/
│   ├── Dodgers_x_SAGB_Final_Presentation.pdf  # Formalized 36-slide final deliverable
│   ├── DATA_SCHEMA.md               # OpenCommand tables, windowing & anti-leakage rules
│   └── METHODOLOGY.md               # Technical summary of modeling iterations & statistics
├── notebooks/
│   ├── README.md                    # Guide to Notebooks 01–05
│   ├── 01_lof_baseline_eda.ipynb    # Frozen LOF zero-shot EDA baseline
│   ├── 02_catcher_analysis_core.ipynb # Main 1.78M-pitch pipeline, TOST, framing & Sign-Threat Index
│   ├── 03_eb_priors_anomaly_scoring.ipynb # Catcher EB priors, hw_velo_fps & pre-pitch ablation
│   ├── 04_shadow_zone_framing_economics.ipynb # RE24/RE288 shadow-zone framing economics
│   └── 05_gmm_yoy_trend_analysis.ipynb # Context GMM & 2024–2026 YoY movement trend exploration
├── results/                         # Derived summary tables (EB priors, cluster outcomes, 2D spatial)
├── scripts/                         # 3-stage standalone CLI pipeline (cohort/GMM, 2D FPCA, framing/trends)
├── src/opendecoy/
│   ├── catchers.py                  # MLBAM catcher ID -> full name lookup utilities
│   ├── eb_priors.py                 # Post-pitch EB priors, hw_velo_fps & bimodal 2-comp GMM
│   ├── framing_value.py             # TOST equivalence & RE24/shadow-zone ΔwOBA/PA utilities
│   ├── sign_threat.py               # 30-club catcher-season demeaned Sign-Threat Index
│   ├── features.py                  # Deterministic pre-pitch glove trajectory summarization (LOF)
│   ├── preprocessing.py             # Train-only imputation & scaling (LOF)
│   ├── contracts.py                 # Split & schema guards (LOF)
│   ├── lof.py                       # Novelty LOF scoring & ranking diagnostics
│   └── colab_pipeline.py            # Reproducible 103-game LOF runner
├── tests/                           # Unit & regression test suite
├── environment.yml                  # Conda environment specification
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### Installation & Tests

```bash
git clone https://github.com/williamlee8ucb/OpenDecoy.git
cd OpenDecoy
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### Python API Example

```python
from opendecoy import (
    compute_sign_threat_index,
    fit_catcher_bimodal_gmm,
    fit_eb_priors,
    score_with_eb_priors,
    tost_equivalence,
)

# 1. Fit trailing 365-day Catcher x Base-State EB priors & run post-pitch anomaly scoring
priors, state_stats = fit_eb_priors(dev_df, value_col="glove_velo_fps", trailing_days=365)
scored = score_with_eb_priors(test_df, priors, state_hyperparams=state_stats)

# 2. Check bimodal mode switching for a selective mover (e.g., J.T. Realmuto)
profile = fit_catcher_bimodal_gmm(realmuto_r2_velocities)

# 3. Verify command equivalence (TOST within ±0.35 in)
tost = tost_equivalence(estimate=0.0431, se=0.1427, df=5000, delta=0.35)
assert tost.equivalent

# 4. Compute Opposing Catcher Sign-Threat Index
leaderboard = compute_sign_threat_index(r2_pitches_df)
```

---

## Limitations & Future Exploration

- **Limitations:** Broadcast computer-vision tracking relies on single-camera center-field angles (causing subtle cross-park geometric variance, though ~73% of 2024→2026 baseline drift survives camera/park controls) and cuts off at `-0.25s` before ball release.
- **Future Work:** Test situational run-value upside of the Opposing Catcher Sign-Threat Index, compare homegrown vs. free-agent organizational catching philosophies, link glove profiles to framing/blocking metrics, and validate against Hawk-Eye 3D pose tracking.

---

## Team & Acknowledgements

Built by the **Sports Analytics Group @ Berkeley (SAGB)** in partnership with the **Los Angeles Dodgers**:

- **Project Managers:** Chris Song, William Lee
- **Model Developers:** Aayan Agarwal, Zack Bukovec, Moataz Bayoumi
- **Data Engineers:** Jed Frankel, Isaac Xu

Tracking data sourced from [OpenCommand](https://github.com/tomdoyo/open-command) and MLB Statcast / Baseball Savant.
