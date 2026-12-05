# OpenDecoy Methodology & Modeling Evolution

This document summarizes the technical narrative presented in [`Dodgers_x_SAGB_Final_Presentation.pdf`](Dodgers_x_SAGB_Final_Presentation.pdf).

## 1. Motivation & Problem Framing

Catchers routinely add pre-pitch glove feints, sweeps, and late target shifts—especially with a runner on second base (2B)—to disguise pitch selection and target location from sign-stealing. Separating **intentional decoy movement** from routine receiving setup and computer-vision noise serves two front-office goals:

1. **Sign-Defense Quantification:** Measure when, how much, and against whom catchers obscure their pre-pitch presentation.
2. **Cleaner Command & Target Models:** Flag high-movement decoy pitches so downstream pitch-command models do not confuse intentional pre-pitch deception with pitcher execution misses.

## 2. Exploratory Zero-Shot Modeling & Why We Pivoted

Without ground-truth labeled decoy clips, we first evaluated unsupervised anomaly detectors as an exploratory lens:

- **Local Outlier Factor (LOF, 14 features, Manhattan distance, $k=50$):** Evaluated on 103 development games (84 train / 19 validation, 4,449 pitches) in `notebooks/01_lof_baseline_eda.ipynb`. LOF surfaced dramatic sweeps in film review, but two-tailed scoring suffered **~31% slow-pitch false positives**, achieved only **1.11× Top-100 runner-on-2B (R2) lift**, and misflagged routine high-tempo catchers (e.g., Kyle Higashioka).
- **Isolation Forest & Feature Orthogonalization:** Orienting detectors **one-sided / directionally** toward excess movement eliminated slow false positives and boosted Top-100 R2 separation, while VIF auditing reduced collinearity from `max VIF = 33.47` down to `1.01`.
- **Gaussian Mixture Models (GMM) Archetypes:** A 4-cluster GMM ordered by residual velocity (`notebooks/02_catcher_analysis_core.ipynb`) revealed clear behavioral regimes:
  - **C0 Quiet / Statue** (`-1.06 ft/s`, `0.47×` R2 lift)
  - **C1 Subdued Setup** (`-0.41 ft/s`, `0.64×` R2 lift)
  - **C2 Active Setup** (`+0.36 ft/s`, `0.97×` R2 lift)
  - **C3 High-Velo Surge** (`+1.53 ft/s`, `1.96×` R2 lift; cluster share more than doubles on 2B at `24.2%` vs. `11.6%` on 1B/3B)
  - A directional 8-component GMM reaches **2.35× Top-100 R2 lift** with **0% slow false positives**.

Across **133 paired MLB catchers**, **98.5%** move their glove faster on 2B than on 1B/3B (`+0.43 ft/s` mean shift, $p < 10^{-22}$). Yet global cutoffs still fail because routine baseline tempos span a **2× range** across catchers (e.g., Kyle Higashioka bases-empty `1.21 ft/s` vs. J.T. Realmuto `2.45 ft/s`).

## 3. Catcher-Specific Empirical Bayes Baselines & Post-Pitch Scoring

To score each pitch after release against **that catcher's own situational norm** while stabilizing small samples (`src/opendecoy/eb_priors.py`), we fit **Empirical Bayes (EB)** priors across all 8 base states (and trailing 365-day windows):

$$\mu^{\text{EB}}_{c,s} = w_{c,s}\,\bar{y}_{c,s} + (1 - w_{c,s})\,\mu_{\text{league},s}, \qquad w_{c,s} = \frac{n_{c,s}}{n_{c,s} + \kappa_s}, \qquad \kappa_s = \frac{\sigma^2_{\text{within},s}}{\sigma^2_{\text{between},s}}$$

- **Post-Pitch Anomaly Scoring vs. Pre-Pitch Prediction:** OpenDecoy is a **post-pitch anomaly scorer**—it evaluates observed pre-release (`[-2.00s, -0.25s]`) glove velocity after the pitch is tracked rather than attempting to predict decoy intent solely from pre-pitch state (our pre-pitch logistic regression ablation achieved only ~0.51 ROC-AUC). On unweighted `glove_velo_fps`, $\kappa \approx 1.1\text{–}1.5$ yields **881 Catcher × Base-State priors**.
- **2026 Post-Pitch Anomaly Scoring (`371.6K` pitches):** $z > 3.0$ flags **1.1%** of pitches overall (**0.8%** on R2); Top-100 spans **24 catchers** (averaging `+2.9 ft/s` above prior), peaking at **Carson Kelly ($z = +8.83$)**, while **cutting Kyle Higashioka's R2 false flags by ~56% (to 0.9%)**.
- **Case Study — Kyle Higashioka (Unimodal) vs. J.T. Realmuto (Bimodal):**
  - **Kyle Higashioka (Habitual Unimodal Shifter):** Shifts cleanly from `1.21 ft/s` (1B / bases-empty baseline) to a single elevated R2 distribution (`2.23 ft/s` mean, `SD = 0.53`, `n = 689`). Global LOF flagged his routine R2 setups as outliers; personal EB baselines reduce his R2 false flags by ~56% to `0.9%`.
  - **J.T. Realmuto (Selective Bimodal Mover):** Exhibits the widest R2 movement spread in MLB (`SD = 1.22`, `n = 2,175`), alternating between a quiet mode (`~2.45 ft/s`) and an active surge mode (`~4.45 ft/s`) even within the same battery (e.g., Cristopher Sánchez). Fitting a per-catcher 2-component GMM isolates mode switching without penalizing habitual R2 shifters.
- **Directional Horizontal Weighting Extension (`notebooks/03_eb_priors_anomaly_scoring.ipynb`):** Weighting horizontal displacement 5.7:1 (`0.85 * cos_h + 0.15 * sin_v`) produces `hw_velo_fps`, raising the lateral-to-vertical `dx/dz` ratio in Top-100 R2 anomalies from `0.74` to `2.60` and suppressing vertical pop-up false positives.

## 4. Applied Front-Office Findings

### Pitcher Command vs. Shadow-Zone Framing (`src/opendecoy/framing_value.py`)
- **Zero Command Penalty (TOST Passed):** Using 1.78M leave-one-out `(pitcher_id, pitch_type)` bases-empty centroids to avoid circularity, excess R2 glove movement shifts physical plate dispersion by only **`+0.043 in`** (`SE = 0.143`; `+0.052 in` with pitch-break controls), passing Two One-Sided Equivalence Testing within $\pm 0.35\text{ in}$ ($p = 0.016\text{–}0.018$).
- **No 2026 Two-Strike Confounding:** Across 1,797 audited spatial pitches, all `2026 × two-strike` interaction terms are statistically non-significant ($p = 0.108\text{–}0.905$).
- **Negligible Framing Cost:** Opposite-side cross-ups on borderline shadow-zone takes lower called-strike probability by **6.2%** ($p = 0.0008$), occurring on ~11% of R2 pitches—costing just **0.0007 wOBA/PA** (~0.7 pts), corroborated under full RE24/RE288 count-and-base-out run values in `notebooks/04_shadow_zone_framing_economics.ipynb`.

### Opposing Catcher Sign-Threat Index (`src/opendecoy/sign_threat.py`)
Demeaning each R2 pitch by the opposing catcher's own `(catcher_id, season)` R2 baseline and applying EB shrinkage across 30 MLB clubs measures which batting lineups opposing batteries fear most on 2B:
- **#1 Los Angeles Dodgers (LAD):** **`+0.256 ft/s`** (`441` games, `SE = 0.027`)
- **#2 San Francisco Giants (SF):** `+0.179 ft/s`
- **#3 Texas Rangers (TEX):** `+0.135 ft/s`

## 5. Limitations

- **Broadcast Camera Angles & Optics:** Subtle center-field camera angle differences across ballparks affect 2D projected displacement; while ~73% of 2024→2026 baseline drift survives camera/park fixed effects (`notebooks/02_catcher_analysis_core.ipynb`), single-camera broadcast geometry remains noisier than Hawk-Eye 3D pose tracking.
- **Pre-Release Cutoff (`-0.25s`):** OpenCommand's raw tracking ends 15 frames (`-0.25s`) before ball release, so final late-flight receiving tweaks inside `(-0.25s, 0.0s)` are unobserved.
