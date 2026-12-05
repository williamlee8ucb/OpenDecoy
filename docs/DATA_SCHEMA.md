# OpenCommand Dataset & Hygiene Reference

OpenDecoy is built on **OpenCommand** (`tomdoyo/open-command`, 2024–2026 MLB seasons), an open-source broadcast pitch and catcher mitt-tracking dataset providing frame-level 2D glove trajectories, inferred targets, and pitch outcomes.

## Cohort Scale & Primary Keys

- **Validated cohort:** **1,783,076** eligible pitches across **6,664 MLB games**, **145 catchers**, and **1,143 pitchers** (`>= 45 fps` broadcast frame rate).
- **Primary keys:**
  - `game_id` / `game_pk`: MLB game identifier
  - `at_bat_id`: `<game_pk>-<at_bat_number>` (plate appearance)
  - `pitch_id` / `play_id`: Statcast pitch UUID joining pitch-level tables to frame-level trajectories and OpenCommand target estimates

## Queryable DuckDB / Parquet Tables (Full OpenCommand EDA Build)

| Table / View | Grain | Rows | Description |
| :--- | :--- | ---: | :--- |
| `games` | Game | 6,868 | Game date, season, game type, home/away clubs, innings |
| `at_bats` | Plate appearance | 518,657 | Inning, outs, batter/pitcher IDs, PA outcome, `pitcher_changed_mid_ab` |
| `pitches` | Validated pitch | 2,004,190 | Statcast pitch attributes, count, base state, and within-AB / within-game sequencing |
| `pitch_features` | Pitch | 2,004,190 | Leverage index (`li`, `li_match`), glove velocity (`glove_velo_fps`), as-of usage rates |
| `targets` | Pitch | 1,830,986 | OpenCommand `naive_*` and `inferred_*` target coordinates (inches) + `plausible` flag |
| `pitches_enriched` | Pitch (view) | 2,004,190 | Joined `pitches` + `pitch_features` + `targets` |

## Data Hygiene & Anti-Leakage Guardrails

1. **Strict Game-Level Splits:** Every pitch in a game stays in the same split:
   - **Development:** Chronological training & calibration games (`2024-03-20` through `2026-04-29`).
   - **Reserved Spatial Cohort:** **90 games** (`30` per season, 2024–2026) used exclusively for 2D waveform / FPCA and two-strike spatial audits (`1,797` eligible pitches), with zero game overlap against scalar dev or holdout splits.
   - **Chronological 2026 Holdout:** `2026-04-30` / `2026-05-06` onward (`~371.6K` test pitches).
2. **Pre-Pitch Windowing (`[-2.00s, -0.25s]`):**
   - Full pre-pitch window `[-2.00s, -0.25s]` prior to ball release.
   - Early setup `[-1.50s, -0.80s]` vs. late break `[-0.80s, -0.25s]`.
   - **Hard `-0.25s` cutoff** (verified at frame `-15` in raw `gloveball_tracks` files) prevents ball flight and pitch receiving from leaking into pre-pitch features.
3. **Tracking Cleanup & Filtering:**
   - Require broadcast frame rate `>= 45 fps` and `>= 23` valid glove frames in window.
   - Enforce `0–15 ft/s` glove velocity plausibility bounds, drop zero-velocity tracking dropouts, omit frame gaps `> 0.10s`, and filter horizontal camera jitter `< 0.25 in`.
4. **Hidden MNAR Leakage Guard (`li_match != 'exact'`):**
   - Unmatched leverage / out states occur disproportionately when runners are on 2B; any leverage-stratified analysis masks `li_match != 'exact'`.
5. **Post-Pitch Target Leak Exclusion:**
   - Pre-pitch predictive models explicitly exclude post-pitch / target-derived columns (`inferred_x_in`, `inferred_z_in`, `naive_x_in`, `naive_z_in`, `is_open_side`, `glove_velo_fps`).

## Staging Local Data

Large raw `.parquet` and `.duckdb` files are intentionally excluded from git tracking (`data/` is gitignored). To run the full notebooks locally:

1. Obtain the OpenCommand / derived pitch tables (`pitches_2024_2026_onehot.csv`, `targets.parquet`, `games.parquet`, `catcher_game_trends.csv`, `holdout_opencommand_joined.parquet`) from `tomdoyo/open-command` / project storage.
2. Place them under `data/` (and `data/final_deliverables/`), or set `OPENDECOY_DATA_DIR=/path/to/your/data`.
3. Notebook `01_lof_baseline_eda.ipynb` automatically fetches the pinned 103-game LOF development subset from OpenCommand if `DATA_MODE="download"`.
