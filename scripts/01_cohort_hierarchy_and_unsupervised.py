#!/usr/bin/env python3
"""
01_cohort_hierarchy_and_unsupervised.py

Part 1 of Catcher Glove Movement & Base Occupancy Analysis (Full 3-Year Dataset):
- Coverage, historical repertoire Shannon entropy, and game splits (~1.78M pitches)
- Stage-1 (full-dev OOF) and Stage-3 (1.78M LOO variance-component) hierarchies
  with intra-season month detrending and game-clustered variance components
- Catcher-level paired hypothesis tests (EB contrasts) & Avenue 4.2 (entropy)
- Unsupervised anomaly detection (GMM, IsolationForest, LOF) & video triage
- Exports intermediate scored splits for Scripts 02 and 03.
"""

import os
import warnings

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore", message=".*IProgress not found.*")

import ctypes
import gc
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from huggingface_hub import hf_hub_download as download_dataset_file
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def _patch_legacy_threadpoolctl() -> None:
    """Handle threadpoolctl < 3.1 crashing on NumPy 1.26+ openblas64_ symbols on macOS."""
    try:
        import threadpoolctl
        ver = tuple(int(p) for p in threadpoolctl.__version__.split(".")[:2] if p.isdigit())
        if ver >= (3, 1):
            return
        mod_cls = getattr(threadpoolctl, "_OpenBLASModule", None)
        if mod_cls is None:
            return

        def _sym(dynlib, name):
            return getattr(dynlib, name, None) or getattr(dynlib, f"{name}64_", None)

        def _get_version(self):
            fn = _sym(self._dynlib, "openblas_get_config")
            if fn is None:
                return None
            fn.restype = ctypes.c_char_p
            raw = fn()
            if not raw:
                return None
            parts = raw.split()
            return parts[1].decode("utf-8") if len(parts) > 1 and parts[0] == b"OpenBLAS" else None

        def _get_num_threads(self):
            fn = _sym(self._dynlib, "openblas_get_num_threads")
            return fn() if fn is not None else None

        def _set_num_threads(self, num_threads):
            fn = _sym(self._dynlib, "openblas_set_num_threads")
            return fn(num_threads) if fn is not None else None

        def _get_threading_layer(self):
            fn = _sym(self._dynlib, "openblas_get_parallel")
            if fn is None:
                return "unknown"
            layer = fn()
            return "openmp" if layer == 2 else ("pthreads" if layer == 1 else "disabled")

        def _get_architecture(self):
            fn = _sym(self._dynlib, "openblas_get_corename")
            if fn is None:
                return None
            fn.restype = ctypes.c_char_p
            raw = fn()
            return raw.decode("utf-8") if raw else None

        mod_cls.get_version = _get_version
        mod_cls.get_num_threads = _get_num_threads
        mod_cls.set_num_threads = _set_num_threads
        mod_cls.get_threading_layer = _get_threading_layer
        mod_cls.get_architecture = _get_architecture
    except Exception:
        pass


def _patch_scipy_lazywhere() -> None:
    """Restore scipy._lib._util._lazywhere removed in SciPy >=1.16 for statsmodels <=0.14.2."""
    try:
        import scipy._lib._util as _sutil
        if hasattr(_sutil, "_lazywhere"):
            return

        def _lazywhere(cond, arrays, f, fillvalue=None, f2=None):
            cond = np.asarray(cond, dtype=bool)
            arrays = [np.asarray(a) for a in arrays]
            b_cond, *b_arrays = np.broadcast_arrays(cond, *arrays)
            tcode = np.mintypecode([a.dtype.char for a in arrays])
            fill = np.nan if fillvalue is None else fillvalue
            out = np.full(b_cond.shape, fill_value=fill, dtype=tcode)
            if np.any(b_cond):
                out[b_cond] = f(*(a[b_cond] for a in b_arrays))
            if f2 is not None and np.any(~b_cond):
                out[~b_cond] = f2(*(a[~b_cond] for a in b_arrays))
            return out

        _sutil._lazywhere = _lazywhere
    except Exception:
        pass


_patch_legacy_threadpoolctl()
_patch_scipy_lazywhere()

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

hf_hub_download = partial(download_dataset_file, revision="06c0e0e5b441e8541b69a564e7dc9b5f39b9031d")


def resolve_data_dir(filename: str = "pitches_2024_2026_onehot.csv") -> Path:
    """Locate the project data directory via env var or repo-relative paths."""
    for env_var in ("OPENDECOY_DATA_DIR", "DODGERS_DATA_DIR"):
        env_dir = os.environ.get(env_var)
        if env_dir:
            candidate = Path(env_dir).expanduser().resolve()
            if (candidate / filename).is_file():
                return candidate
            raise FileNotFoundError(f"{env_var}={candidate} does not contain '{filename}'.")

    searched = []
    cwd = Path.cwd().resolve()
    repo_root = Path(__file__).resolve().parents[1]
    for base in [cwd, *cwd.parents, repo_root]:
        for sub in [base / "data", base / "Data", base]:
            if sub not in searched:
                searched.append(sub)
                if (sub / filename).is_file():
                    return sub

    raise FileNotFoundError(f"Could not locate '{filename}'. Searched: {searched}")


@dataclass(frozen=True)
class AnalysisConfig:
    seed: int = 42
    n_splits: int = 5
    bootstraps: int = 300
    m_prior_month: float = 500.0
    m_prior_catcher: float = 25.0
    m_prior_battery: float = 15.0
    m_prior_sd: float = 20.0
    min_sd_floor: float = 0.35
    lof_k: int = 50
    lof_metric: str = "manhattan"
    lof_max_train: int = 100_000
    unsup_features: Tuple[str, ...] = (
        "z_battery_resid_full",
        "catcher_vs_sit_shift_full",
        "battery_vs_catcher_shift_full",
    )
    unsup_weights: Tuple[float, ...] = (1.0, 1.0, 1.0)
    gmm_grid_components: Tuple[int, ...] = (2, 3, 4, 6, 8)
    gmm_stability_seeds: Tuple[int, ...] = (42, 100, 500)
    min_entropy_prior_n: int = 20


CFG = AnalysisConfig()
REGIME_ORDER = ["bases_empty", "runners_1b_3b", "runner_on_2nd"]
DATA_DIR = resolve_data_dir()
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "catcher_analysis"
OUTPUT_DIR = Path(
    os.environ.get("OPENDECOY_OUTPUT_DIR") or os.environ.get("DODGERS_OUTPUT_DIR") or str(DEFAULT_OUTPUT_DIR)
).expanduser().resolve()
FINAL_DIR = OUTPUT_DIR / "final_deliverables"
FIG_DIR = FINAL_DIR / "figures"
FINAL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
REFERENCE_DIR = DATA_DIR.parent / "Models" / "Anomaly Detection Iteration 1" / "catcher_analysis_audited_outputs"
assert OUTPUT_DIR.resolve() != REFERENCE_DIR.resolve()

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120

print(f"DATA_DIR:  {DATA_DIR}")
print(f"FINAL_DIR: {FINAL_DIR}")


# =============================================================================
# 1. Coverage, historical repertoire, and game splits
# =============================================================================
onehot_path = DATA_DIR / "pitches_2024_2026_onehot.csv"
usage_path = DATA_DIR / "pitch_usage_features.parquet"

df_pl = pl.read_csv(onehot_path)
if "is_open_side" in df_pl.columns:
    df_pl = df_pl.drop("is_open_side")

if usage_path.is_file():
    usage_pl = pl.read_parquet(
        usage_path,
        columns=["pitch_id", "usage_rate_in_count_shrunk", "prior_pitches_in_count"],
    )
    df_pl = df_pl.join(usage_pl, on="pitch_id", how="left", validate="1:1")
    del usage_pl

df_pl = df_pl.with_columns([
    pl.col("game_date").str.slice(0, 4).cast(pl.Int32).alias("season"),
    (pl.col("balls").cast(pl.Utf8) + "-" + pl.col("strikes").cast(pl.Utf8)).alias("count_state"),
    pl.when(pl.col("fb") == 1).then(pl.lit("FB"))
      .when(pl.col("brk") == 1).then(pl.lit("BRK"))
      .when(pl.col("os") == 1).then(pl.lit("OS"))
      .otherwise(pl.lit("OTHER")).alias("pitch_family"),
    (
        (pl.col("base_2B") == 1) | (pl.col("base_1B_2B") == 1) |
        (pl.col("base_2B_3B") == 1) | (pl.col("base_loaded") == 1)
    ).cast(pl.Int32).alias("runner_on_2nd"),
    pl.when(
        (pl.col("base_2B") == 1) | (pl.col("base_1B_2B") == 1) |
        (pl.col("base_2B_3B") == 1) | (pl.col("base_loaded") == 1)
    ).then(pl.lit("runner_on_2nd"))
      .when(pl.col("base_empty") == 1).then(pl.lit("bases_empty"))
      .otherwise(pl.lit("runners_1b_3b")).alias("regime"),
    pl.when((pl.col("li_match") == "exact") & pl.col("li").is_finite() & (pl.col("li") >= 0))
      .then(pl.col("li")).otherwise(None).cast(pl.Float64).alias("li_exact"),
    pl.when((pl.col("li_match") == "exact") & pl.col("outs").cast(pl.Float64).is_in([0.0, 1.0, 2.0]))
      .then(pl.col("outs")).otherwise(None).cast(pl.Float64).alias("outs_exact"),
    (
        pl.col("glove_velo_fps").is_not_null() & pl.col("glove_velo_fps").is_finite() &
        (pl.col("glove_velo_fps") > 0.0) & (pl.col("glove_velo_fps") < 15.0) &
        pl.col("catcher_id").is_not_null() & pl.col("pitcher_id").is_not_null()
    ).alias("movement_eligible"),
])

# Reconstruct count probabilities from pitches strictly before each calendar date.
history = pl.read_parquet(usage_path, columns=["pitch_id", "pitcher_id", "game_date", "balls", "strikes", "pitch_type"])
assert history["pitch_id"].n_unique() == len(history)
history = history.drop_nulls(["pitcher_id", "game_date", "balls", "strikes", "pitch_type"])
by_count = ["pitcher_id", "balls", "strikes"]
by_type = by_count + ["pitch_type"]
day = "game_date"
daily = history.group_by(by_type + [day]).len().rename({"len": "today"})
grid = history.select(by_count + [day]).unique().join(history.select(["pitcher_id", "pitch_type"]).unique(), on="pitcher_id")
grid = grid.join(daily, on=by_type + [day], how="left").with_columns(pl.col("today").fill_null(0).cast(pl.Int64))
grid = grid.sort(day).with_columns((pl.col("today").cum_sum().over(by_type) - pl.col("today")).alias("prior_type_count"))
overall = history.group_by(["pitcher_id", "pitch_type", day]).len()
all_days = history.select(["pitcher_id", day]).unique().join(history.select(["pitcher_id", "pitch_type"]).unique(), on="pitcher_id")
overall = all_days.join(overall, on=["pitcher_id", "pitch_type", day], how="left").with_columns(pl.col("len").fill_null(0).cast(pl.Int64)).sort(day)
overall = overall.with_columns((pl.col("len").cum_sum().over(["pitcher_id", "pitch_type"]) - pl.col("len")).alias("prior_type"))
overall = overall.with_columns((pl.col("prior_type") / pl.col("prior_type").sum().over(["pitcher_id", day])).alias("overall_rate"))
grid = grid.join(overall.select(["pitcher_id", "pitch_type", day, "overall_rate"]), on=["pitcher_id", "pitch_type", day])
grid = grid.with_columns(pl.col("prior_type_count").sum().over(by_count + [day]).alias("n_prior_count")).filter(pl.col("n_prior_count") > 0)
grid = grid.with_columns(((pl.col("prior_type_count") + 20 * pl.col("overall_rate")) / (pl.col("n_prior_count") + 20)).alias("p")).filter(pl.col("p") > 0)
ent_pl = grid.group_by(by_count + [day]).agg(
    (-(pl.col("p") * pl.col("p").log(2))).sum().alias("count_entropy_bits"),
    pl.col("p").max().alias("max_pitch_prob"),
    pl.col("n_prior_count").first(),
    pl.col("p").sum().alias("mass"),
)
assert (ent_pl["mass"] - 1).abs().max() < 1e-9
ent_pl = ent_pl.drop("mass").with_columns(
    (2.0 ** pl.col("count_entropy_bits")).alias("effective_pitches"),
    pl.col(day).dt.to_string("%Y-%m-%d"),
    pl.col("balls", "strikes").cast(pl.Int32),
)
del grid, history, overall, daily, all_days

cov_table = (
    df_pl.group_by(["season", "regime"])
    .agg([
        pl.len().alias("total_pitches"),
        pl.col("movement_eligible").sum().alias("valid_movement_pitches"),
        (1.0 - pl.col("movement_eligible").mean()).alias("missing_movement_rate"),
    ])
    .sort(["season", "regime"]).to_pandas()
)
mnar_table = (
    df_pl.group_by(["regime", "li_match"])
    .agg(pl.len().alias("pitches"))
    .with_columns((pl.col("pitches") / pl.col("pitches").sum().over("regime")).alias("share_within_regime"))
    .sort(["regime", "li_match"]).to_pandas()
)

print("=== Full-Dataset Movement Coverage (2024 through 2026-08-20) ===")
print(cov_table.to_string(index=False))
print("=== MNAR Audit: Leverage Provenance (li_match) by Base Regime ===")
print(mnar_table.to_string(index=False))

select_cols = [
    "pitch_id", "game_pk", "game_date", "season", "catcher_id", "pitcher_id",
    "pitch_type", "pitch_family", "count_state", "balls", "strikes",
    "pitcher_handedness", "batter_handedness", "base_state", "regime",
    "runner_on_2nd", "li_exact", "outs_exact", "li_match",
    "usage_rate_in_count_shrunk", "prior_pitches_in_count", "glove_velo_fps",
]
available_cols = [c for c in select_cols if c in df_pl.columns]
eligible_pl = df_pl.filter(pl.col("movement_eligible")).select(available_cols)

# Preserve exact holdout cutoff and fold assignments from the reference manifest,
# while expanding to all eligible pitches across 2024-2026.
cohort_manifest = pl.read_parquet(REFERENCE_DIR / "cohort_manifest.parquet")
cutoff = str(cohort_manifest.filter(pl.col("split") == "holdout")["game_date"].min())
manifest_games = cohort_manifest.select(["game_pk", "outer_fold"]).unique()
if manifest_games["game_pk"].n_unique() != len(manifest_games):
    raise ValueError("Cohort manifest maps a game_pk to multiple outer folds.")

df_cohort_pl = (
    eligible_pl
    .join(manifest_games, on="game_pk", how="left")
    .with_columns([
        pl.coalesce([
            pl.col("outer_fold"),
            (pl.col("game_pk").cast(pl.Int64) % CFG.n_splits).cast(pl.Int64),
        ]).alias("outer_fold"),
        pl.col("pitcher_id").cast(pl.Int64),
        pl.col("balls").cast(pl.Int32),
        pl.col("strikes").cast(pl.Int32),
    ])
    .with_columns(
        pl.when(pl.col("game_date") >= cutoff).then(pl.lit("holdout"))
          .when(pl.col("outer_fold") == 0).then(pl.lit("spatial"))
          .otherwise(pl.lit("dev"))
          .alias("split")
    )
    .join(ent_pl, on=["pitcher_id", "game_date", "balls", "strikes"], how="left")
    .sort(["game_pk", "pitch_id"])
)
df_cohort = df_cohort_pl.to_pandas().rename(columns={"li_exact": "li", "outs_exact": "outs"})
df_cohort["li_bucket"] = (
    pd.cut(df_cohort["li"], bins=[-np.inf, 0.85, 2.0, np.inf], labels=["low", "medium", "high"], right=False)
    .astype(object).fillna("unmatched")
)

manifest_check = cohort_manifest.to_pandas().merge(
    df_cohort[["pitch_id", "game_pk", "game_date", "outer_fold", "split"]],
    on=["pitch_id", "game_pk", "game_date"],
    how="left",
    suffixes=("_manifest", ""),
)
if manifest_check["split"].isna().any():
    raise ValueError("A cohort manifest pitch is missing, no longer eligible, or has a changed game/date.")
if not (
    (manifest_check["outer_fold"] == manifest_check["outer_fold_manifest"]).all()
    and (manifest_check["split"] == manifest_check["split_manifest"]).all()
):
    raise ValueError("Full-dataset split assignments disagree with the reference cohort manifest.")
if (set(df_cohort["outer_fold"]) != set(range(CFG.n_splits))
    or set(df_cohort["split"]) != {"dev", "holdout", "spatial"}
    or not df_cohort.groupby("game_pk")[["outer_fold", "split"]].nunique().eq(1).all().all()):
    raise ValueError("Full-dataset cohort contains invalid or inconsistent game assignments.")
spatial_ids = set(df_cohort.loc[df_cohort.outer_fold.eq(0), "game_pk"])
cutoff = df_cohort.loc[df_cohort.split.eq("holdout"), "game_date"].min()
expected_split = np.select(
    [df_cohort.game_date.ge(cutoff), df_cohort.game_pk.isin(spatial_ids)],
    ["holdout", "spatial"],
    default="dev",
)
if not np.array_equal(df_cohort["split"], expected_split):
    raise ValueError("Split assignments disagree with the chronological cutoff.")
print("Chronological holdout begins:", cutoff)

assert df_pl["pitch_id"].n_unique() == len(df_pl) and df_cohort.pitch_id.is_unique
full_r2 = float(eligible_pl["runner_on_2nd"].mean())
cohort_r2 = float(df_cohort["runner_on_2nd"].mean())
ent_match = float(df_cohort["count_entropy_bits"].notna().mean())
null_zero_rate = float((df_cohort.loc[df_cohort["count_entropy_bits"].isna(), "prior_pitches_in_count"].fillna(0) == 0).mean())
assert ent_pl["count_entropy_bits"].is_finite().all()

print(
    f"\nFull Eligible Cohort: {len(df_cohort):,} pitches | {df_cohort['game_pk'].nunique():,} games | "
    f"{df_cohort['catcher_id'].nunique()} catchers | {df_cohort['pitcher_id'].nunique():,} pitchers"
)
print(
    f"Full Eligible R2 Rate: {full_r2:.2%} | Cohort R2 Rate: {cohort_r2:.2%} "
    f"(dev={(df_cohort['split']=='dev').sum():,}, spatial={(df_cohort['split']=='spatial').sum():,}, "
    f"holdout={(df_cohort['split']=='holdout').sum():,})"
)
print(f"Pre-Game Shannon Entropy Match Rate: {ent_match:.2%} | 0-prior rate among nulls: {null_zero_rate:.2%}")

del eligible_pl, df_cohort_pl, ent_pl, manifest_check
_ = gc.collect()


# =============================================================================
# 2. Stage-1 (Full-Dev OOF) & Stage-3 (1.78M LOO) Hierarchies
# =============================================================================
HIERARCHY_COLS = [
    "expected_sit_velo_fps", "expected_catcher_velo_fps", "expected_battery_velo_fps",
    "sit_residual_fps", "catcher_residual_fps", "battery_residual_fps",
    "catcher_empty_sd", "z_battery_resid",
]


def _extract_month(frame: pd.DataFrame) -> pd.Series:
    """Extract calendar month from game_date (with 0 fallback when absent)."""
    if "month" in frame.columns:
        return pd.to_numeric(frame["month"], errors="coerce").fillna(0).astype(int)
    if "game_date" in frame.columns:
        return pd.to_numeric(frame["game_date"].astype(str).str.slice(5, 7), errors="coerce").fillna(0).astype(int)
    return pd.Series(0, index=frame.index, dtype=int)


def _lookup_exp_sit(frame: pd.DataFrame, art: dict) -> pd.Series:
    tmp = (
        frame[["season", "pitch_family", "count_state"]]
        .merge(art["sit"], on=["season", "pitch_family", "count_state"], how="left")
        .merge(art["sit_spf"], on=["season", "pitch_family"], how="left")
        .merge(art["sit_s"], on=["season"], how="left")
    )
    return tmp["exp_sit_cell"].fillna(tmp["exp_sit_spf"]).fillna(tmp["exp_sit_s"]).fillna(art["global_mean"])


def fit_empty_hierarchy(
    train_df: pd.DataFrame, m_catcher: float = 25.0, m_battery: float = 15.0,
    m_sd: float = 20.0, min_sd_floor: float = 0.35, m_month: float = CFG.m_prior_month,
) -> dict:
    """Fit additive intra-season & season-detrended 3-tier EB hierarchy strictly on bases_empty."""
    empty = train_df[train_df["regime"] == "bases_empty"].copy()
    if len(empty) < 50:
        raise ValueError("Insufficient bases_empty pitches in training fold.")
    empty["_month"] = _extract_month(empty)

    # Estimate within-season intra-year month progression after stripping (pitch_family, count_state) mix
    pf_cs = empty.groupby(["pitch_family", "count_state"], observed=True)["glove_velo_fps"].mean().rename("_pf_cs").reset_index()
    empty = empty.merge(pf_cs, on=["pitch_family", "count_state"], how="left")
    empty["_r_mix"] = empty["glove_velo_fps"] - empty["_pf_cs"].fillna(empty["glove_velo_fps"].mean())
    s_mix = empty.groupby("season", observed=True)["_r_mix"].mean().rename("_s_mix").reset_index()
    empty = empty.merge(s_mix, on="season", how="left")
    empty["_r_mix_ws"] = empty["_r_mix"] - empty["_s_mix"].fillna(0.0)

    valid_m = empty[empty["_month"] > 0]
    if len(valid_m) > 0 and valid_m["_month"].nunique() >= 2:
        m_stats = valid_m.groupby("_month", observed=True)["_r_mix_ws"].agg(m_mean="mean", m_n="count").reset_index()
        m_stats["month_adj"] = (m_stats["m_n"] / (m_stats["m_n"] + m_month)) * m_stats["m_mean"]
        month_adj_df = m_stats[["_month", "month_adj"]]
    else:
        month_adj_df = pd.DataFrame({"_month": pd.Series(dtype=int), "month_adj": pd.Series(dtype=float)})

    empty = empty.merge(month_adj_df, on="_month", how="left")
    empty["month_adj"] = empty["month_adj"].fillna(0.0)
    empty["_velo_deseason"] = empty["glove_velo_fps"] - empty["month_adj"]

    global_mean = float(empty["_velo_deseason"].mean())
    sit = empty.groupby(["season", "pitch_family", "count_state"], observed=True)["_velo_deseason"].mean().rename("exp_sit_cell").reset_index()
    sit_spf = empty.groupby(["season", "pitch_family"], observed=True)["_velo_deseason"].mean().rename("exp_sit_spf").reset_index()
    sit_s = empty.groupby(["season"], observed=True)["_velo_deseason"].mean().rename("exp_sit_s").reset_index()
    sit_art = {"global_mean": global_mean, "sit": sit, "sit_spf": sit_spf, "sit_s": sit_s}
    empty["exp_sit"] = _lookup_exp_sit(empty, sit_art).to_numpy() + empty["month_adj"].to_numpy()
    empty["r_sit"] = empty["glove_velo_fps"] - empty["exp_sit"]

    c_stats = empty.groupby(["catcher_id", "pitch_family", "count_state"], observed=True)["r_sit"].agg(mean_r_sit="mean", c_n="count").reset_index()
    c_stats["catcher_adj"] = (c_stats["c_n"] / (c_stats["c_n"] + m_catcher)) * c_stats["mean_r_sit"]
    empty = empty.merge(c_stats[["catcher_id", "pitch_family", "count_state", "catcher_adj"]], on=["catcher_id", "pitch_family", "count_state"], how="left")
    empty["catcher_adj"] = empty["catcher_adj"].fillna(0.0)
    s_off_c = empty.groupby("season", observed=True)["catcher_adj"].mean().rename("s_off_c").reset_index()
    empty = empty.merge(s_off_c, on="season", how="left")
    empty["r_catcher"] = empty["r_sit"] - (empty["catcher_adj"] - empty["s_off_c"].fillna(0.0))

    bat = empty.groupby(["pitcher_id", "catcher_id", "pitch_family"], observed=True)["r_catcher"].agg(mean_r_catcher="mean", b_n="count").reset_index()
    bat["battery_adj"] = (bat["b_n"] / (bat["b_n"] + m_battery)) * bat["mean_r_catcher"]
    empty = empty.merge(bat[["pitcher_id", "catcher_id", "pitch_family", "battery_adj"]], on=["pitcher_id", "catcher_id", "pitch_family"], how="left")
    empty["battery_adj"] = empty["battery_adj"].fillna(0.0)
    s_off_b = empty.groupby("season", observed=True)["battery_adj"].mean().rename("s_off_b").reset_index()
    empty = empty.merge(s_off_b, on="season", how="left")
    empty["r_battery"] = empty["r_catcher"] - (empty["battery_adj"] - empty["s_off_b"].fillna(0.0))

    global_var = float(np.var(empty["r_battery"], ddof=0))
    c_sd = empty.groupby("catcher_id", observed=True)["r_battery"].agg(n="count", c_var=lambda s: float(np.var(s, ddof=0))).reset_index()
    c_sd["catcher_empty_sd"] = np.sqrt((c_sd["n"] * c_sd["c_var"] + m_sd * global_var) / (c_sd["n"] + m_sd)).clip(lower=min_sd_floor)
    return {
        "global_mean": global_mean, "month_adj": month_adj_df,
        "sit": sit, "sit_spf": sit_spf, "sit_s": sit_s,
        "c_stats": c_stats[["catcher_id", "pitch_family", "count_state", "catcher_adj"]], "s_off_c": s_off_c,
        "bat": bat[["pitcher_id", "catcher_id", "pitch_family", "battery_adj"]], "s_off_b": s_off_b,
        "c_sd": c_sd[["catcher_id", "catcher_empty_sd"]], "global_sd": float(max(min_sd_floor, np.sqrt(global_var))), "min_sd_floor": min_sd_floor,
    }


def apply_empty_hierarchy(target_df: pd.DataFrame, art: dict) -> pd.DataFrame:
    out = target_df.drop(columns=[c for c in HIERARCHY_COLS if c in target_df.columns]).copy()
    out["_month"] = _extract_month(out)
    out = (
        out.merge(art["month_adj"], on="_month", how="left")
           .merge(art["sit"], on=["season", "pitch_family", "count_state"], how="left")
           .merge(art["sit_spf"], on=["season", "pitch_family"], how="left")
           .merge(art["sit_s"], on=["season"], how="left")
           .merge(art["c_stats"], on=["catcher_id", "pitch_family", "count_state"], how="left")
           .merge(art["s_off_c"], on="season", how="left")
           .merge(art["bat"], on=["pitcher_id", "catcher_id", "pitch_family"], how="left")
           .merge(art["s_off_b"], on="season", how="left")
           .merge(art["c_sd"], on="catcher_id", how="left")
    )
    out["expected_sit_velo_fps"] = (
        out["exp_sit_cell"].fillna(out["exp_sit_spf"]).fillna(out["exp_sit_s"]).fillna(art["global_mean"])
        + out["month_adj"].fillna(0.0)
    )
    out["expected_catcher_velo_fps"] = out["expected_sit_velo_fps"] + (out["catcher_adj"].fillna(0.0) - out["s_off_c"].fillna(0.0))
    out["expected_battery_velo_fps"] = out["expected_catcher_velo_fps"] + (out["battery_adj"].fillna(0.0) - out["s_off_b"].fillna(0.0))
    out["sit_residual_fps"] = out["glove_velo_fps"] - out["expected_sit_velo_fps"]
    out["catcher_residual_fps"] = out["glove_velo_fps"] - out["expected_catcher_velo_fps"]
    out["battery_residual_fps"] = out["glove_velo_fps"] - out["expected_battery_velo_fps"]
    out["catcher_empty_sd"] = out["catcher_empty_sd"].fillna(art["global_sd"]).clip(lower=art["min_sd_floor"])
    out["z_battery_resid"] = out["battery_residual_fps"] / out["catcher_empty_sd"]
    return out.drop(columns=["_month", "month_adj", "exp_sit_cell", "exp_sit_spf", "exp_sit_s", "catcher_adj", "s_off_c", "battery_adj", "s_off_b"])


development = df_cohort[df_cohort.split.eq("dev")]
oof_parts = []
for fold in sorted(development.outer_fold.unique()):
    train = development[development.outer_fold.ne(fold)]
    validation = development[development.outer_fold.eq(fold)]
    oof_parts.append(apply_empty_hierarchy(validation, fit_empty_hierarchy(train)))
oof_parts.append(apply_empty_hierarchy(df_cohort[df_cohort.split.ne("dev")], fit_empty_hierarchy(development)))
df_cohort = pd.concat(oof_parts, ignore_index=True).sort_values(["game_pk", "pitch_id"]).reset_index(drop=True)
del oof_parts
_ = gc.collect()
print(df_cohort[df_cohort.regime.eq("bases_empty")].groupby(["split", "season"])[["sit_residual_fps", "catcher_residual_fps", "battery_residual_fps"]].mean())

cp_all = pl.concat([
    pl.read_csv(hf_hub_download("tomdoyo/open-command", f"{yr}/camera_poses.csv.gz", repo_type="dataset"), columns=["play_id", "game_pk", "park", "Cx", "Cz", "f_px", "reproj_px"])
    for yr in (2024, 2025, 2026)
]).unique(subset=["play_id"])


def _anova_vc_clustered(pl_df: pl.DataFrame, group_cols: List[str], val_col: str) -> dict:
    """Nested (group, game_pk) ANOVA variance components with Kish game-clustering design effect."""
    gm = pl_df.group_by(group_cols + ["game_pk"]).agg([
        pl.len().alias("n_ij"),
        pl.col(val_col).sum().alias("s_ij"),
        (pl.col(val_col) ** 2).sum().alias("ss_ij"),
    ])
    g = gm.group_by(group_cols).agg([
        pl.col("n_ij").sum().alias("n_i"),
        pl.len().alias("g_i"),
        pl.col("s_ij").sum().alias("s_i"),
        pl.col("ss_ij").sum().alias("ss_i"),
        (pl.col("n_ij") ** 2).sum().alias("sum_nij2"),
        ((pl.col("s_ij") ** 2) / pl.col("n_ij")).sum().alias("sum_sij2_over_nij"),
    ])
    n_tot = int(g["n_i"].sum())
    g_tot = int(g["g_i"].sum())
    k = len(g)

    n_i = g["n_i"].to_numpy().astype(np.float64)
    s_i = g["s_i"].to_numpy().astype(np.float64)
    ss_i = g["ss_i"].to_numpy().astype(np.float64)
    sum_nij2 = g["sum_nij2"].to_numpy().astype(np.float64)
    sum_sij2_over_nij = g["sum_sij2_over_nij"].to_numpy().astype(np.float64)

    ss_pitch = float((ss_i - sum_sij2_over_nij).sum())
    sigma2_pitch = max(1e-8, ss_pitch / max(1, n_tot - g_tot))

    ss_game = float((sum_sij2_over_nij - (s_i ** 2) / n_i).sum())
    ms_game = ss_game / max(1, g_tot - k)
    c_1 = (n_tot - float((sum_nij2 / n_i).sum())) / max(1, g_tot - k)
    sigma2_game = max(0.0, (ms_game - sigma2_pitch) / max(1e-8, c_1))

    sigma2_w = sigma2_pitch + sigma2_game
    rho_game = sigma2_game / sigma2_w
    m_game_bar = float(sum_nij2.sum()) / n_tot
    deff = 1.0 + (m_game_bar - 1.0) * rho_game

    ybar = float(s_i.sum()) / n_tot
    ybar_i = s_i / n_i
    ms_b = float((n_i * ((ybar_i - ybar) ** 2)).sum()) / max(1, k - 1)
    n_0 = (n_tot - float((n_i ** 2).sum()) / n_tot) / max(1, k - 1)
    c_2 = (float((sum_nij2 / n_i).sum()) - float(sum_nij2.sum()) / n_tot) / max(1, k - 1)
    s2_b = max(1e-4, (ms_b - sigma2_pitch - sigma2_game * c_2) / max(1e-8, n_0))

    m_hat_naive = float(sigma2_w / s2_b)
    m_hat = float(m_hat_naive * deff)
    return {
        "N": n_tot,
        "k": k,
        "G": g_tot,
        "sigma2_w": sigma2_w,
        "sigma2_b": s2_b,
        "rho_game": float(rho_game),
        "deff": float(deff),
        "m_hat_naive": m_hat_naive,
        "m_hat": m_hat,
    }


def _add_loo_mean(frame: pl.DataFrame, keys: List[str], val_col: str, pfx: str) -> pl.DataFrame:
    src = frame.filter(pl.col("is_empty") & (pl.col("split") == "dev"))
    tot = src.group_by(keys).agg([pl.len().alias("_tn"), pl.col(val_col).sum().alias("_ts")])
    gm = src.group_by(keys + ["game_pk"]).agg([pl.len().alias("_gn"), pl.col(val_col).sum().alias("_gs")])
    return (
        frame.join(tot, on=keys, how="left").join(gm, on=keys + ["game_pk"], how="left")
        .with_columns([(pl.col("_tn").fill_null(0) - pl.col("_gn").fill_null(0)).alias(f"{pfx}_n"), (pl.col("_ts").fill_null(0.0) - pl.col("_gs").fill_null(0.0)).alias(f"{pfx}_sum")])
        .with_columns(pl.when(pl.col(f"{pfx}_n") > 0).then(pl.col(f"{pfx}_sum") / pl.col(f"{pfx}_n")).otherwise(None).alias(f"{pfx}_mean"))
        .drop(["_tn", "_ts", "_gn", "_gs"])
    )


def _apply_tier1_loo(frame: pl.DataFrame, global_mean: float) -> pl.DataFrame:
    # Intra-season LOO month curve after removing (pitch_family, count_state) mix
    out = _add_loo_mean(frame, ["pitch_family", "count_state"], "glove_velo_fps", "_t1_fc")
    out = out.with_columns(
        (pl.col("glove_velo_fps") - pl.col("_t1_fc_mean").fill_null(global_mean)).alias("_r_mix")
    )
    out = _add_loo_mean(out, ["season"], "_r_mix", "_t1_s_rmix")
    out = out.with_columns(
        (pl.col("_r_mix") - pl.col("_t1_s_rmix_mean").fill_null(0.0)).alias("_r_mix_ws")
    )
    out = _add_loo_mean(out, ["month"], "_r_mix_ws", "_t1_m")
    out = out.with_columns(
        pl.when(pl.col("_t1_m_n") > 0)
          .then(pl.col("_t1_m_mean") * (pl.col("_t1_m_n") / (pl.col("_t1_m_n") + CFG.m_prior_month)))
          .otherwise(0.0)
          .alias("_month_adj_full")
    )
    out = out.with_columns((pl.col("glove_velo_fps") - pl.col("_month_adj_full")).alias("_velo_deseason"))

    out = _add_loo_mean(out, ["season", "park", "pitch_family", "count_state"], "_velo_deseason", "t1_spc")
    out = _add_loo_mean(out, ["season", "pitch_family", "count_state"], "_velo_deseason", "t1_sc")
    out = _add_loo_mean(out, ["season", "pitch_family"], "_velo_deseason", "t1_spf")
    out = _add_loo_mean(out, ["season"], "_velo_deseason", "t1_s")
    out = out.with_columns(
        (
            pl.coalesce(["t1_spc_mean", "t1_sc_mean", "t1_spf_mean", "t1_s_mean", pl.lit(global_mean)])
            + pl.col("_month_adj_full")
        ).alias("expected_sit_velo_fps_full")
    )
    out = out.with_columns((pl.col("glove_velo_fps") - pl.col("expected_sit_velo_fps_full")).alias("sit_residual_fps_full"))
    drop_cols = (
        [f"{p}_{s}" for p in ["_t1_fc", "_t1_s_rmix", "_t1_m", "t1_spc", "t1_sc", "t1_spf", "t1_s"] for s in ["n", "sum", "mean"]]
        + ["_r_mix", "_r_mix_ws", "_month_adj_full", "_velo_deseason"]
    )
    return out.drop(drop_cols)


late_games = df_pl.filter(pl.col("game_date") >= cutoff)["game_pk"].unique().to_list()
full_df_pl = (
    df_pl.filter(pl.col("movement_eligible"))
    .select(["pitch_id", "game_pk", "game_date", "season", "catcher_id", "pitcher_id", "pitch_family", "count_state", "regime", "runner_on_2nd", "glove_velo_fps"])
    .join(cp_all.select(["play_id", "park"]), left_on="pitch_id", right_on="play_id", how="left")
    .with_columns([
        pl.col("game_date").str.slice(5, 2).cast(pl.Int32).alias("month"),
        pl.col("park").fill_null("UNKNOWN"),
        pl.when(pl.col("game_pk").is_in(sorted(spatial_ids)) | pl.col("game_pk").is_in(late_games)).then(pl.lit("holdout")).otherwise(pl.lit("dev")).alias("split"),
        (pl.col("regime") == "bases_empty").alias("is_empty"),
    ])
    .drop("game_date")
)


def score_from_training_games(training, scoring):
    assert set(training["game_pk"].unique()).isdisjoint(scoring["game_pk"].unique())
    f_pl = pl.concat([training.with_columns(pl.lit("dev").alias("split")),
                      scoring.with_columns(pl.lit("score").alias("split"))])
    dev_empty_pl = f_pl.filter((pl.col("split") == "dev") & pl.col("is_empty"))
    gmean_full = float(dev_empty_pl["glove_velo_fps"].mean())
    dev_empty_pl = _apply_tier1_loo(dev_empty_pl, gmean_full)
    vc_catcher = _anova_vc_clustered(dev_empty_pl, ["catcher_id", "pitch_family", "count_state"], "sit_residual_fps_full")
    m_hat_catcher = vc_catcher["m_hat"]

    dev_empty_pl = _add_loo_mean(dev_empty_pl, ["catcher_id", "pitch_family", "count_state"], "sit_residual_fps_full", "t2_c").with_columns(
        pl.when(pl.col("t2_c_n") > 0).then(pl.col("t2_c_mean") * (pl.col("t2_c_n") / (pl.col("t2_c_n") + m_hat_catcher))).otherwise(0.0).alias("c_adj")
    )
    s_off_c_dev = dev_empty_pl.group_by("season").agg(pl.col("c_adj").mean().alias("so"))
    dev_empty_pl = dev_empty_pl.join(s_off_c_dev, on="season", how="left").with_columns((pl.col("sit_residual_fps_full") - (pl.col("c_adj") - pl.col("so").fill_null(0.0))).alias("catcher_residual_fps_full"))
    vc_battery = _anova_vc_clustered(dev_empty_pl, ["pitcher_id", "catcher_id", "pitch_family"], "catcher_residual_fps_full")
    m_hat_battery = vc_battery["m_hat"]
    del dev_empty_pl

    f_pl = _apply_tier1_loo(f_pl, gmean_full)
    f_pl = _add_loo_mean(f_pl, ["catcher_id", "pitch_family", "count_state"], "sit_residual_fps_full", "t2_c").with_columns(
        pl.when(pl.col("t2_c_n") > 0).then(pl.col("t2_c_mean") * (pl.col("t2_c_n") / (pl.col("t2_c_n") + m_hat_catcher))).otherwise(0.0).alias("c_adj")
    )
    full_c_off = f_pl.filter((pl.col("split") == "dev") & pl.col("is_empty")).group_by("season").agg(pl.col("c_adj").mean().alias("so"))
    f_pl = (
        f_pl.join(full_c_off, on="season", how="left")
        .with_columns((pl.col("c_adj") - pl.col("so").fill_null(0.0)).alias("catcher_vs_sit_shift_full"))
        .with_columns([
            (pl.col("expected_sit_velo_fps_full") + pl.col("catcher_vs_sit_shift_full")).alias("expected_catcher_velo_fps_full"),
            (pl.col("sit_residual_fps_full") - pl.col("catcher_vs_sit_shift_full")).alias("catcher_residual_fps_full"),
        ])
        .drop(["t2_c_n", "t2_c_sum", "t2_c_mean", "c_adj", "so"])
    )

    f_pl = _add_loo_mean(f_pl, ["pitcher_id", "catcher_id", "pitch_family"], "catcher_residual_fps_full", "t3_b").with_columns(
        pl.when(pl.col("t3_b_n") > 0).then(pl.col("t3_b_mean") * (pl.col("t3_b_n") / (pl.col("t3_b_n") + m_hat_battery))).otherwise(0.0).alias("b_adj")
    )
    full_b_off = f_pl.filter((pl.col("split") == "dev") & pl.col("is_empty")).group_by("season").agg(pl.col("b_adj").mean().alias("so"))
    f_pl = (
        f_pl.join(full_b_off, on="season", how="left")
        .with_columns((pl.col("b_adj") - pl.col("so").fill_null(0.0)).alias("battery_vs_catcher_shift_full"))
        .with_columns([
            (pl.col("expected_catcher_velo_fps_full") + pl.col("battery_vs_catcher_shift_full")).alias("expected_battery_velo_fps_full"),
            (pl.col("catcher_residual_fps_full") - pl.col("battery_vs_catcher_shift_full")).alias("battery_residual_fps_full"),
        ])
        .drop(["t3_b_n", "t3_b_sum", "t3_b_mean", "b_adj", "so"])
    )

    dev_emp_var = float(f_pl.filter((pl.col("split") == "dev") & pl.col("is_empty")).select((pl.col("battery_residual_fps_full") ** 2).mean()).item())
    src_e = f_pl.filter(pl.col("is_empty") & (pl.col("split") == "dev"))
    c_tot = src_e.group_by("catcher_id").agg([pl.len().alias("_ctn"), pl.col("battery_residual_fps_full").sum().alias("_cts"), (pl.col("battery_residual_fps_full") ** 2).sum().alias("_ctss")])
    c_gm = src_e.group_by(["catcher_id", "game_pk"]).agg([pl.len().alias("_cgn"), pl.col("battery_residual_fps_full").sum().alias("_cgs"), (pl.col("battery_residual_fps_full") ** 2).sum().alias("_cgss")])
    f_pl = (
        f_pl.join(c_tot, on="catcher_id", how="left").join(c_gm, on=["catcher_id", "game_pk"], how="left")
        .with_columns([
            (pl.col("_ctn").fill_null(0) - pl.col("_cgn").fill_null(0)).alias("sn"),
            (pl.col("_cts").fill_null(0.0) - pl.col("_cgs").fill_null(0.0)).alias("ss"),
            (pl.col("_ctss").fill_null(0.0) - pl.col("_cgss").fill_null(0.0)).alias("sss"),
        ])
        .with_columns(pl.when(pl.col("sn") > 0).then(((pl.col("sss") - (pl.col("ss") ** 2) / pl.col("sn")).clip(lower_bound=0.0)) / pl.col("sn")).otherwise(dev_emp_var).alias("svar"))
        .with_columns((((pl.col("sn") * pl.col("svar") + CFG.m_prior_sd * dev_emp_var) / (pl.col("sn") + CFG.m_prior_sd)).sqrt().clip(lower_bound=CFG.min_sd_floor)).alias("catcher_empty_sd_full"))
        .with_columns((pl.col("battery_residual_fps_full") / pl.col("catcher_empty_sd_full")).alias("z_battery_resid_full"))
        .drop(["_ctn", "_cts", "_ctss", "_cgn", "_cgs", "_cgss", "sn", "ss", "sss", "svar"])
    )

    return f_pl.filter(pl.col("split") == "score"), vc_catcher, vc_battery


base = full_df_pl
dev_full = base.filter(pl.col("split") == "dev")
reserved_full = base.filter(pl.col("split") != "dev")
fold_map = development[["game_pk", "outer_fold"]].drop_duplicates()
folds = sorted(fold_map.outer_fold.unique())
game_fold = dict(zip(fold_map.game_pk, fold_map.outer_fold))
for game in dev_full["game_pk"].unique():
    game_fold.setdefault(game, folds[int(game) % len(folds)])
parts = []
for fold in folds:
    ids = [game for game, assigned in game_fold.items() if assigned == fold]
    held = pl.col("game_pk").is_in(ids)
    scored, _, _ = score_from_training_games(dev_full.filter(~held), dev_full.filter(held))
    parts.append(scored.with_columns(pl.lit("dev").alias("split")))
reserved_scores, vc_catcher, vc_battery = score_from_training_games(dev_full, reserved_full)
parts.append(reserved_scores.with_columns(pl.lit("holdout").alias("split")))
full_df_pl = pl.concat(parts).drop("month")
assert full_df_pl.height == base.height == full_df_pl["pitch_id"].n_unique()
del parts, base, dev_full, reserved_full, reserved_scores, scored
_ = gc.collect()

full_df_pl.write_parquet(OUTPUT_DIR / "full_178m_scored.parquet")

merge_cols_3 = [
    "pitch_id", "park", "expected_sit_velo_fps_full", "expected_catcher_velo_fps_full", "expected_battery_velo_fps_full",
    "sit_residual_fps_full", "catcher_residual_fps_full", "battery_residual_fps_full",
    "catcher_empty_sd_full", "z_battery_resid_full", "catcher_vs_sit_shift_full", "battery_vs_catcher_shift_full",
]
df_cohort = df_cohort.merge(full_df_pl.select(merge_cols_3).to_pandas(), on="pitch_id", how="left", validate="one_to_one")

# Speed archetypes: KMeans(4) fit strictly on dev
dev_mask = df_cohort["split"] == "dev"
km_arch = KMeans(n_clusters=4, random_state=CFG.seed, n_init=10)
km_labels_dev = km_arch.fit_predict(df_cohort.loc[dev_mask, ["glove_velo_fps"]])
order_arch = np.argsort(km_arch.cluster_centers_.ravel())
arch_map = {int(old): new for new, old in enumerate(order_arch)}
df_cohort["speed_archetype"] = -1
df_cohort.loc[dev_mask, "speed_archetype"] = [arch_map[int(v)] for v in km_labels_dev]
df_cohort.loc[~dev_mask, "speed_archetype"] = [arch_map[int(v)] for v in km_arch.predict(df_cohort.loc[~dev_mask, ["glove_velo_fps"]])]

ho_empty = df_cohort[(df_cohort["split"] == "holdout") & (df_cohort["regime"] == "bases_empty")]
rmse_cmp = pd.DataFrame([
    {
        "Residual Tier": tier_lbl,
        "Stage-1 Full-Dev Heuristic (25,15) RMSE": float(np.sqrt((ho_empty[c1] ** 2).mean())),
        "Stage-3 game-cross-fitted VC (Park + Clustered m) RMSE": float(np.sqrt((ho_empty[c3] ** 2).mean())),
    }
    for tier_lbl, c1, c3 in [
        ("Tier 1 Situational", "sit_residual_fps", "sit_residual_fps_full"),
        ("Tier 2 Catcher EB", "catcher_residual_fps", "catcher_residual_fps_full"),
        ("Tier 3 Battery EB", "battery_residual_fps", "battery_residual_fps_full"),
    ]
])
rmse_cmp["RMSE Reduction"] = rmse_cmp.iloc[:, 1] - rmse_cmp.iloc[:, 2]
assert np.isfinite(rmse_cmp.iloc[:, 1:].to_numpy()).all()

vc_summary = pd.DataFrame([
    {
        "Tier": "Catcher (catcher_id, pitch_family, count_state)",
        "dev_empty_N": vc_catcher["N"],
        "Groups_k": vc_catcher["k"],
        "sigma2_w": vc_catcher["sigma2_w"],
        "sigma2_between": vc_catcher["sigma2_b"],
        "rho_game": vc_catcher["rho_game"],
        "DEFF": vc_catcher["deff"],
        "Naive m": vc_catcher["m_hat_naive"],
        "Clustered m_hat": vc_catcher["m_hat"],
        "Legacy m": CFG.m_prior_catcher,
    },
    {
        "Tier": "Battery (pitcher_id, catcher_id, pitch_family)",
        "dev_empty_N": vc_battery["N"],
        "Groups_k": vc_battery["k"],
        "sigma2_w": vc_battery["sigma2_w"],
        "sigma2_between": vc_battery["sigma2_b"],
        "rho_game": vc_battery["rho_game"],
        "DEFF": vc_battery["deff"],
        "Naive m": vc_battery["m_hat_naive"],
        "Clustered m_hat": vc_battery["m_hat"],
        "Legacy m": CFG.m_prior_battery,
    },
])
print("\n=== Game-Clustered Empirical ANOVA Variance-Component Priors (dev bases_empty) ===")
print(vc_summary.round(4).to_string(index=False))
print("=== Holdout bases_empty RMSE: Stage-1 Heuristic (25,15) vs Stage-3 game-cross-fitted VC ===")
print(rmse_cmp.round(5).to_string(index=False))

regime_summary = (
    df_cohort.groupby("regime")
    .agg(
        pitches=("pitch_id", "count"),
        games=("game_pk", "nunique"),
        mean_velo_fps=("glove_velo_fps", "mean"),
        p90_velo_fps=("glove_velo_fps", lambda s: np.quantile(s, 0.90)),
        mean_catcher_residual_fps=("catcher_residual_fps_full", "mean"),
        mean_battery_residual_fps=("battery_residual_fps_full", "mean"),
        arch3_rate=("speed_archetype", lambda s: (s == 3).mean()),
    )
    .reindex(REGIME_ORDER).reset_index()
)
r1_rate = float(regime_summary.loc[regime_summary["regime"] == "runners_1b_3b", "arch3_rate"].iloc[0])
regime_summary["arch3_lift_vs_1b3b"] = regime_summary["arch3_rate"] / r1_rate
print("\n=== 3-Regime Glove Movement Progression ===")
print(regime_summary.round(4).to_string(index=False))

is_arch3 = (df_cohort["speed_archetype"] == 3).astype(int)
is_emp = (df_cohort["regime"] == "bases_empty").astype(int)
is_1b3b = (df_cohort["regime"] == "runners_1b_3b").astype(int)
is_r2 = (df_cohort["runner_on_2nd"] == 1).astype(int)
c3_tmp = pd.DataFrame({
    "catcher_id": df_cohort["catcher_id"],
    "total_pitches": 1,
    "empty_pitches": is_emp,
    "r1b3b_pitches": is_1b3b,
    "r2_pitches": is_r2,
    "arch3_total": is_arch3,
    "arch3_empty": is_arch3 * is_emp,
    "arch3_1b3b": is_arch3 * is_1b3b,
    "arch3_r2": is_arch3 * is_r2,
})
c3_summary = c3_tmp.groupby("catcher_id", as_index=False).sum()
c3_summary["kmeans_speed_archetype_3_total_rate"] = c3_summary["arch3_total"] / c3_summary["total_pitches"]
c3_summary["kmeans_speed_archetype_3_empty_rate"] = c3_summary["arch3_empty"] / c3_summary["empty_pitches"].replace(0, np.nan)
c3_summary["kmeans_speed_archetype_3_1b3b_rate"] = c3_summary["arch3_1b3b"] / c3_summary["r1b3b_pitches"].replace(0, np.nan)
c3_summary["kmeans_speed_archetype_3_r2_rate"] = c3_summary["arch3_r2"] / c3_summary["r2_pitches"].replace(0, np.nan)
c3_summary = c3_summary.drop(columns=["arch3_total", "arch3_empty", "arch3_1b3b", "arch3_r2"])
del c3_tmp, is_arch3, is_emp, is_1b3b, is_r2

c3_summary["kmeans_speed_archetype_3_lift_r2_vs_empty"] = c3_summary["kmeans_speed_archetype_3_r2_rate"] / c3_summary["kmeans_speed_archetype_3_empty_rate"].replace(0, np.nan)
c3_summary["kmeans_speed_archetype_3_lift_r2_vs_1b3b"] = c3_summary["kmeans_speed_archetype_3_r2_rate"] / c3_summary["kmeans_speed_archetype_3_1b3b_rate"].replace(0, np.nan)
c3_summary.insert(1, "cluster_model", "kmeans_glove_velocity")
c3_summary[c3_summary["total_pitches"] >= 200].sort_values("kmeans_speed_archetype_3_r2_rate", ascending=False).to_csv(OUTPUT_DIR / "catcher_cluster3_rates.csv", index=False)
df_cohort.to_parquet(OUTPUT_DIR / "opendecoy_eval_pitches.parquet", index=False)
print(f"Exported catcher_cluster3_rates.csv ({(c3_summary['total_pitches']>=200).sum()} catchers) & opendecoy_eval_pitches.parquet ({len(df_cohort):,} rows).")


# =============================================================================
# 3. Catcher-Level Paired Hypothesis Tests & Avenue 4.2
# =============================================================================
def eb_stabilize(board: pd.DataFrame) -> pd.DataFrame:
    """DerSimonian-Laird heteroscedastic normal-normal Empirical Bayes stabilization."""
    b = board.copy()
    if b.empty:
        return b
    var = b["sampling_variance"].clip(lower=1e-8).to_numpy()
    eff = b["effect"].to_numpy()
    w = 1.0 / var
    mu = float(np.average(eff, weights=w))
    if len(b) >= 2:
        q = float((w * (eff - mu) ** 2).sum())
        den = float(w.sum() - (w * w).sum() / w.sum())
        tau = max(0.0, (q - (len(b) - 1)) / den) if den > 0 else 0.0
    else:
        tau = 0.0
    rel = tau / (tau + var) if tau > 0 else np.zeros_like(var)
    se = np.sqrt(tau * var / (tau + var)) if tau > 0 else np.sqrt(var)
    b["reliability"], b["eb_effect"], b["eb_se"] = rel, mu + rel * (eff - mu), se
    b["eb_ci_lower"], b["eb_ci_upper"] = b["eb_effect"] - 1.96 * se, b["eb_effect"] + 1.96 * se
    b["prior_mean"], b["between_variance"] = mu, tau
    return b


def compute_catcher_contrasts(
    d: pd.DataFrame,
    resid_col: str = "catcher_residual_fps_full",
    bootstraps: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    min_ctrl = {"bases_empty": 50, "runners_1b_3b": 30}
    for cid, g in d.groupby("catcher_id"):
        r = g[g["regime"] == "runner_on_2nd"]
        if len(r) < 25 or r["game_pk"].nunique() < 3:
            continue
        for ctrl in ["bases_empty", "runners_1b_3b"]:
            e = g[g["regime"] == ctrl]
            if len(e) < min_ctrl[ctrl] or e["game_pk"].nunique() < 3:
                continue
            pair = g[g["regime"].isin(["runner_on_2nd", ctrl])]
            target_cols = pd.MultiIndex.from_product([["sum", "count"], ["runner_on_2nd", ctrl]])
            unstacked: pd.DataFrame = (
                pair.groupby(["game_pk", "regime"])[resid_col]
                .agg(["sum", "count"])
                .unstack(fill_value=0)
            )
            sums = unstacked.reindex(columns=target_cols, fill_value=0)
            a = sums.to_numpy()
            means = []
            for _ in range(bootstraps):
                tot = a[rng.integers(0, len(a), len(a))].sum(axis=0)
                if tot[2] > 0 and tot[3] > 0:
                    means.append(tot[0] / tot[2] - tot[1] / tot[3])
            if len(means) < max(30, bootstraps // 2):
                continue
            rows.append({
                "catcher_id": int(cid),
                "control": ctrl,
                "r2_pitches": len(r),
                "control_pitches": len(e),
                "games": len(a),
                "effect": float(r[resid_col].mean() - e[resid_col].mean()),
                "sampling_variance": float(np.var(means, ddof=1)),
                "boot_ci_lower": float(np.quantile(means, 0.025)),
                "boot_ci_upper": float(np.quantile(means, 0.975)),
            })
    raw = pd.DataFrame(rows)
    return raw if raw.empty else pd.concat([eb_stabilize(sub) for _, sub in raw.groupby("control")], ignore_index=True)


eb_contrasts = compute_catcher_contrasts(df_cohort, "catcher_residual_fps_full", CFG.bootstraps, CFG.seed)
rng_perm = np.random.default_rng(CFG.seed)
print("=== Catcher-Level Paired Hypothesis Tests (Game-Clustered Contrasts) ===")
for ctrl, label in [("bases_empty", "R2 vs Bases Empty"), ("runners_1b_3b", "R2 vs Runners on 1B/3B Only (occupancy contrast)")]:
    sub = eb_contrasts[eb_contrasts["control"] == ctrl]
    diffs = sub["effect"].to_numpy()
    _, w_p = stats.wilcoxon(diffs)
    signs = rng_perm.choice([-1, 1], size=(10_000, len(diffs)))
    perm_p = float((1 + np.count_nonzero(np.abs((signs * diffs).mean(axis=1)) >= np.abs(diffs.mean()))) / (len(signs) + 1))
    print(f"{label:48s} | Catchers: {len(sub):3d} | Mean Delta: {diffs.mean():+.3f} ft/s | Positive: {(diffs > 0).mean():.1%} | Wilcoxon p={w_p:.3e} | Perm p={perm_p:.4f}")

top_sign = (
    eb_contrasts[eb_contrasts["control"] == "runners_1b_3b"].sort_values("eb_effect", ascending=False)
    .merge(eb_contrasts[eb_contrasts["control"] == "bases_empty"][["catcher_id", "eb_effect", "effect"]].rename(columns={"eb_effect": "eb_vs_empty", "effect": "raw_vs_empty"}), on="catcher_id", how="left")
)

sub20 = df_cohort[df_cohort["n_prior_count"].fillna(0) >= CFG.min_entropy_prior_n].copy()
sub20["entropy_tier"] = pd.qcut(sub20["count_entropy_bits"], q=4, labels=["Q1 Predictable", "Q2 Low-Mix", "Q3 Moderate-Mix", "Q4 High-Mix"])
ent_tbl = sub20.groupby(["entropy_tier", "regime"], observed=True)["battery_residual_fps_full"].mean().unstack("regime")
ent_tbl["sign_threat_r2_minus_1b3b"] = ent_tbl["runner_on_2nd"] - ent_tbl["runners_1b_3b"]
ent_tbl["mean_entropy_bits"] = sub20.groupby("entropy_tier", observed=True)["count_entropy_bits"].mean()
ent_tbl["mean_effective_pitches"] = sub20.groupby("entropy_tier", observed=True)["effective_pitches"].mean()
ent_tbl["n_pitches"] = sub20.groupby("entropy_tier", observed=True)["pitch_id"].count()
ent_tbl = ent_tbl.reset_index()

sub20["is_r2"] = (sub20["regime"] == "runner_on_2nd").astype(int)
sub20["is_1b3b"] = (sub20["regime"] == "runners_1b_3b").astype(int)
ols_ent = smf.ols("battery_residual_fps_full ~ is_r2 * count_entropy_bits + is_1b3b * count_entropy_bits", data=sub20).fit(cov_type="cluster", cov_kwds={"groups": sub20["game_pk"]})
wt_ent = ols_ent.t_test("is_r2:count_entropy_bits - is_1b3b:count_entropy_bits = 0")
print(
    f"\n=== Avenue 4.2: Pre-Game Shannon Entropy (n_prior >= 20, n={len(sub20):,}) ===\n"
    f"Game-Clustered Interaction (R2 - 1B/3B) x Entropy: {float(np.asarray(wt_ent.effect).item()):+.4f} ft/s/bit "
    f"(SE={float(np.asarray(wt_ent.sd).item()):.4f}, p={float(np.asarray(wt_ent.pvalue).item()):.3e})"
)
del sub20
_ = gc.collect()

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
axes[0].bar(["Bases Empty\n(Receiving)", "1B/3B Only\n(Throw Threat)", "Runner on 2B\n(Sign + Throw)"], regime_summary["mean_catcher_residual_fps"], color=["#7ea8d8", "#f0a45d", "#d35e60"], edgecolor="black")
axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
axes[0].set_ylabel("Mean LOO Catcher Residual (ft/s)")
axes[0].set_title("1.78M LOO Residual Escalation by Regime", fontweight="bold")
for i, v in enumerate(regime_summary["mean_catcher_residual_fps"]):
    axes[0].text(i, v + (0.015 if v >= 0 else -0.03), f"{v:+.3f}", ha="center", fontweight="bold")

from opendecoy.catchers import format_catcher_name

t10 = top_sign.head(10).sort_values("eb_effect", ascending=True)
xerr = np.vstack([np.maximum(0.0, t10["effect"] - t10["boot_ci_lower"]), np.maximum(0.0, t10["boot_ci_upper"] - t10["effect"])])
axes[1].barh([format_catcher_name(c) for c in t10["catcher_id"]], t10["effect"], xerr=xerr, capsize=4, color="#d35e60", edgecolor="black", alpha=0.85)
axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
axes[1].set_xlabel("Raw shift: R2 vs 1B/3B Only (ft/s)")
axes[1].set_title("Top 10 Catchers (95% Game-Boot CI)", fontweight="bold")

axes[2].plot(ent_tbl["mean_entropy_bits"], ent_tbl["runner_on_2nd"], marker="^", linewidth=2.5, color="#d35e60", label="Runner on 2B")
axes[2].plot(ent_tbl["mean_entropy_bits"], ent_tbl["runners_1b_3b"], marker="s", linewidth=2.0, color="#f0a45d", label="1B/3B Only")
axes[2].plot(ent_tbl["mean_entropy_bits"], ent_tbl["sign_threat_r2_minus_1b3b"], marker="o", linewidth=2.5, linestyle="--", color="#2c5985", label="Sign Threat (R2 - 1B/3B)")
axes[2].set_xlabel("Pitcher Count Shannon Entropy (bits)")
axes[2].set_ylabel("Mean Battery Residual (ft/s)")
axes[2].set_title("Movement by historical count entropy", fontweight="bold")
axes[2].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "01_regime_contrasts_and_entropy.png", bbox_inches="tight")
plt.close(fig)


# =============================================================================
# 4. Occupancy Enrichment & Unsupervised Velocity Benchmarks
# =============================================================================
UNSUP_FEATURES = list(CFG.unsup_features)
dev_df = df_cohort[df_cohort["split"] == "dev"].copy()
holdout_df = df_cohort[df_cohort["split"] == "holdout"].copy()
spatial_df = df_cohort[df_cohort["split"] == "spatial"].copy()
dev_empty = dev_df[dev_df["regime"] == "bases_empty"].copy()

col_sets = {
    "Old Linear Degenerate": ["glove_velo_fps", "battery_residual_fps_full"],
    "Collinear Residual Pair": ["battery_residual_fps_full", "z_battery_resid_full"],
    "Selected Orthogonal Set": UNSUP_FEATURES,
}
col_rows = []
for lbl, cols in col_sets.items():
    X_raw = dev_df[cols].to_numpy()
    cond_n = float(np.linalg.cond(StandardScaler().fit_transform(X_raw)))
    X_v = sm.add_constant(X_raw)
    vifs = [float(variance_inflation_factor(X_v, i + 1)) for i in range(len(cols))]
    col_rows.append({"Feature Set": lbl, "Max VIF": max(vifs), "VIFs": ", ".join(f"{c}={v:.2f}" for c, v in zip(cols, vifs)), "Condition Number": cond_n})
print("=== Kinematic Feature Collinearity & Condition Number Audit (dev) ===")
print(pd.DataFrame(col_rows).round(2).to_string(index=False))


def orient_directional_score(raw_anom: np.ndarray, bat_res: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw_anom, dtype=float)
    rmin = float(raw.min())
    return np.where(np.asarray(bat_res, dtype=float) > 0.0, raw - rmin + 1.0, -(raw - rmin))


def fit_score_unsup_ablation(X_tr: np.ndarray, X_ho: np.ndarray, ho_res: np.ndarray, run_grid: bool = False) -> dict:
    best_k, best_cov, gmm_grid_df, min_sp, min_ol = 8, "full", pd.DataFrame(), np.nan, np.nan
    rng_g = np.random.default_rng(CFG.seed)
    if run_grid:
        X_grid = X_tr[rng_g.choice(len(X_tr), size=min(50_000, len(X_tr)), replace=False)]
        grows = []
        for nc in CFG.gmm_grid_components:
            for ct in ["full", "diag"]:
                gm = GaussianMixture(n_components=nc, covariance_type=ct, n_init=3, reg_covar=1e-5, random_state=CFG.seed).fit(X_grid)
                grows.append({"n_components": nc, "covariance_type": ct, "bic": float(gm.bic(X_grid)), "aic": float(gm.aic(X_grid)), "converged": bool(gm.converged_)})
        gmm_grid_df = pd.DataFrame(grows).sort_values("bic").reset_index(drop=True)
        best_k, best_cov = int(gmm_grid_df.loc[0, "n_components"]), str(gmm_grid_df.loc[0, "covariance_type"])
        ssc = [-GaussianMixture(n_components=best_k, covariance_type=best_cov, n_init=3, reg_covar=1e-5, random_state=s).fit(X_grid).score_samples(X_ho) for s in CFG.gmm_stability_seeds]
        min_sp = min(float(stats.spearmanr(ssc[i], ssc[j]).statistic) for i in range(len(ssc)) for j in range(i + 1, len(ssc)))
        min_ol = min(len(set(np.argsort(-ssc[i])[:100]) & set(np.argsort(-ssc[j])[:100])) for i in range(len(ssc)) for j in range(i + 1, len(ssc)))

    lof_idx = rng_g.choice(len(X_tr), size=min(CFG.lof_max_train, len(X_tr)), replace=False)
    gmm_d = GaussianMixture(n_components=best_k, covariance_type=best_cov, n_init=5, reg_covar=1e-5, random_state=CFG.seed).fit(X_tr)
    iso_d = IsolationForest(n_estimators=200, contamination=0.05, random_state=CFG.seed, n_jobs=1).fit(X_tr)
    lof_d = LocalOutlierFactor(n_neighbors=CFG.lof_k, metric=CFG.lof_metric, novelty=True, algorithm="ball_tree", n_jobs=1).fit(X_tr[lof_idx])
    raw = {"GMM": -gmm_d.score_samples(X_ho), "IsolationForest": -iso_d.decision_function(X_ho), "LOF": -lof_d.score_samples(X_ho)}
    dir_s = {k: orient_directional_score(v, ho_res) for k, v in raw.items()}
    return {"raw": raw, "dir": dir_s, "grid": gmm_grid_df, "best_k": best_k, "best_cov": best_cov, "min_sp": min_sp, "min_ol": min_ol, "lof_train_n": len(lof_idx)}


scaler_u = StandardScaler().fit(dev_empty[UNSUP_FEATURES].to_numpy())
X_dev_raw = scaler_u.transform(dev_empty[UNSUP_FEATURES].to_numpy())
X_ho_raw = scaler_u.transform(holdout_df[UNSUP_FEATURES].to_numpy())
weights_u = np.asarray(CFG.unsup_weights, dtype=float)
X_dev_w = X_dev_raw * weights_u
X_ho_w = X_ho_raw * weights_u

ho_bat_res = holdout_df["battery_residual_fps_full"].to_numpy()
with threadpool_limits(limits=1):
    res_w = fit_score_unsup_ablation(X_dev_w, X_ho_w, ho_bat_res, run_grid=True)

ARCH_FEATS = ["glove_velo_fps", "battery_residual_fps_full"]
sc_arch = StandardScaler().fit(dev_empty[ARCH_FEATS].to_numpy())
gmm_arch = GaussianMixture(n_components=4, covariance_type="full", n_init=5, reg_covar=1e-5, random_state=CFG.seed).fit(sc_arch.transform(dev_empty[ARCH_FEATS].to_numpy()))
raw_arch_dev = gmm_arch.predict(sc_arch.transform(dev_empty[ARCH_FEATS].to_numpy()))
arch_order = pd.Series(dev_empty["battery_residual_fps_full"].to_numpy()).groupby(raw_arch_dev).mean().sort_values()
gmm_map = {int(old): new for new, old in enumerate(arch_order.index)}

dev_df["gmm_cluster"] = [gmm_map[int(v)] for v in gmm_arch.predict(sc_arch.transform(dev_df[ARCH_FEATS].to_numpy()))]
holdout_df["gmm_cluster"] = [gmm_map[int(v)] for v in gmm_arch.predict(sc_arch.transform(holdout_df[ARCH_FEATS].to_numpy()))]
spatial_df["gmm_cluster"] = [gmm_map[int(v)] for v in gmm_arch.predict(sc_arch.transform(spatial_df[ARCH_FEATS].to_numpy()))]

holdout_df["gmm_raw_score"], holdout_df["iso_raw_score"], holdout_df["lof_raw_score"] = res_w["raw"]["GMM"], res_w["raw"]["IsolationForest"], res_w["raw"]["LOF"]
holdout_df["gmm_anomaly_score"], holdout_df["iso_anomaly_score"], holdout_df["lof_anomaly_score"] = res_w["dir"]["GMM"], res_w["dir"]["IsolationForest"], res_w["dir"]["LOF"]

ISO_QUANTILE_BANDS = ["Bottom 50%", "50%-90%", "Top 5%-10%", "Top 1%-5%", "Top 1%"]
iso_band_dtype = pd.CategoricalDtype(categories=ISO_QUANTILE_BANDS, ordered=True)


def stable_score_percentiles(scores):
    return scores.round(10).rank(method="average", pct=True)


holdout_df["iso_quantile_band"] = pd.cut(
    stable_score_percentiles(holdout_df["iso_anomaly_score"]),
    bins=[0.0, 0.50, 0.90, 0.95, 0.99, 1.0],
    labels=ISO_QUANTILE_BANDS,
).astype(iso_band_dtype)

print(f"\n=== GMM Hyperparameter Grid (Best BIC: n_components={res_w['best_k']}, covariance_type='{res_w['best_cov']}') ===")
print(res_w["grid"].head(6).round(1).to_string(index=False))
print(f"GMM Seed Stability: min Spearman={res_w['min_sp']:.4f} | min Top-100 overlap={res_w['min_ol']}% | LOF train_n={res_w['lof_train_n']:,}")

y_r2 = holdout_df["runner_on_2nd"].to_numpy()
base_r2 = float(y_r2.mean())
is_neg = (holdout_df["battery_residual_fps_full"] <= 0.0).to_numpy()

bench_rows = []
for det in ["GMM", "IsolationForest", "LOF"]:
    for mode, sc in [("Raw Two-Tailed", res_w["raw"][det]), ("One-Sided Directional", res_w["dir"][det])]:
        t100 = np.argsort(-sc, kind="stable")[:100]
        r2_100 = float(y_r2[t100].mean())
        bench_rows.append({"Detector": det, "Orientation": mode, "R2 @ Top-100": r2_100, "R2 Lift @ Top-100": r2_100 / base_r2, "neg_frac @ Top-100": float(is_neg[t100].mean()), "ROC-AUC (vs R2)": float(roc_auc_score(y_r2, sc)), "PR-AUC (vs R2)": float(average_precision_score(y_r2, sc))})
bench_df = pd.DataFrame(bench_rows)
for col in ["glove_velo_fps", "battery_residual_fps_full", "z_battery_resid_full"]:
    score = holdout_df[col].to_numpy()
    top = np.argsort(-score, kind="stable")[:100]
    bench_df.loc[len(bench_df)] = [col, "Direct ranking", y_r2[top].mean(), y_r2[top].mean() / base_r2, is_neg[top].mean(), roc_auc_score(y_r2, score), average_precision_score(y_r2, score)]
print(f"=== Holdout Unsupervised Benchmark (n={len(holdout_df):,}, Base R2={base_r2:.2%}, weights={CFG.unsup_weights}) ===")
print(bench_df.round(4).to_string(index=False))

directional_columns = ["gmm_anomaly_score", "iso_anomaly_score", "lof_anomaly_score"]
holdout_df["consensus_rank_pct"] = pd.concat(
    [stable_score_percentiles(holdout_df[col]) for col in directional_columns], axis=1
).mean(axis=1)

# Save scored splits for Scripts 02 and 03
dev_df.to_parquet(OUTPUT_DIR / "dev_scored.parquet", index=False)
holdout_df.to_parquet(OUTPUT_DIR / "holdout_scored.parquet", index=False)
spatial_df.to_parquet(OUTPUT_DIR / "spatial_scored.parquet", index=False)
print("Saved dev_scored.parquet, holdout_scored.parquet, and spatial_scored.parquet.")