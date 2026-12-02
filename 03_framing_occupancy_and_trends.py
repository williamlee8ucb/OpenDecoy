#!/usr/bin/env python3
"""
03_framing_occupancy_and_trends.py

Part 3 of Catcher Glove Movement & Base Occupancy Analysis (Full ~2.1M / 1.78M Scale):
- Physical dispersion & framing sensitivity (1.78M LOO centroids, TOST, Avenue 4.1)
- Occupancy scores, trailing-365d movement alerts, and review clips (351k holdout pitches)
- Rolling trends & observed opponent associations + coverage audit (Avenue 4.3)
- Camera optics & ballpark missingness audit (Avenue 4.4, all ~2.1M pitches)
- Season-by-two-strike interaction & raw gloveball_tracks blind-spot audit (Avenue 4.5)
- Requires Script 01 (and Script 02 for opendecoy_kinematics_2d.parquet) outputs in OUTPUT_DIR.
"""

import os
import warnings

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore", message=".*IProgress not found.*")

from datetime import datetime, timezone
import gc
import importlib.util
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode


def _patch_scipy_for_statsmodels() -> None:
    """Restore SciPy symbols removed in newer SciPy releases before importing statsmodels."""
    import numpy as _np
    import scipy as _scipy
    import scipy.linalg as _spla
    import scipy.special as _spsp
    import scipy.stats as _spst

    if not hasattr(_scipy, "integrate"):
        import scipy.integrate  # noqa: F401
    if not hasattr(_spla, "pinv2"):
        _spla.pinv2 = _spla.pinv
    if not hasattr(_spst, "chisqprob"):
        _spst.chisqprob = lambda chisq, df: _spsp.chdtrc(df, chisq)
    if not hasattr(_np, "float_"):
        _np.float_ = _np.float64


if importlib.util.find_spec("openpyxl") is None:
    raise RuntimeError(
        "Missing required dependency 'openpyxl' for Excel deliverable export. "
        "Install it in your environment before running Script 03: pip install openpyxl"
    )

_patch_scipy_for_statsmodels()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from huggingface_hub import HfApi, hf_hub_download as download_dataset_file
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import statsmodels.api as sm
import statsmodels.formula.api as smf

PINNED_REVISION = "06c0e0e5b441e8541b69a564e7dc9b5f39b9031d"
hf_hub_download = partial(download_dataset_file, revision=PINNED_REVISION)


def resolve_data_dir(filename: str = "pitches_2024_2026_onehot.csv") -> Path:
    env_dir = os.environ.get("DODGERS_DATA_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if (candidate / filename).is_file():
            return candidate
        raise FileNotFoundError(f"DODGERS_DATA_DIR={candidate} does not contain '{filename}'.")

    cwd = Path.cwd().resolve()
    project_default = Path("/Users/chrissong/Dodgers x SAGB Project")
    for base in [cwd, *cwd.parents, project_default]:
        for sub in [base / "Data_Models" / "Data", base / "Data Models" / "Data", base / "Data", base]:
            if (sub / filename).is_file():
                return sub
    raise FileNotFoundError(f"Could not locate '{filename}'.")


def resolve_output_dir(data_dir: Path) -> Path:
    env_out = os.environ.get("DODGERS_OUTPUT_DIR")
    if env_out:
        return Path(env_out).expanduser().resolve()
    base = data_dir.parent / "Models" / "Anomaly Detection Iteration 1"
    full_dir = base / "catcher_analysis_full_3yr_outputs"
    if full_dir.exists():
        return full_dir
    return base / "catcher_analysis_frozen_review_outputs"


@dataclass(frozen=True)
class DownstreamConfig:
    seed: int = 42
    m_centroid: float = 10.0
    tost_bound_in: float = 0.35
    high_residual_thresh_fps: float = 1.5
    hgb_max_iter: int = 150
    hgb_max_depth: int = 4
    hgb_learning_rate: float = 0.05
    hgb_min_samples_leaf: int = 50
    active_learning_per_stratum: int = 100
    rv_per_strike: float = 0.125
    woba_scale: float = 1.20
    pitches_per_pa: float = 3.90
    crossup_min_x_in: float = 3.0
    min_club_r2_pitches: int = 500


CFG = DownstreamConfig()
REGIME_ORDER = ["bases_empty", "runners_1b_3b", "runner_on_2nd"]
ISO_QUANTILE_BANDS = ["Bottom 50%", "50%-90%", "Top 5%-10%", "Top 1%-5%", "Top 1%"]
iso_band_dtype = pd.CategoricalDtype(categories=ISO_QUANTILE_BANDS, ordered=True)

DATA_DIR = resolve_data_dir()
OUTPUT_DIR = resolve_output_dir(DATA_DIR)
FINAL_DIR = OUTPUT_DIR / "final_deliverables"
FIG_DIR = FINAL_DIR / "figures"
FINAL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
REFERENCE_DIR = OUTPUT_DIR.with_name("catcher_analysis_audited_outputs")
print(f"Using OUTPUT_DIR: {OUTPUT_DIR}")

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120


def _lookup_exp_sit(frame: pd.DataFrame, art: dict) -> pd.Series:
    tmp = (
        frame[["season", "pitch_family", "count_state"]]
        .merge(art["sit"], on=["season", "pitch_family", "count_state"], how="left")
        .merge(art["sit_spf"], on=["season", "pitch_family"], how="left")
        .merge(art["sit_s"], on=["season"], how="left")
    )
    return tmp["exp_sit_cell"].fillna(tmp["exp_sit_spf"]).fillna(tmp["exp_sit_s"]).fillna(art["global_mean"])


HIERARCHY_COLS = [
    "expected_sit_velo_fps", "expected_catcher_velo_fps", "expected_battery_velo_fps",
    "sit_residual_fps", "catcher_residual_fps", "battery_residual_fps",
    "catcher_empty_sd", "z_battery_resid",
]


def fit_empty_hierarchy(
    train_df: pd.DataFrame, m_catcher: float = 25.0, m_battery: float = 15.0,
    m_sd: float = 20.0, min_sd_floor: float = 0.35,
) -> dict:
    empty = train_df[train_df["regime"] == "bases_empty"].copy()
    if len(empty) < 50:
        raise ValueError("Insufficient bases_empty pitches in training fold.")
    global_mean = float(empty["glove_velo_fps"].mean())

    sit = empty.groupby(["season", "pitch_family", "count_state"], observed=True)["glove_velo_fps"].mean().rename("exp_sit_cell").reset_index()
    sit_spf = empty.groupby(["season", "pitch_family"], observed=True)["glove_velo_fps"].mean().rename("exp_sit_spf").reset_index()
    sit_s = empty.groupby(["season"], observed=True)["glove_velo_fps"].mean().rename("exp_sit_s").reset_index()
    sit_art = {"global_mean": global_mean, "sit": sit, "sit_spf": sit_spf, "sit_s": sit_s}
    empty["exp_sit"] = _lookup_exp_sit(empty, sit_art).to_numpy()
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
        "global_mean": global_mean, "sit": sit, "sit_spf": sit_spf, "sit_s": sit_s,
        "c_stats": c_stats[["catcher_id", "pitch_family", "count_state", "catcher_adj"]], "s_off_c": s_off_c,
        "bat": bat[["pitcher_id", "catcher_id", "pitch_family", "battery_adj"]], "s_off_b": s_off_b,
        "c_sd": c_sd[["catcher_id", "catcher_empty_sd"]], "global_sd": float(max(min_sd_floor, np.sqrt(global_var))), "min_sd_floor": min_sd_floor,
    }


def apply_empty_hierarchy(target_df: pd.DataFrame, art: dict) -> pd.DataFrame:
    out = target_df.drop(columns=[c for c in HIERARCHY_COLS if c in target_df.columns]).copy()
    out = (
        out.merge(art["sit"], on=["season", "pitch_family", "count_state"], how="left")
           .merge(art["sit_spf"], on=["season", "pitch_family"], how="left")
           .merge(art["sit_s"], on=["season"], how="left")
           .merge(art["c_stats"], on=["catcher_id", "pitch_family", "count_state"], how="left")
           .merge(art["s_off_c"], on="season", how="left")
           .merge(art["bat"], on=["pitcher_id", "catcher_id", "pitch_family"], how="left")
           .merge(art["s_off_b"], on="season", how="left")
           .merge(art["c_sd"], on="catcher_id", how="left")
    )
    out["expected_sit_velo_fps"] = out["exp_sit_cell"].fillna(out["exp_sit_spf"]).fillna(out["exp_sit_s"]).fillna(art["global_mean"])
    out["expected_catcher_velo_fps"] = out["expected_sit_velo_fps"] + (out["catcher_adj"].fillna(0.0) - out["s_off_c"].fillna(0.0))
    out["expected_battery_velo_fps"] = out["expected_catcher_velo_fps"] + (out["battery_adj"].fillna(0.0) - out["s_off_b"].fillna(0.0))
    out["sit_residual_fps"] = out["glove_velo_fps"] - out["expected_sit_velo_fps"]
    out["catcher_residual_fps"] = out["glove_velo_fps"] - out["expected_catcher_velo_fps"]
    out["battery_residual_fps"] = out["glove_velo_fps"] - out["expected_battery_velo_fps"]
    out["catcher_empty_sd"] = out["catcher_empty_sd"].fillna(art["global_sd"]).clip(lower=art["min_sd_floor"])
    out["z_battery_resid"] = out["battery_residual_fps"] / out["catcher_empty_sd"]
    return out.drop(columns=["exp_sit_cell", "exp_sit_spf", "exp_sit_s", "catcher_adj", "s_off_c", "battery_adj", "s_off_b"])


def eb_stabilize(board: pd.DataFrame) -> pd.DataFrame:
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


# Load Script 01 outputs (full 3-year / ~2.1M scale: 1,783,076 eligible pitches)
dev_df = pd.read_parquet(OUTPUT_DIR / "dev_scored.parquet")
holdout_df = pd.read_parquet(OUTPUT_DIR / "holdout_scored.parquet")
holdout_df["iso_quantile_band"] = holdout_df["iso_quantile_band"].astype("string").astype(iso_band_dtype)
spatial_df = pd.read_parquet(OUTPUT_DIR / "spatial_scored.parquet")
full_df_pl = pl.read_parquet(OUTPUT_DIR / "full_178m_scored.parquet")
print(
    f"Loaded Script 01 splits: dev={len(dev_df):,}, spatial={len(spatial_df):,}, "
    f"holdout={len(holdout_df):,}, full_eligible={len(full_df_pl):,}"
)

late_games = list(holdout_df["game_pk"].unique())
spatial_ids = list(spatial_df["game_pk"].unique())

df_pl = pl.read_csv(DATA_DIR / "pitches_2024_2026_onehot.csv")
if "is_open_side" in df_pl.columns:
    df_pl = df_pl.drop("is_open_side")
df_pl = df_pl.with_columns([
    pl.col("game_date").str.slice(0, 4).cast(pl.Int32).alias("season"),
    (
        pl.col("glove_velo_fps").is_not_null() & pl.col("glove_velo_fps").is_finite() &
        (pl.col("glove_velo_fps") > 0.0) & (pl.col("glove_velo_fps") < 15.0) &
        pl.col("catcher_id").is_not_null() & pl.col("pitcher_id").is_not_null()
    ).alias("movement_eligible"),
])
print(f"Loaded full raw pitch table: {len(df_pl):,} total pitches ({df_pl['movement_eligible'].sum():,} movement-eligible).")


# =============================================================================
# 1. Physical Dispersion & Framing Sensitivity
# =============================================================================
oh_base_pl = df_pl.filter(pl.col("movement_eligible")).select(["pitch_id", "game_pk", "base_empty", "pitcher_id", "pitcher_handedness", "pitch_type"])

pbp_chunks, t_chunks = [], []
for yr in (2024, 2025, 2026):
    p_fp = hf_hub_download("tomdoyo/open-command", f"{yr}/pbp_info.csv.gz", repo_type="dataset")
    t_fp = hf_hub_download("tomdoyo/open-command", f"{yr}/targets.csv.gz", repo_type="dataset")
    pbp_chunks.append(pl.read_csv(p_fp, columns=["play_id", "game_pk", "pitch_type", "plate_x", "plate_z", "sz_top", "sz_bot", "ax", "az", "description", "game_type", "home_team"]).with_columns(pl.lit(yr).cast(pl.Int32).alias("pbp_season")))
    t_chunks.append(pl.read_csv(t_fp, columns=["play_id", "game_pk", "status", "plausible", "target_frame", "naive_x_in", "naive_z_in", "inferred_x_in", "inferred_z_in", "plate_x_in", "plate_z_in"]))

pbp_all = pl.concat(pbp_chunks, how="diagonal_relaxed").unique(subset=["play_id"])
t_all = pl.concat(t_chunks, how="diagonal_relaxed").unique(subset=["play_id"])
oc_all = pbp_all.join(t_all, on=["game_pk", "play_id"], how="left")

full_joined = oh_base_pl.join(
    oc_all.select(["play_id", "plate_x", "plate_z", "plate_x_in", "plate_z_in"]),
    left_on="pitch_id", right_on="play_id", how="inner"
).with_columns([
    pl.coalesce([pl.col("plate_x_in"), pl.col("plate_x") * 12.0]).alias("px_in"),
    pl.coalesce([pl.col("plate_z_in"), pl.col("plate_z") * 12.0]).alias("pz_in"),
])

empty_full_oc = full_joined.filter((pl.col("base_empty") == 1) & pl.col("px_in").is_finite() & pl.col("pz_in").is_finite())
empty_full_oc = empty_full_oc.filter(~pl.col("game_pk").is_in(late_games + spatial_ids))
lg_pt = empty_full_oc.group_by(["pitch_type", "pitcher_handedness"]).agg([pl.col("px_in").mean().alias("lg_px"), pl.col("pz_in").mean().alias("lg_pz")])
g_px, g_pz = float(empty_full_oc["px_in"].mean()), float(empty_full_oc["pz_in"].mean())
pt_tot = empty_full_oc.group_by(["pitcher_id", "pitch_type"]).agg([pl.len().alias("tot_n"), pl.col("px_in").sum().alias("tot_px"), pl.col("pz_in").sum().alias("tot_pz")])
pt_gm = empty_full_oc.group_by(["pitcher_id", "pitch_type", "game_pk"]).agg([pl.len().alias("g_n"), pl.col("px_in").sum().alias("g_px"), pl.col("pz_in").sum().alias("g_pz")])
old_dev_cnt = pl.from_pandas(dev_df[dev_df["regime"] == "bases_empty"][["pitcher_id", "pitch_type"]]).group_by(["pitcher_id", "pitch_type"]).agg(pl.len().alias("old_dev_empty_n"))

df_oc_joined = (
    pl.from_pandas(holdout_df)
    .join(oc_all.drop(["game_pk", "pitch_type"]), left_on="pitch_id", right_on="play_id", how="inner")
    .with_columns([
        pl.coalesce([pl.col("plate_x_in"), pl.col("plate_x") * 12.0]).alias("plate_x_in"),
        pl.coalesce([pl.col("plate_z_in"), pl.col("plate_z") * 12.0]).alias("plate_z_in"),
    ])
    .join(old_dev_cnt, on=["pitcher_id", "pitch_type"], how="left")
    .join(pt_tot, on=["pitcher_id", "pitch_type"], how="left")
    .join(pt_gm, on=["pitcher_id", "pitch_type", "game_pk"], how="left")
    .join(lg_pt, on=["pitch_type", "pitcher_handedness"], how="left")
    .with_columns([
        pl.col("old_dev_empty_n").fill_null(0),
        (pl.col("tot_n").fill_null(0) - pl.col("g_n").fill_null(0)).alias("loo_empty_n"),
        (pl.col("tot_px").fill_null(0.0) - pl.col("g_px").fill_null(0.0)).alias("loo_px_sum"),
        (pl.col("tot_pz").fill_null(0.0) - pl.col("g_pz").fill_null(0.0)).alias("loo_pz_sum"),
        pl.col("lg_px").fill_null(g_px).alias("prior_px"),
        pl.col("lg_pz").fill_null(g_pz).alias("prior_pz"),
    ])
    .with_columns([
        (pl.col("loo_empty_n") / (pl.col("loo_empty_n") + CFG.m_centroid)).alias("eb_w"),
        pl.when(pl.col("loo_empty_n") > 0).then(pl.col("loo_px_sum") / pl.col("loo_empty_n")).otherwise(pl.col("prior_px")).alias("raw_cx"),
        pl.when(pl.col("loo_empty_n") > 0).then(pl.col("loo_pz_sum") / pl.col("loo_empty_n")).otherwise(pl.col("prior_pz")).alias("raw_cz"),
    ])
    .with_columns([
        (pl.col("eb_w") * pl.col("raw_cx") + (1.0 - pl.col("eb_w")) * pl.col("prior_px")).alias("centroid_x_in"),
        (pl.col("eb_w") * pl.col("raw_cz") + (1.0 - pl.col("eb_w")) * pl.col("prior_pz")).alias("centroid_z_in"),
    ])
    .with_columns(((pl.col("plate_x_in") - pl.col("centroid_x_in")) ** 2 + (pl.col("plate_z_in") - pl.col("centroid_z_in")) ** 2).sqrt().alias("plate_dispersion_in"))
    .drop(["tot_n", "tot_px", "tot_pz", "g_n", "g_px", "g_pz", "lg_px", "lg_pz", "eb_w", "raw_cx", "raw_cz", "prior_px", "prior_pz"])
    .to_pandas()
)

ok_target = (df_oc_joined["status"] == "ok") & (df_oc_joined["plausible"].astype(str).str.lower().isin(["true", "1"]))
df_oc_joined["oc_naive_miss_in"] = np.where(ok_target, np.hypot(df_oc_joined["plate_x_in"] - df_oc_joined["naive_x_in"], df_oc_joined["plate_z_in"] - df_oc_joined["naive_z_in"]), np.nan)
df_oc_joined["oc_inferred_miss_in"] = np.where(ok_target, np.hypot(df_oc_joined["plate_x_in"] - df_oc_joined["inferred_x_in"], df_oc_joined["plate_z_in"] - df_oc_joined["inferred_z_in"]), np.nan)
df_oc_joined["naive_open_side"] = np.where(ok_target & df_oc_joined["naive_x_in"].notna(), np.where(df_oc_joined["batter_handedness"] == "R", (df_oc_joined["naive_x_in"] > 0).astype(float), (df_oc_joined["naive_x_in"] < 0).astype(float)), np.nan)

desc_norm = df_oc_joined["description"].astype(str).str.strip().str.lower()
df_oc_joined["is_called_strike"] = (desc_norm == "called strike").astype(int)
df_oc_joined["is_ball_take"] = desc_norm.isin(["ball", "ball in dirt", "blocked ball", "pitchout"]).astype(int)
df_oc_joined["is_whiff"] = desc_norm.str.startswith("swinging strike").astype(int)
df_oc_joined["is_in_zone"] = ((df_oc_joined["plate_x_in"].abs() <= 9.94) & (df_oc_joined["plate_z_in"] >= df_oc_joined["sz_bot"] * 12.0 - 1.45) & (df_oc_joined["plate_z_in"] <= df_oc_joined["sz_top"] * 12.0 + 1.45)).astype(int)
edge_x = df_oc_joined["plate_x_in"].abs().between(7.0, 13.0)
edge_z = (df_oc_joined["plate_z_in"] - df_oc_joined["sz_top"] * 12.0).abs().le(3.0) | (df_oc_joined["plate_z_in"] - df_oc_joined["sz_bot"] * 12.0).abs().le(3.0)
df_oc_joined["is_shadow_zone"] = ((edge_x | edge_z) & df_oc_joined.plate_x_in.abs().le(13) & df_oc_joined.plate_z_in.between(df_oc_joined.sz_bot * 12 - 3, df_oc_joined.sz_top * 12 + 3)).astype(int)
joined_schema = df_oc_joined.columns.tolist()

r2_out = df_oc_joined[df_oc_joined["regime"] == "runner_on_2nd"].copy()
takes_r2 = r2_out[(r2_out["is_called_strike"] == 1) | (r2_out["is_ball_take"] == 1)]
r2_cluster_outcomes = (
    r2_out.groupby("gmm_cluster")
    .agg(pitches=("pitch_id", "count"), mean_catcher_residual_fps=("catcher_residual_fps_full", "mean"), median_plate_dispersion_in=("plate_dispersion_in", "median"), median_naive_miss_in=("oc_naive_miss_in", "median"), in_zone_rate=("is_in_zone", "mean"), swinging_strike_per_pitch=("is_whiff", "mean"))
    .reset_index()
    .merge(takes_r2.groupby("gmm_cluster")["is_called_strike"].mean().rename("called_strike_on_takes"), on="gmm_cluster", how="left")
    .merge(takes_r2[takes_r2["is_shadow_zone"] == 1].groupby("gmm_cluster")["is_called_strike"].mean().rename("shadow_called_strike_on_takes"), on="gmm_cluster", how="left")
)
r2_cluster_outcomes.insert(1, "cluster_model", "gmm_glove_velocity_and_battery_residual")
r2_cluster_outcomes.to_csv(FINAL_DIR / "r2_cluster_outcomes.csv", index=False)

del oh_base_pl, t_chunks, t_all, oc_all, full_joined, empty_full_oc
_ = gc.collect()


def fit_command_ols(frame: pd.DataFrame, outcome_col: str, extra_terms: str = ""):
    sub = frame.dropna(subset=[outcome_col, "catcher_residual_fps_full", "runner_on_2nd", "pitcher_id", "game_pk"]).copy()
    vp = sub["pitcher_id"].value_counts()
    sub = sub[sub["pitcher_id"].isin(vp[vp >= 50].index)]
    formula = f"{outcome_col} ~ catcher_residual_fps_full * runner_on_2nd {extra_terms} + C(pitch_family) + C(count_state) + C(pitcher_id)"
    return smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["game_pk"]}), len(sub)


def tost_equivalence(model, param: str = "catcher_residual_fps_full:runner_on_2nd", bound: float = CFG.tost_bound_in):
    c, se, df_r = float(model.params[param]), float(model.bse[param]), model.model.data.frame["game_pk"].nunique() - 1
    return c, se, float(max(1.0 - stats.t.cdf((c + bound) / se, df=df_r), stats.t.cdf((c - bound) / se, df=df_r)))


mod_disp, n_disp = fit_command_ols(df_oc_joined, "plate_dispersion_in")
c_d, se_d, p_tost_d = tost_equivalence(mod_disp)
del mod_disp
_ = gc.collect()

mod_disp_brk, n_brk = fit_command_ols(df_oc_joined.dropna(subset=["ax", "az"]), "plate_dispersion_in", "+ ax + az")
c_b, se_b, p_tost_b = tost_equivalence(mod_disp_brk)
del mod_disp_brk
_ = gc.collect()
print(f"Physical Plate Dispersion Interaction (N={n_disp:,}): {c_d:+.4f} in (SE={se_d:.4f}), TOST (+-{CFG.tost_bound_in} in) p={p_tost_d:.4e} | w/ ax/az Break Control (N={n_brk:,}): {c_b:+.4f}, p={p_tost_b:.4e}")

ok_t = (df_oc_joined["status"] == "ok") & (df_oc_joined["plausible"].astype(str).str.lower().isin(["true", "1"])) & df_oc_joined["naive_x_in"].notna() & df_oc_joined["plate_x_in"].notna()
classifiable_target = (
    ok_t
    & df_oc_joined["naive_x_in"].abs().ge(CFG.crossup_min_x_in)
    & df_oc_joined["plate_x_in"].abs().ge(CFG.crossup_min_x_in)
)
df_oc_joined["opp_side_target"] = np.where(
    classifiable_target,
    ((df_oc_joined["naive_x_in"] * df_oc_joined["plate_x_in"]) < 0).astype(float),
    np.nan,
)
df_oc_joined["is_shadow_take"] = ((df_oc_joined["is_shadow_zone"] == 1) & ((df_oc_joined["is_called_strike"] == 1) | (df_oc_joined["is_ball_take"] == 1))).astype(int)

takes = df_oc_joined[df_oc_joined.opp_side_target.notna() & (df_oc_joined["is_shadow_take"] == 1)].dropna(subset=["plate_x", "plate_z", "sz_top", "sz_bot", "game_pk", "gmm_cluster"]).copy()
takes["opp_side_target"] = takes["opp_side_target"].astype(int)
takes["plate_abs_x"] = takes["plate_x"].abs()
takes["sz_norm_z"] = (takes["plate_z"] - 0.5 * (takes["sz_top"] + takes["sz_bot"])) / np.maximum(0.25, takes["sz_top"] - takes["sz_bot"])

f_inter = "is_called_strike ~ opp_side_target * C(gmm_cluster) + plate_abs_x + sz_norm_z + np.power(sz_norm_z, 2)"
f_pool = "is_called_strike ~ opp_side_target + C(gmm_cluster) + plate_abs_x + sz_norm_z + np.power(sz_norm_z, 2)"
r2_ok = df_oc_joined[ok_t & (df_oc_joined["runner_on_2nd"] == 1)].copy()
rv_rows = []
for population in ["R2-specific", "All-states transfer scenario"]:
    fitting = takes[takes.runner_on_2nd.eq(1)] if population == "R2-specific" else takes

    def fit_framing(formula, logistic=False):
        if logistic:
            try:
                return smf.glm(formula, data=fitting, family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": fitting.game_pk}
                )
            except Exception:
                return None
        return smf.ols(formula, data=fitting).fit(cov_type="cluster", cov_kwds={"groups": fitting.game_pk})

    models = {pooled: (fit_framing(formula, True), fit_framing(formula)) for pooled, formula in [(True, f_pool), (False, f_inter)]}
    for cl in [0, 1, 2, 3, "ALL"]:
        stk = fitting if cl == "ALL" else fitting[fitting.gmm_cluster.eq(cl)]
        sr2 = r2_ok if cl == "ALL" else r2_ok[r2_ok.gmm_cluster.eq(cl)]
        gm, om = models[cl == "ALL"]
        wt = om.t_test("opp_side_target = 0" if cl in [0, "ALL"] else f"opp_side_target + opp_side_target:C(gmm_cluster)[T.{cl}] = 0")
        s0, s1 = stk.assign(opp_side_target=0), stk.assign(opp_side_target=1)
        emp_same, emp_opp = float(stk.loc[stk["opp_side_target"] == 0, "is_called_strike"].mean()), float(stk.loc[stk["opp_side_target"] == 1, "is_called_strike"].mean())
        ols_d = float(om.predict(s1).mean() - om.predict(s0).mean())
        glm_d = float(gm.predict(s1).mean() - gm.predict(s0).mean()) if gm is not None else np.nan
        rv_take = ols_d * CFG.rv_per_strike
        r2_opp_rate = float(sr2["opp_side_target"].eq(1).mean())
        r2_opp_shad = float(((sr2["opp_side_target"] == 1) & (sr2["is_shadow_take"] == 1)).mean())
        exp_rv = r2_opp_shad * rv_take
        signed_dwoba_pitch = -exp_rv * CFG.woba_scale
        rv_rows.append({
            "fit_population": population, "gmm_cluster": str(cl),
            "ols_ci_low": float(wt.conf_int()[0, 0]), "ols_ci_high": float(wt.conf_int()[0, 1]),
            "r2_classifiable": int(sr2.opp_side_target.notna().sum()), "r2_opposite": int(sr2.opp_side_target.eq(1).sum()),
            "opp_rate_among_classifiable": sr2.opp_side_target.mean(), "n_shadow_same": int((stk["opp_side_target"] == 0).sum()), "n_shadow_opp": int((stk["opp_side_target"] == 1).sum()),
            "emp_cs_same": emp_same, "emp_cs_opp": emp_opp, "emp_delta_p": emp_opp - emp_same,
            "glm_delta_p": glm_d, "ols_delta_p": ols_d, "ols_se": float(np.asarray(wt.sd).item()), "ols_pval": float(np.asarray(wt.pvalue).item()),
            "rv_per_crossup_shadow_take": rv_take, "r2_pitches_valid": int(len(sr2)), "r2_mean_bat_resid_fps": float(sr2["battery_residual_fps_full"].mean()),
            "opp_rate_among_all_valid_r2": r2_opp_rate, "r2_shadow_take_rate": float(sr2["is_shadow_take"].mean()), "r2_opp_shadow_take_rate": r2_opp_shad,
            "expected_framing_rv_per_r2_pitch": exp_rv, "scenario_rv_if_every_opposite_were_shadow_take": r2_opp_rate * rv_take,
            "signed_break_even_dwoba_per_r2_pitch": signed_dwoba_pitch,
            "signed_break_even_dwoba_per_r2_pa": signed_dwoba_pitch * CFG.pitches_per_pa,
            "break_even_dwoba_per_r2_pitch": max(0.0, signed_dwoba_pitch),
            "break_even_dwoba_per_r2_pa": max(0.0, signed_dwoba_pitch) * CFG.pitches_per_pa,
        })

# Fast game-aggregated sufficient-statistics bootstrap (exact equivalence to weighted WLS)
frontier_df = pd.DataFrame(rv_rows)
games = pd.Index(df_oc_joined.game_pk.unique()).sort_values()
n_games = len(games)
rng_framing = np.random.default_rng(CFG.seed)
game_draws = rng_framing.multinomial(n_games, np.full(n_games, 1.0 / n_games), size=1000)

for population in frontier_df.fit_population.unique():
    fitting = takes[takes.runner_on_2nd.eq(1)] if population == "R2-specific" else takes
    fit_game_index = games.get_indexer(fitting.game_pk)
    models = {name: smf.ols(formula, data=fitting) for name, formula in [("ALL", f_pool), ("cluster", f_inter)]}

    suff_stats = {}
    for name, model in models.items():
        X = np.asarray(model.exog, dtype=np.float64)
        y = np.asarray(model.endog, dtype=np.float64)
        p_dim = X.shape[1]
        s_xx = np.zeros((n_games, p_dim, p_dim), dtype=np.float64)
        s_xy = np.zeros((n_games, p_dim), dtype=np.float64)
        np.add.at(s_xx, fit_game_index, X[:, :, None] * X[:, None, :])
        np.add.at(s_xy, fit_game_index, X * y[:, None])
        xtx_draws = np.tensordot(game_draws, s_xx, axes=([1], [0]))
        xty_draws = game_draws @ s_xy
        betas = np.full((1000, p_dim), np.nan, dtype=np.float64)
        estimable = np.zeros(1000, dtype=bool)
        for b in range(1000):
            beta_b, _, rank_b, _ = np.linalg.lstsq(xtx_draws[b], xty_draws[b], rcond=None)
            betas[b] = beta_b
            estimable[b] = rank_b == p_dim
        suff_stats[name] = (model, xtx_draws, betas, estimable)

    for idx, row in frontier_df[frontier_df.fit_population.eq(population)].iterrows():
        cluster = row.gmm_cluster
        key = "ALL" if cluster == "ALL" else "cluster"
        model, xtx_draws, betas, estimable = suff_stats[key]
        contrast = np.zeros(len(model.exog_names))
        contrast[model.exog_names.index("opp_side_target")] = 1
        if cluster not in ("ALL", "0"):
            contrast[model.exog_names.index(f"opp_side_target:C(gmm_cluster)[T.{cluster}]")] = 1
        sr2 = r2_ok if cluster == "ALL" else r2_ok[r2_ok.gmm_cluster.eq(int(cluster))]
        event = sr2.opp_side_target.eq(1) & sr2.is_shadow_take.eq(1)
        event_by_game = event.groupby(sr2.game_pk).sum().reindex(games, fill_value=0).to_numpy()
        r2_by_game = sr2.groupby("game_pk").size().reindex(games, fill_value=0).to_numpy()
        den_draws = game_draws @ r2_by_game
        num_draws = game_draws @ event_by_game

        draws = []
        for b in range(1000):
            if den_draws[b] == 0:
                continue
            if not estimable[b]:
                proj, *_ = np.linalg.lstsq(xtx_draws[b], contrast, rcond=None)
                if not np.allclose(xtx_draws[b] @ proj, contrast):
                    continue
            rate = num_draws[b] / den_draws[b]
            draws.append(-(contrast @ betas[b]) * rate * CFG.rv_per_strike * CFG.woba_scale)

        interval_available = len(draws) >= 950
        frontier_df.loc[idx, "break_even_bootstrap_status"] = "reported" if interval_available else "insufficient_estimable_draws"
        low, high = np.quantile(draws, [.025, .975]) if interval_available else (np.nan, np.nan)
        frontier_df.loc[idx, ["break_even_dwoba_per_r2_pitch_ci_low", "break_even_dwoba_per_r2_pitch_ci_high",
                              "break_even_dwoba_per_r2_pa_ci_low", "break_even_dwoba_per_r2_pa_ci_high",
                              "break_even_bootstrap_valid_draws"]] = [low, high, low * CFG.pitches_per_pa,
                                                                    high * CFG.pitches_per_pa, len(draws)]
frontier_df.to_csv(FINAL_DIR / "decoy_framing_run_value_tradeoff.csv", index=False)


# =============================================================================
# 2. Occupancy Scores, Movement Alerts & Review Clips
# =============================================================================
PU_KIN_COLS = ["z_battery_resid_full", "catcher_vs_sit_shift_full", "battery_vs_catcher_shift_full", "battery_residual_fps_full", "glove_velo_fps"]


def _prep_hgb(tr_d: pd.DataFrame, va_d: pd.DataFrame, cols):
    sc = StandardScaler().fit(tr_d[cols].to_numpy(dtype=np.float64))
    trx = pd.DataFrame(sc.transform(tr_d[cols].to_numpy(dtype=np.float64)), columns=cols, index=tr_d.index)
    vax = pd.DataFrame(sc.transform(va_d[cols].to_numpy(dtype=np.float64)), columns=cols, index=va_d.index)
    return trx, vax


def _make_hgb():
    return HistGradientBoostingClassifier(
        max_iter=CFG.hgb_max_iter,
        max_depth=CFG.hgb_max_depth,
        learning_rate=CFG.hgb_learning_rate,
        min_samples_leaf=CFG.hgb_min_samples_leaf,
        random_state=CFG.seed,
    )


for runners_only in [False, True]:
    train = dev_df[dev_df.regime.ne("bases_empty")] if runners_only else dev_df
    test = holdout_df[holdout_df.regime.ne("bases_empty")] if runners_only else holdout_df
    X, X_test = _prep_hgb(train, test, PU_KIN_COLS)
    clf = _make_hgb().fit(X, train.runner_on_2nd)
    score = clf.predict_proba(X_test)[:, 1]
    print("Runners only" if runners_only else "All occupancy states", "holdout occupancy AUC / AP:", roc_auc_score(test.runner_on_2nd, score), average_precision_score(test.runner_on_2nd, score))
    if not runners_only:
        holdout_df["occupancy_score"] = score

# Finding 1: Strictly causal trailing-365d residual for alert labels & calibration
alert_lookback_days = 365
dates = sorted(dev_df.game_date.unique())
fit_start, cal_start = dates[len(dates) // 3], dates[4 * len(dates) // 5]
dev_game_dates = pd.to_datetime(dev_df["game_date"])
holdout_start = pd.Timestamp(holdout_df["game_date"].min())
assert dev_game_dates.max() < holdout_start


def apply_recent_alert_reference(frame, reference_cutoff):
    reference_start = reference_cutoff - pd.Timedelta(days=alert_lookback_days)
    reference = dev_df.loc[(dev_game_dates >= reference_start) & (dev_game_dates < reference_cutoff)]
    assert pd.to_datetime(frame["game_date"]).min() >= reference_cutoff
    assert set(reference.game_pk).isdisjoint(frame.game_pk)
    hierarchy = fit_empty_hierarchy(reference.assign(season=0))
    labeled = apply_empty_hierarchy(frame.assign(season=0), hierarchy)
    labeled["season"] = labeled["game_date"].str[:4].astype(int)
    labeled["alert_reference_cutoff"] = reference_cutoff
    labeled["alert_reference_empty_pitches"] = reference["regime"].eq("bases_empty").sum()
    return labeled


def label_by_month(frame):
    months = pd.to_datetime(frame["game_date"]).dt.to_period("M")
    return pd.concat(
        [apply_recent_alert_reference(group, month.start_time) for month, group in frame.groupby(months)],
        ignore_index=True,
    ).sort_values(["game_pk", "pitch_id"]).reset_index(drop=True)


train = label_by_month(dev_df[dev_df.game_date.between(fit_start, cal_start, inclusive="left")])
cal = label_by_month(dev_df[dev_df.game_date.ge(cal_start)])
test = apply_recent_alert_reference(holdout_df, holdout_start).sort_values(["game_pk", "pitch_id"]).reset_index(drop=True)
assert train.game_date.max() < cal.game_date.min() <= cal.game_date.max() < test.game_date.min()
assert np.isfinite(test["catcher_residual_fps"]).all()

features = ["catcher_id", "count_state", "regime", "pitcher_handedness", "batter_handedness"]


def label(d):
    return d.catcher_residual_fps.gt(CFG.high_residual_thresh_fps)


if "catcher_residual_fps_full" in test.columns:
    full_ref_labels = test["catcher_residual_fps_full"].gt(CFG.high_residual_thresh_fps)
    n_diff = int((label(test) != full_ref_labels).sum())
    print(f"Trailing-365d vs Stage-3 full alert label diff on holdout: {n_diff:,} / {len(test):,} ({100.0 * n_diff / len(test):.2f}%)")

model = Pipeline([("encode", OneHotEncoder(handle_unknown="ignore")), ("regression", LogisticRegression(max_iter=1000))])
model.fit(train[features], label(train))


def logits(d):
    return model.decision_function(d[features]).reshape(-1, 1)


platt = LogisticRegression(C=1e6).fit(logits(cal), label(cal))
p = platt.predict_proba(logits(test))[:, 1]
top = np.argsort(-p, kind="stable")[:100]
print("Chronological Platt alert AUC, AP, Brier:", roc_auc_score(label(test), p), average_precision_score(label(test), p), brier_score_loss(label(test), p))
print("Top 100 predicted / observed / absolute gap (pp):", 100 * p[top].mean(), 100 * label(test).iloc[top].mean(), 100 * abs(p[top].mean() - label(test).iloc[top].mean()))

truth = label(test).to_numpy()
alert_rank = np.empty(len(test), dtype=np.int64)
alert_rank[np.argsort(-p, kind="stable")] = np.arange(1, len(test) + 1)
alert_export = test[["pitch_id", "alert_reference_cutoff", "alert_reference_empty_pitches"]].assign(
    alert_expected_catcher_velo_fps=test["expected_catcher_velo_fps"],
    alert_catcher_residual_fps=test["catcher_residual_fps"],
    alert_stage3_expected_catcher_velo_fps=test["expected_catcher_velo_fps_full"],
    alert_stage3_catcher_residual_fps=test["catcher_residual_fps_full"],
    alert_threshold_fps=CFG.high_residual_thresh_fps,
    alert_excess_movement=truth,
    alert_probability=p,
    alert_rank=alert_rank,
)
holdout_export = (
    df_oc_joined[joined_schema]
    .merge(holdout_df[["pitch_id", "occupancy_score"]], on="pitch_id", how="left", validate="one_to_one")
    .merge(alert_export, on="pitch_id", how="left", validate="one_to_one")
)
holdout_export["iso_quantile_band"] = holdout_export["iso_quantile_band"].astype("string").astype(iso_band_dtype)
holdout_export = holdout_export.sort_values(["game_pk", "pitch_id"]).reset_index(drop=True)
holdout_export.to_parquet(FINAL_DIR / "holdout_opencommand_joined.parquet", index=False)
print(f"Exported occupancy scores and alerts for {len(holdout_export):,} holdout pitches.")

# Finding 4: Review Clips with annotation retention & concurrent-edit guard
use_legacy_prior = OUTPUT_DIR.name == "catcher_analysis_frozen_review_outputs"
prior_dir = OUTPUT_DIR.with_name("catcher_analysis_revised_outputs") / "final_deliverables"
control_counts = {"bases_empty": 34, "runners_1b_3b": 33, "runner_on_2nd": 33}
manifest_path = OUTPUT_DIR / "frozen_evaluation_controls.parquet"


def sample_control_manifest(reference):
    rng_c = np.random.default_rng(CFG.seed)
    used_games = set()
    parts = []
    for regime, n in control_counts.items():
        group = reference.loc[reference.regime.eq(regime)].sort_values("pitch_id").copy()
        group["reference_score_percentile"] = group.occupancy_score.rank(pct=True, method="average")
        middle = group.loc[group.reference_score_percentile.between(.40, .60) & ~group.game_pk.isin(used_games)]
        shuffled = middle.iloc[rng_c.permutation(len(middle))]
        chosen = shuffled.drop_duplicates("game_pk").head(n)
        if len(chosen) != n:
            raise ValueError(f"Insufficient distinct control games for {regime}")
        used_games.update(chosen.game_pk)
        parts.append(chosen)
    return pd.concat(parts, ignore_index=True).rename(columns={"occupancy_score": "reference_score"})


if not manifest_path.exists():
    prior_joined = prior_dir / "holdout_opencommand_joined.parquet"
    if use_legacy_prior and prior_joined.exists():
        reference_scores = pd.read_parquet(
            prior_joined,
            columns=["pitch_id", "game_pk", "regime", "occupancy_score"],
        )
    else:
        reference_scores = holdout_df[["pitch_id", "game_pk", "regime", "occupancy_score"]].copy()
    sample_control_manifest(reference_scores).to_parquet(manifest_path, index=False)

control_manifest = pd.read_parquet(manifest_path)
frozen_nb_manifest = OUTPUT_DIR.with_name("catcher_analysis_frozen_review_outputs") / "frozen_evaluation_controls.parquet"
if frozen_nb_manifest.exists():
    frozen_ids = set(pd.read_parquet(frozen_nb_manifest, columns=["pitch_id"])["pitch_id"])
    cur_ctrl_ids = set(control_manifest["pitch_id"])
    print(f"Control panel overlap with frozen-review reference: {len(cur_ctrl_ids & frozen_ids)} / {len(cur_ctrl_ids)} pitch IDs.")

control_keys = ["pitch_id", "game_pk", "regime"]
controls = control_manifest.merge(holdout_df, on=control_keys, how="left", validate="one_to_one", indicator=True)
if not controls["_merge"].eq("both").all():
    raise ValueError("A frozen evaluation pitch is absent or changed in the current holdout.")
controls = controls.drop(columns="_merge").assign(stratum="Frozen_Middle_Band_Control")


def select_discovery(scored):
    used_games = set(control_manifest.game_pk)
    parts = []
    for regime, stratum in [("runner_on_2nd", "Top_Occupancy_R2"), ("runners_1b_3b", "Top_Occupancy_1B3B_Control")]:
        eligible = scored.loc[scored.regime.eq(regime) & ~scored.game_pk.isin(used_games)]
        chosen = (eligible.sort_values(["occupancy_score", "z_battery_resid_full", "pitch_id"], ascending=[False, False, True])
                  .drop_duplicates("game_pk").head(CFG.active_learning_per_stratum))
        assert len(chosen) == CFG.active_learning_per_stratum
        used_games.update(chosen.game_pk)
        parts.append(chosen.assign(stratum=stratum))
    return pd.concat(parts, ignore_index=True)


discovery = select_discovery(holdout_df)

review_columns = ["human_decoy_label", "reviewer_notes"]


def prepare_review(frame):
    frame = frame.copy()
    frame["video_url"] = "https://baseballsavant.mlb.com/sporty-videos?playId=" + frame.pitch_id
    frame[review_columns] = ""
    frame["queue_status"] = "current_queue"
    return frame


def read_review_queue(source):
    df_q = pd.read_csv(source, keep_default_na=False, dtype=str)
    for col in review_columns:
        if col not in df_q.columns:
            df_q[col] = ""
    return df_q


def stage_review(path, frame, prior_name):
    snapshot = path.read_bytes() if path.exists() else None
    initial_hash = sha256(snapshot).hexdigest() if snapshot is not None else None
    prior = prior_dir / prior_name
    if snapshot is None and not (use_legacy_prior and prior.exists()):
        return path, frame, initial_hash

    previous = read_review_queue(BytesIO(snapshot) if snapshot is not None else prior)
    ann_mask = previous[review_columns].apply(lambda s: s.str.strip().ne("")).any(axis=1)
    annotated = previous.loc[ann_mask].drop_duplicates(subset=["pitch_id"], keep="last").copy()
    if annotated.empty:
        return path, frame, initial_hash

    annotated_ids = set(annotated["pitch_id"])
    ann_idx = annotated.set_index("pitch_id")
    out = frame.copy()
    in_new = out["pitch_id"].isin(annotated_ids)
    out.loc[in_new, review_columns] = ann_idx.reindex(out.loc[in_new, "pitch_id"])[review_columns].to_numpy()

    # Retain any previously annotated pitches that fell out of the regenerated queue
    dropped_ann = annotated.loc[~annotated["pitch_id"].isin(set(out["pitch_id"]))].copy()
    if not dropped_ann.empty:
        for col in out.columns:
            if col not in dropped_ann.columns:
                dropped_ann[col] = np.nan
        dropped_ann["queue_status"] = "retained_annotated"
        out = pd.concat([out, dropped_ann[out.columns]], ignore_index=True)

    missing_ann = annotated_ids - set(out["pitch_id"])
    if missing_ann:
        raise AssertionError(f"Refusing to overwrite {path.name}: {len(missing_ann)} annotated pitch IDs would be dropped.")
    return path, out, initial_hash


control_path = FINAL_DIR / "evaluation_controls.csv"
discovery_path = FINAL_DIR / "discovery_queue.csv"
control_blind_path = FINAL_DIR / "evaluation_controls_blinded.csv"
discovery_blind_path = FINAL_DIR / "discovery_queue_blinded.csv"
review_fields = ["stratum", "pitch_id", "game_pk", "game_date", "regime", "catcher_id",
                 "pitcher_id", "count_state", "pitch_type", "glove_velo_fps",
                 "battery_residual_fps_full", "z_battery_resid_full", "occupancy_score"]
review_updates = []
for frame, path, blind_path in [(controls, control_path, control_blind_path), (discovery, discovery_path, discovery_blind_path)]:
    full = prepare_review(frame[review_fields])
    blind = full[["pitch_id", "video_url", *review_columns, "queue_status"]].sample(frac=1, random_state=CFG.seed).reset_index(drop=True)
    review_updates.extend([stage_review(path, full, "active_learning_300_clips.csv"),
                           stage_review(blind_path, blind, "blinded_video_review.csv")])

with TemporaryDirectory(dir=FINAL_DIR) as temporary:
    for path, frame, _ in review_updates:
        frame.to_csv(Path(temporary) / path.name, index=False)
    for path, _, initial_hash in review_updates:
        current_hash = sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if current_hash != initial_hash:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            conflict_path = path.with_name(f"{path.stem}.conflict_{ts}{path.suffix}")
            os.replace(Path(temporary) / path.name, conflict_path)
            raise RuntimeError(
                f"Concurrent modification detected on '{path.name}' during regeneration; "
                f"aborted overwrite and saved staged queue to '{conflict_path.name}'."
            )
        os.replace(Path(temporary) / path.name, path)


# =============================================================================
# 3. Rolling Trends & Observed Opponent Associations
# =============================================================================
km_arch = KMeans(n_clusters=4, random_state=CFG.seed, n_init=10).fit(dev_df[["glove_velo_fps"]])
high_snap_thresh = float(np.sort(km_arch.cluster_centers_.ravel())[2:4].mean())

full_gt_pl = (
    full_df_pl.join(
        df_pl.filter(pl.col("movement_eligible")).select(["pitch_id", "game_date", "inning", "top", "home_score", "away_score", "li", "li_match"]),
        on="pitch_id", how="left"
    )
    .join(pbp_all.select(["play_id", "game_type", "home_team"]), left_on="pitch_id", right_on="play_id", how="left")
    .with_columns([
        pl.col("sit_residual_fps_full").alias("sit_residual_fps"),
        (pl.col("glove_velo_fps") >= high_snap_thresh).cast(pl.Int32).alias("is_high_snap"),
    ])
)

gt_pl = (
    full_gt_pl.group_by(["catcher_id", "game_pk", "game_date", "season"])
    .agg([
        pl.len().alias("total_pitches"),
        pl.col("regime").eq("bases_empty").sum().alias("empty_pitches"),
        pl.col("regime").eq("runners_1b_3b").sum().alias("r1b3b_pitches"),
        pl.col("runner_on_2nd").sum().alias("r2_pitches"),
        pl.col("glove_velo_fps").filter(pl.col("regime") == "bases_empty").sum().fill_null(0.0).alias("empty_velo_sum"),
        pl.col("sit_residual_fps").filter(pl.col("regime") == "bases_empty").sum().fill_null(0.0).alias("empty_sit_resid_sum"),
        pl.col("sit_residual_fps").filter(pl.col("regime") == "runners_1b_3b").sum().fill_null(0.0).alias("r1b3b_sit_resid_sum"),
        pl.col("sit_residual_fps").filter(pl.col("regime") == "runner_on_2nd").sum().fill_null(0.0).alias("r2_sit_resid_sum"),
        pl.col("glove_velo_fps").mean().alias("mean_velo_fps"),
        pl.col("glove_velo_fps").filter(pl.col("regime") == "bases_empty").mean().alias("empty_mean_velo_fps"),
        pl.col("glove_velo_fps").filter(pl.col("regime") == "runners_1b_3b").mean().alias("r1b3b_mean_velo_fps"),
        pl.col("glove_velo_fps").filter(pl.col("regime") == "runner_on_2nd").mean().alias("r2_mean_velo_fps"),
        pl.col("sit_residual_fps").filter(pl.col("regime") == "bases_empty").mean().alias("empty_sit_residual_fps"),
        pl.col("sit_residual_fps").filter(pl.col("regime") == "runners_1b_3b").mean().alias("r1b3b_sit_residual_fps"),
        pl.col("sit_residual_fps").filter(pl.col("regime") == "runner_on_2nd").mean().alias("r2_sit_residual_fps"),
        pl.col("catcher_residual_fps_full").filter(pl.col("regime") == "runner_on_2nd").mean().alias("r2_catcher_residual_fps"),
        pl.col("battery_residual_fps_full").filter(pl.col("regime") == "runner_on_2nd").mean().alias("r2_battery_residual_fps"),
        pl.col("is_high_snap").mean().alias("overall_snap_rate"),
        pl.col("is_high_snap").filter(pl.col("regime") == "bases_empty").mean().alias("empty_snap_rate"),
        pl.col("is_high_snap").filter(pl.col("regime") == "runner_on_2nd").mean().alias("r2_snap_rate"),
    ])
    .with_columns([
        (pl.col("r2_sit_residual_fps") - pl.col("empty_sit_residual_fps")).alias("game_decoy_sit_delta_fps"),
        (pl.col("r2_sit_residual_fps") - pl.col("r1b3b_sit_residual_fps")).alias("game_sign_vs_1b3b_sit_delta_fps"),
    ])
    .sort(["catcher_id", "season", "game_date", "game_pk"])
)

game_trends_pd = gt_pl.to_pandas()
grp_gt = game_trends_pd.groupby(["catcher_id", "season"], sort=False)
for col in [
    "empty_mean_velo_fps",
    "empty_snap_rate",
    "r2_sit_residual_fps",
    "r2_catcher_residual_fps",
    "r2_battery_residual_fps",
    "game_decoy_sit_delta_fps",
    "game_sign_vs_1b3b_sit_delta_fps",
]:
    game_trends_pd[f"{col}_roll10"] = grp_gt[col].transform(lambda s: s.rolling(10, min_periods=3).mean())

r_emp_n = grp_gt["empty_pitches"].transform(lambda s: s.rolling(10, min_periods=3).sum()).replace(0, np.nan)
r_r2_n = grp_gt["r2_pitches"].transform(lambda s: s.rolling(10, min_periods=3).sum()).replace(0, np.nan)
r_r1_n = grp_gt["r1b3b_pitches"].transform(lambda s: s.rolling(10, min_periods=3).sum()).replace(0, np.nan)
game_trends_pd["empty_mean_velo_w_roll10"] = grp_gt["empty_velo_sum"].transform(lambda s: s.rolling(10, min_periods=3).sum()) / r_emp_n
game_trends_pd["game_decoy_sit_delta_w_roll10"] = (grp_gt["r2_sit_resid_sum"].transform(lambda s: s.rolling(10, min_periods=3).sum()) / r_r2_n) - (grp_gt["empty_sit_resid_sum"].transform(lambda s: s.rolling(10, min_periods=3).sum()) / r_emp_n)
game_trends_pd["game_sign_vs_1b3b_sit_delta_w_roll10"] = (grp_gt["r2_sit_resid_sum"].transform(lambda s: s.rolling(10, min_periods=3).sum()) / r_r2_n) - (grp_gt["r1b3b_sit_resid_sum"].transform(lambda s: s.rolling(10, min_periods=3).sum()) / r_r1_n)

out_gt = OUTPUT_DIR / "catcher_game_trends"
game_trends_pd.to_parquet(f"{out_gt}.parquet", index=False)
game_trends_pd.to_csv(f"{out_gt}.csv", index=False)
game_trends_pd.to_excel(f"{out_gt}.xlsx", index=False, sheet_name="catcher_game_trends")
print(f"Saved {len(game_trends_pd):,} catcher-game trend rows.")

# Opponent Leaderboard & Opponent Coverage Audit (Avenue 4.3C)
schedule_path = REFERENCE_DIR / "official_schedule.json" if (REFERENCE_DIR / "official_schedule.json").exists() else OUTPUT_DIR / "official_schedule.json"
teams_path = REFERENCE_DIR / "official_teams.json" if (REFERENCE_DIR / "official_teams.json").exists() else OUTPUT_DIR / "official_teams.json"
schedule = pd.read_json(schedule_path).drop_duplicates("game_pk")
teams = {t["id"]: t["abbreviation"] for t in json.loads(teams_path.read_text())}
for side in ["official_home", "official_away"]:
    schedule[side] = schedule[side].map(teams)
df_clubs = full_gt_pl.join(pl.from_pandas(schedule[["game_pk", "official_home", "official_away"]]), on="game_pk", how="left", validate="m:1")
df_clubs = df_clubs.with_columns(pl.when((pl.col("li_match") == "exact") & (pl.col("top") == 1)).then(pl.col("official_away")).when((pl.col("li_match") == "exact") & (pl.col("top") == 0)).then(pl.col("official_home")).otherwise(None).alias("batting_club"))

opponent_scope = (df_pl.select("pitcher_id", "season", "game_pk", "game_date").drop_nulls().unique().sort(["pitcher_id", "season", "game_pk", "game_date"]))
scope_id = sha256(opponent_scope.write_csv().encode()).hexdigest()
log_path = OUTPUT_DIR / f"mlb_pitcher_game_opponents_{scope_id}.parquet"
if not log_path.exists():
    pairs = opponent_scope.select("pitcher_id", "season").unique().to_pandas()
    batches = [(yr, sorted(group.pitcher_id.astype(int))[i:i + 20]) for yr, group in pairs.groupby("season") for i in range(0, len(group), 20)]

    def fetch_logs(batch):
        yr, ids = batch
        params = {"personIds": ",".join(map(str, ids)),
                  "hydrate": f"stats(group=[pitching],type=[gameLog],season={yr})",
                  "fields": "people,id,stats,splits,season,game,gamePk,opponent"}
        url = "https://statsapi.mlb.com/api/v1/people?" + urlencode(params)
        payload = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "4", "--max-time", "60", url]))
        rows = []
        for person in payload["people"]:
            for series in person.get("stats", []):
                for split in series.get("splits", []):
                    if str(split["season"]) == str(yr):
                        rows.append((person["id"], split["game"]["gamePk"], split["opponent"]["id"]))
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        logs = pd.DataFrame([r for rows in pool.map(fetch_logs, batches) for r in rows], columns=["pitcher_id", "game_pk", "opponent_id"]).drop_duplicates()
    logs.to_parquet(log_path.with_suffix(".tmp"), index=False)
    log_path.with_suffix(".tmp").replace(log_path)

logs = pd.read_parquet(log_path)
logs["mlb_opponent"] = logs.opponent_id.map(teams)
df_clubs = df_clubs.rename({"batting_club": "exact_club"}).join(
    pl.from_pandas(logs[["pitcher_id", "game_pk", "mlb_opponent"]]), on=["pitcher_id", "game_pk"], how="left", validate="m:1"
)
keys = ["game_pk", "pitcher_id"]
df_clubs = df_clubs.with_columns(
    pl.when(pl.col("exact_club").drop_nulls().n_unique().over(keys) == 1)
      .then(pl.col("exact_club").drop_nulls().first().over(keys)).alias("pitcher_game_club")
)
df_clubs = df_clubs.with_columns(
    pl.coalesce("mlb_opponent", "pitcher_game_club").alias("batting_club"),
    pl.when(pl.col("mlb_opponent").is_not_null()).then(pl.lit("MLB pitching game log"))
      .when(pl.col("pitcher_game_club").is_not_null()).then(pl.lit("unanimous exact pitcher/game"))
      .otherwise(pl.lit("unresolved")).alias("source"),
)

# Finding 5: Export opponent_coverage.csv auditing opponent attribution coverage
opponent_coverage_df = (
    df_clubs.group_by(["season", "batting_club"])
    .agg([
        pl.len().alias("eligible_pitches"),
        pl.col("game_pk").n_unique().alias("eligible_games"),
        pl.col("runner_on_2nd").sum().alias("r2_pitches"),
        (pl.col("source") == "MLB pitching game log").sum().alias("mlb_gamelog_pitches"),
        (pl.col("source") == "unanimous exact pitcher/game").sum().alias("exact_fallback_pitches"),
        (pl.col("source") == "unresolved").sum().alias("unresolved_pitches"),
        pl.col("exact_club").is_not_null().mean().alias("exact_pitch_level_rate"),
    ])
    .with_columns([
        (pl.col("mlb_gamelog_pitches") / pl.col("eligible_pitches")).alias("mlb_gamelog_rate"),
        ((pl.col("mlb_gamelog_pitches") + pl.col("exact_fallback_pitches")) / pl.col("eligible_pitches")).alias("resolved_rate"),
    ])
    .sort(["season", "batting_club"])
    .to_pandas()
)
opponent_coverage_df.to_csv(FINAL_DIR / "opponent_coverage.csv", index=False)
print("Saved opponent_coverage.csv.")


def rank_clubs(frame):
    r2_clubs = frame.filter((pl.col("regime") == "runner_on_2nd") & pl.col("batting_club").is_not_null()).with_columns(
        (pl.col("battery_residual_fps_full") - pl.col("battery_residual_fps_full").mean().over(["catcher_id", "season"])).alias("demeaned_r2_resid")
    ).select(["game_pk", "batting_club", "battery_residual_fps_full", "demeaned_r2_resid"]).to_pandas()
    club_rows = []
    for clb, grp in r2_clubs.groupby("batting_club"):
        if len(grp) < CFG.min_club_r2_pitches:
            continue
        ga = grp.groupby("game_pk")["demeaned_r2_resid"].agg(["count", "sum"])
        mg, nt, mu_e = len(ga), len(grp), float(grp["demeaned_r2_resid"].mean())
        var_cl = float((mg / max(1, mg - 1)) * ((ga["sum"] - ga["count"] * mu_e) ** 2).sum() / (nt ** 2))
        club_rows.append({"batting_club": clb, "r2_pitches": int(nt), "r2_games": int(mg), "raw_r2_resid_fps": float(grp["battery_residual_fps_full"].mean()), "effect": mu_e, "sampling_variance": max(var_cl, 1e-8)})
    return eb_stabilize(pd.DataFrame(club_rows)).sort_values("eb_effect", ascending=False).reset_index(drop=True)


leaderboard_df = rank_clubs(df_clubs)
exact_board = rank_clubs(df_clubs.with_columns(pl.col("exact_club").alias("batting_club")))
exact_board["exact_only_rank"] = np.arange(1, len(exact_board) + 1)
leaderboard_df = leaderboard_df.merge(exact_board[["batting_club", "exact_only_rank", "eb_effect", "r2_pitches"]].rename(columns={"eb_effect": "exact_only_eb_effect", "r2_pitches": "exact_only_pitches"}), on="batting_club", validate="1:1")
leaderboard_df.insert(0, "rank", np.arange(1, len(leaderboard_df) + 1))
leaderboard_df.to_csv(FINAL_DIR / "opponent_sign_threat_leaderboard.csv", index=False)
assert len(leaderboard_df) == 30
print("Saved opponent_sign_threat_leaderboard.csv (30 clubs).")


# =============================================================================
# 4. Camera Optics Audit (Avenue 4.4) & Two-Strike / Blind-Spot Audit (Avenue 4.5)
# =============================================================================
cp_all = pl.concat([
    pl.read_csv(hf_hub_download("tomdoyo/open-command", f"{yr}/camera_poses.csv.gz", repo_type="dataset"), columns=["play_id", "game_pk", "park", "Cx", "Cz", "f_px", "reproj_px"])
    for yr in (2024, 2025, 2026)
]).unique(subset=["play_id"])

oh_cam = (
    df_pl.select(["pitch_id", "game_pk", "season", "catcher_id", "pitcher_id", "base_empty", "glove_velo_fps", "movement_eligible"])
    .join(cp_all.select(["play_id", "park", "Cx", "Cz", "f_px", "reproj_px"]), left_on="pitch_id", right_on="play_id", how="left")
    .join(pbp_all.select(["play_id", "home_team"]), left_on="pitch_id", right_on="play_id", how="left")
    .with_columns([
        pl.coalesce([pl.col("park"), pl.col("home_team")]).alias("park_resolved"),
        (~pl.col("movement_eligible")).alias("missing_movement"),
        pl.col("Cx").is_null().alias("camera_pose_null"),
    ])
)
emp_cam = oh_cam.filter(pl.col("movement_eligible") & (pl.col("base_empty") == 1)).with_columns((pl.col("glove_velo_fps") - pl.col("glove_velo_fps").mean().over(["catcher_id", "season"])).alias("within_cs_dev"))
audit_df = (
    oh_cam.group_by(["season", "park_resolved"]).agg([pl.len().alias("n_pitches"), pl.col("movement_eligible").sum().alias("n_eligible"), pl.col("missing_movement").mean().alias("missing_movement_rate"), pl.col("camera_pose_null").mean().alias("camera_pose_null_rate"), pl.col("Cx").median().alias("median_Cx_ft"), pl.col("Cz").median().alias("median_Cz_ft"), pl.col("f_px").median().alias("median_f_px"), pl.col("reproj_px").median().alias("median_reproj_px")])
    .join(emp_cam.group_by(["season", "park_resolved"]).agg([pl.len().alias("n_empty_eligible"), pl.col("glove_velo_fps").mean().alias("raw_empty_velo_fps"), pl.col("within_cs_dev").mean().alias("within_catcher_season_deviation_fps")]), on=["season", "park_resolved"], how="left")
    .sort(["season", "missing_movement_rate"]).to_pandas().rename(columns={"park_resolved": "park"})
)
audit_df.to_csv(FINAL_DIR / "ballpark_camera_audit.csv", index=False)
print("Saved ballpark_camera_audit.csv.")

df_2d = pd.read_parquet(OUTPUT_DIR / "opendecoy_kinematics_2d.parquet")
df_abs = df_2d.copy()
df_abs["two_strike"] = (df_abs["strikes"] == 2).astype(int)
abs_metrics = ["median_z_in", "vert_path_in", "net_dz_in", "late_dz_in", "horiz_to_vert_ratio"]
did_rows = []
for ycol in abs_metrics:
    sub = df_abs.dropna(subset=[ycol, "catcher_id", "game_pk"]).copy()
    mod = smf.ols(f"{ycol} ~ C(season) * two_strike + C(catcher_id)", data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["game_pk"]})
    did_rows.append({"Outcome": ycol, "N": len(sub), "2025 Main": mod.params["C(season)[T.2025]"], "2026 Main": mod.params["C(season)[T.2026]"], "2026 x two strikes": mod.params["C(season)[T.2026]:two_strike"], "p (interaction)": mod.pvalues["C(season)[T.2026]:two_strike"]})
    del mod, sub
    _ = gc.collect()
print("=== Avenue 4.5A: Season-by-Count Interaction ===")
print(pd.DataFrame(did_rows).round(4).to_string(index=False))

# Finding 3: Raw <year>/raw/gloveball_tracks blind-spot coverage audit across ALL pitches in inspected games
all_cohort_games = sorted(
    set(df_pl.select(["season", "game_pk"]).drop_nulls().unique().iter_rows())
)
inspected_games = sorted(set(df_abs[["season", "game_pk"]].itertuples(index=False, name=None)))
inspected_game_set = set(inspected_games)
inspected_games_pl = pl.DataFrame(
    [{"season": int(yr), "game_pk": int(gpk)} for yr, gpk in inspected_game_set],
    schema={"season": pl.Int32, "game_pk": df_pl.schema["game_pk"]},
)

# Full pitch denominator for the 1,073 inspected games (includes pitches that failed/fell outside 2D filter)
abs_meta = df_abs[["pitch_id", "regime", "two_strike"]].drop_duplicates("pitch_id").copy()
abs_meta["pitch_id"] = abs_meta["pitch_id"].astype(str)
abs_meta["in_2d_sample"] = True

sample_pitch_meta = (
    df_pl.join(inspected_games_pl, on=["season", "game_pk"], how="semi")
    .select(["pitch_id", "game_pk", "season", "strikes", "movement_eligible"])
    .to_pandas()
)
sample_pitch_meta["pitch_id"] = sample_pitch_meta["pitch_id"].astype(str)
sample_pitch_meta = sample_pitch_meta.merge(abs_meta, on="pitch_id", how="left")
sample_pitch_meta["in_2d_sample"] = sample_pitch_meta["in_2d_sample"].fillna(False).astype(bool)
sample_pitch_meta["two_strike"] = np.where(
    sample_pitch_meta["two_strike"].notna(),
    sample_pitch_meta["two_strike"],
    np.where(sample_pitch_meta["strikes"].notna(), (sample_pitch_meta["strikes"] == 2).astype(float), np.nan),
)
sample_pitch_meta = sample_pitch_meta.drop(columns=["strikes"])
inspected_pid_set = set(sample_pitch_meta["pitch_id"])

PIXEL_COORD_CANDIDATES = (
    ("glove_center_x", "glove_center_y"),
    ("glove_x_px", "glove_y_px"),
    ("x_px", "y_px"),
    ("u", "v"),
    ("cx", "cy"),
    ("glove_x", "glove_y"),
    ("bbox_x1", "bbox_y1"),
    ("x1", "y1"),
    ("x", "y"),
)


def _is_not_found_err(exc: Exception) -> bool:
    """True only when the file genuinely does not exist at PINNED_REVISION (never for offline cache misses)."""
    if isinstance(exc, EntryNotFoundError):
        return True
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None) == 404


api = HfApi()
repo_files_by_game: dict[tuple[int, int], str] = {}
listing_error_msg: str | None = None
inspected_seasons = sorted({yr for yr, _ in inspected_games})

try:
    all_repo_files = api.list_repo_files(
        "tomdoyo/open-command",
        repo_type="dataset",
        revision=PINNED_REVISION,
    )
    for yr in inspected_seasons:
        prefix = f"{yr}/raw/gloveball_tracks/"
        for repo_path in all_repo_files:
            if not repo_path.startswith(prefix):
                continue
            fname = Path(repo_path).name
            stem = fname.split(".")[0]
            if stem.isdigit():
                gpk = int(stem)
                prev = repo_files_by_game.get((yr, gpk))
                if prev is None or repo_path.endswith(".parquet"):
                    repo_files_by_game[(yr, gpk)] = repo_path
except Exception as exc:
    listing_error_msg = f"{type(exc).__name__}: {exc}"
    print(f"[WARNING] Raw-track repo file listing failed: {listing_error_msg}")

track_pitch_rows = []
track_game_status = []

for yr, gpk in all_cohort_games:
    if (yr, gpk) not in inspected_game_set:
        track_game_status.append({
            "season": yr, "game_pk": gpk, "gloveball_tracks_status": "uninspected",
            "detail": "not_in_2d_kinematics_sample",
        })
        continue

    tfp = None
    track_file = repo_files_by_game.get((yr, gpk))

    if listing_error_msg is not None:
        for ext in (".parquet", ".csv.gz", ".csv"):
            cand = f"{yr}/raw/gloveball_tracks/{gpk}{ext}"
            try:
                tfp = hf_hub_download("tomdoyo/open-command", cand, repo_type="dataset", local_files_only=True)
                track_file = cand
                break
            except Exception:
                continue
        if tfp is None:
            track_game_status.append({
                "season": yr, "game_pk": gpk, "gloveball_tracks_status": "listing_error",
                "detail": listing_error_msg,
            })
            continue
    else:
        if track_file is None:
            track_game_status.append({
                "season": yr, "game_pk": gpk, "gloveball_tracks_status": "file_absent",
                "detail": f"{yr}/raw/gloveball_tracks/{gpk}.*",
            })
            continue
        try:
            tfp = hf_hub_download("tomdoyo/open-command", track_file, repo_type="dataset")
        except Exception as exc:
            st = "file_absent" if _is_not_found_err(exc) else "request_or_read_error"
            track_game_status.append({
                "season": yr, "game_pk": gpk, "gloveball_tracks_status": st,
                "detail": f"{type(exc).__name__}: {exc}",
            })
            continue

    try:
        tdf = pd.read_parquet(tfp) if str(track_file).endswith(".parquet") else pd.read_csv(tfp)
    except Exception as exc:
        track_game_status.append({
            "season": yr, "game_pk": gpk, "gloveball_tracks_status": "request_or_read_error",
            "detail": f"{type(exc).__name__}: {exc}",
        })
        continue

    play_col = "play_id" if "play_id" in tdf.columns else ("pitch_id" if "pitch_id" in tdf.columns else None)
    rel_col = "release_s_hint" if "release_s_hint" in tdf.columns else ("release_s" if "release_s" in tdf.columns else None)
    coord_pair = next(((a, b) for a, b in PIXEL_COORD_CANDIDATES if a in tdf.columns and b in tdf.columns), None)
    has_frame_fps = {"frame_idx", "fps"}.issubset(tdf.columns)
    time_col = "t_s" if "t_s" in tdf.columns else ("time_s" if "time_s" in tdf.columns else None)

    if play_col is None or rel_col is None or coord_pair is None or (not has_frame_fps and time_col is None):
        track_game_status.append({
            "season": yr, "game_pk": gpk, "gloveball_tracks_status": "schema_mismatch",
            "detail": ",".join(map(str, tdf.columns[:12])),
        })
        continue

    track_game_status.append({
        "season": yr, "game_pk": gpk, "gloveball_tracks_status": "ok",
        "detail": f"{rel_col};{coord_pair[0]},{coord_pair[1]}",
    })

    tdf[play_col] = tdf[play_col].astype(str)
    sub_t = tdf[tdf[play_col].isin(inspected_pid_set)].copy()
    if sub_t.empty:
        continue

    num_cols = [rel_col, coord_pair[0], coord_pair[1]] + (["frame_idx", "fps"] if has_frame_fps else [time_col])
    for col in num_cols:
        sub_t[col] = pd.to_numeric(sub_t[col], errors="coerce")
    sub_t = sub_t.dropna(subset=num_cols)
    if has_frame_fps:
        sub_t = sub_t[sub_t["fps"] > 0]
    sub_t = sub_t[np.isfinite(sub_t[coord_pair[0]]) & np.isfinite(sub_t[coord_pair[1]])]
    if sub_t.empty:
        continue

    raw_t_s = (sub_t["frame_idx"] / sub_t["fps"]) if has_frame_fps else sub_t[time_col]
    sub_t["t_rel_s"] = raw_t_s - sub_t[rel_col]
    sub_t["in_setup"] = (sub_t["t_rel_s"] >= -1.50) & (sub_t["t_rel_s"] <= -0.25)
    sub_t["in_release_gap"] = (sub_t["t_rel_s"] > -0.25) & (sub_t["t_rel_s"] <= 0.00)
    sub_t["in_post_release"] = (sub_t["t_rel_s"] > 0.00) & (sub_t["t_rel_s"] <= 0.45)

    agg_t = (
        sub_t.groupby(play_col, sort=False)
        .agg(
            total_det_frames=("t_rel_s", "count"),
            setup_frames=("in_setup", "sum"),
            release_gap_frames=("in_release_gap", "sum"),
            post_release_frames=("in_post_release", "sum"),
            last_track_t_s=("t_rel_s", "max"),
        )
        .reset_index()
        .rename(columns={play_col: "pitch_id"})
    )
    track_pitch_rows.append(agg_t)

game_status_df = pd.DataFrame(track_game_status)
game_status_df.to_csv(FINAL_DIR / "gloveball_tracks_game_audit.csv", index=False)
print("=== Avenue 4.5B: Raw gloveball_tracks Blind-Spot Audit ===")
print(game_status_df["gloveball_tracks_status"].value_counts().to_string())

inspected_pitch_df = sample_pitch_meta.merge(
    game_status_df[["season", "game_pk", "gloveball_tracks_status"]],
    on=["season", "game_pk"],
    how="left",
)
if track_pitch_rows:
    inspected_pitch_df = inspected_pitch_df.merge(pd.concat(track_pitch_rows, ignore_index=True), on="pitch_id", how="left")
else:
    for c in ["total_det_frames", "setup_frames", "release_gap_frames", "post_release_frames"]:
        inspected_pitch_df[c] = 0
    inspected_pitch_df["last_track_t_s"] = np.nan

for c in ["total_det_frames", "setup_frames", "release_gap_frames", "post_release_frames"]:
    inspected_pitch_df[c] = inspected_pitch_df[c].fillna(0).astype(int)

inspected_pitch_df["pitch_track_status"] = np.where(
    inspected_pitch_df["gloveball_tracks_status"] != "ok",
    inspected_pitch_df["gloveball_tracks_status"],
    np.where(inspected_pitch_df["total_det_frames"] > 0, "ok", "zero_detections"),
)

uninspected_pitch_df = (
    df_pl.join(inspected_games_pl, on=["season", "game_pk"], how="anti")
    .select(["pitch_id", "game_pk", "season", "movement_eligible"])
    .to_pandas()
    .assign(
        regime=np.nan,
        two_strike=np.nan,
        in_2d_sample=False,
        gloveball_tracks_status="uninspected",
        total_det_frames=0,
        setup_frames=0,
        release_gap_frames=0,
        post_release_frames=0,
        last_track_t_s=np.nan,
        pitch_track_status="uninspected",
    )
)
pitch_track_df = pd.concat([inspected_pitch_df, uninspected_pitch_df[inspected_pitch_df.columns]], ignore_index=True)
assert len(pitch_track_df) == len(df_pl), f"Pitch audit denominator mismatch: {len(pitch_track_df)} vs {len(df_pl)}"

print("Pitch-level raw-track status counts (all 1,999,231 pitches):")
print(pitch_track_df["pitch_track_status"].value_counts().to_string())

if (pitch_track_df["pitch_track_status"] == "ok").any():
    ok_p = pitch_track_df[pitch_track_df["pitch_track_status"].isin(["ok", "zero_detections"])].copy()
    ok_p["has_any_track"] = (ok_p["total_det_frames"] > 0).astype(int)
    ok_p["has_setup_track"] = (ok_p["setup_frames"] > 0).astype(int)
    ok_p["has_release_gap_track"] = (ok_p["release_gap_frames"] > 0).astype(int)
    ok_p["has_post_release_track"] = (ok_p["post_release_frames"] > 0).astype(int)

    def _agg_blindspot(df_sub: pd.DataFrame, cohort_label: str) -> pd.DataFrame:
        return (
            df_sub.groupby(["season", "two_strike"], as_index=False)
            .agg(
                n_pitches=("pitch_id", "count"),
                any_detection_rate=("has_any_track", "mean"),
                setup_coverage_rate=("has_setup_track", "mean"),
                release_gap_coverage_rate=("has_release_gap_track", "mean"),
                post_release_coverage_rate=("has_post_release_track", "mean"),
                mean_setup_frames=("setup_frames", "mean"),
                mean_release_gap_frames=("release_gap_frames", "mean"),
                mean_post_release_frames=("post_release_frames", "mean"),
                median_last_track_t_s=("last_track_t_s", "median"),
            )
            .assign(audit_cohort=cohort_label)
        )

    blindspot_summary = pd.concat(
        [
            _agg_blindspot(ok_p, "all_inspected_game_pitches"),
            _agg_blindspot(ok_p[ok_p["in_2d_sample"]], "2d_kinematics_sample_only"),
        ],
        ignore_index=True,
    )
    cols = ["audit_cohort"] + [c for c in blindspot_summary.columns if c != "audit_cohort"]
    blindspot_summary = blindspot_summary[cols]
    blindspot_summary.to_csv(FINAL_DIR / "gloveball_blindspot_audit.csv", index=False)
    print(blindspot_summary.round(4).to_string(index=False))
else:
    game_status_df.to_csv(FINAL_DIR / "gloveball_blindspot_audit.csv", index=False)
    print(f"No inspectable raw gloveball_tracks files loaded across {len(inspected_game_set):,} inspected games; exported game-level status audit.")