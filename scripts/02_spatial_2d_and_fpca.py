#!/usr/bin/env python3
"""
02_spatial_2d_and_fpca.py

Part 2 of Catcher Glove Movement & Base Occupancy Analysis:
- Cache-first 2D spatial tracking extraction on Script 01's reserved spatial split
- Honest exclusion & frame-rate audit (distinguishing uninspected, uncached, and zero-frame games)
- Functional PCA (FPCA) on setup-anchored [-1.50, -0.26] s waveforms
- Deterministic 4-arm unseen eval games 2D benchmark + paired game-bootstrap AP gain
- Requires Script 01 outputs in OUTPUT_DIR.
"""

import os
import warnings

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore", message=".*IProgress not found.*")

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from huggingface_hub import hf_hub_download as download_dataset_file
from huggingface_hub import try_to_load_from_cache, _CACHED_NO_EXIST
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError, HfHubHTTPError
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

HF_REPO_ID = "tomdoyo/open-command"
HF_REVISION = "06c0e0e5b441e8541b69a564e7dc9b5f39b9031d"
ALLOW_HF_DOWNLOAD = os.environ.get("ALLOW_HF_DOWNLOAD", "0") == "1"

hf_hub_download = partial(download_dataset_file, revision=HF_REVISION)


def resolve_data_dir(filename: str = "pitches_2024_2026_onehot.csv") -> Path:
    """Locate the project data directory via env var or repo-relative paths."""
    for env_var in ("OPENDECOY_DATA_DIR", "DODGERS_DATA_DIR"):
        env_dir = os.environ.get(env_var)
        if env_dir:
            candidate = Path(env_dir).expanduser().resolve()
            if (candidate / filename).is_file():
                return candidate
            raise FileNotFoundError(f"{env_var}={candidate} does not contain '{filename}'.")

    cwd = Path.cwd().resolve()
    repo_root = Path(__file__).resolve().parents[1]
    for base in [cwd, *cwd.parents, repo_root]:
        for sub in [base / "data", base / "Data", base]:
            if (sub / filename).is_file():
                return sub
    raise FileNotFoundError(f"Could not locate '{filename}'.")


@dataclass(frozen=True)
class SpatialConfig:
    seed: int = 42
    window_2d: Tuple[float, float] = (-2.0, -0.25)
    early_window_2d: Tuple[float, float] = (-1.5, -0.8)
    late_window_2d: Tuple[float, float] = (-0.8, -0.25)
    max_speed_gap_s: float = 0.10
    max_step_speed_in_s: float = 180.0
    reversal_min_delta_in: float = 0.25
    fpca_t_min: float = -1.50
    fpca_t_max: float = -0.26
    fpca_grid_points: int = 32
    fpca_clamp_margin_s: float = 0.12
    fpca_min_frames: int = 20
    fpca_max_gap_s: float = 0.25
    fpca_min_supported_points: int = 24
    fpca_n_components: int = 6
    fpca_bootstrap_draws: int = 1000
    lof_max_train: int = 50_000
    max_workers: int = min(8, max(1, (os.cpu_count() or 4) - 1))


CFG = SpatialConfig()
REGIME_ORDER = ["bases_empty", "runners_1b_3b", "runner_on_2nd"]
DATA_DIR = resolve_data_dir()
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(
    os.environ.get("OPENDECOY_OUTPUT_DIR")
    or os.environ.get("DODGERS_OUTPUT_DIR")
    or str(REPO_ROOT / "outputs" / "catcher_analysis")
).expanduser().resolve()
FINAL_DIR = OUTPUT_DIR / "final_deliverables"
FIG_DIR = FINAL_DIR / "figures"
FINAL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120

OPEND_14F = [
    "median_x_in", "median_z_in", "range_x_in", "range_z_in",
    "net_dx_in", "net_dz_in", "observed_path_in", "mean_speed_in_s",
    "p90_speed_in_s", "max_speed_in_s", "stationary_time_fraction",
    "peak_speed_time_s", "late_dx_in", "late_dz_in",
]
FEINT_2D_FEATURES = [
    "horiz_path_in", "horiz_to_vert_ratio", "x_reversals",
    "late_dx_in", "late_break_velo_fps", "late_to_early_ratio", "battery_residual_fps_full",
]
T_GRID_FPCA = np.linspace(CFG.fpca_t_min, CFG.fpca_t_max, CFG.fpca_grid_points)


def orient_directional_score(raw_anom: np.ndarray, bat_res: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw_anom, dtype=float)
    rmin = float(raw.min())
    return np.where(np.asarray(bat_res, dtype=float) > 0.0, raw - rmin + 1.0, -(raw - rmin))


def extract_2d_and_waveform(grp: pd.DataFrame) -> dict:
    req = ["frame_idx", "fps", "release_s", "x_in", "z_in"]
    if not set(req).issubset(grp.columns):
        return {"status_2d": "missing_cols"}
    g = grp[req].apply(pd.to_numeric, errors="coerce")
    fps_vals, rel_vals = g["fps"].dropna().unique(), g["release_s"].dropna().unique()
    if len(fps_vals) != 1 or len(rel_vals) != 1 or fps_vals[0] <= 0:
        return {"status_2d": "inconsistent_timing"}
    g = g[np.isfinite(g).all(axis=1)].sort_values("frame_idx")
    if g["frame_idx"].duplicated().any():
        return {"status_2d": "duplicate_frames"}

    t_all = g["frame_idx"].to_numpy() / float(fps_vals[0]) - float(rel_vals[0])
    x_all, z_all = g["x_in"].to_numpy(), g["z_in"].to_numpy()

    win = (t_all >= CFG.window_2d[0] - 1e-9) & (t_all <= CFG.window_2d[1] + 1e-9)
    t, x, z = t_all[win], x_all[win], z_all[win]
    if len(t) < 10 or (t[-1] - t[0]) < 1.0 or np.diff(t).max() > 0.25:
        return {"status_2d": "insufficient_coverage"}

    dt, dx, dz = np.diff(t), np.diff(x), np.diff(z)
    ds = np.hypot(dx, dz)
    adj = (dt > 0) & (dt <= CFG.max_speed_gap_s)
    if not adj.any():
        return {"status_2d": "no_adjacent_frames"}
    speed_in_s = ds[adj] / dt[adj]
    if (speed_in_s > CFG.max_step_speed_in_s).any():
        return {"status_2d": "implausible_step_speed"}

    dur = dt[adj]
    peak_idx = int(np.flatnonzero(adj)[np.argmax(speed_in_s)])
    late = (t >= CFG.late_window_2d[0] - 1e-9) & (t <= CFG.late_window_2d[1] + 1e-9)
    late_ok = int(late.sum()) >= 3 and np.ptp(t[late]) >= 0.20
    dx_sig = dx[adj][np.abs(dx[adj]) > CFG.reversal_min_delta_in]
    x_reversals = int((np.diff(np.sign(dx_sig)) != 0).sum()) if len(dx_sig) >= 2 else 0

    early = (t >= CFG.early_window_2d[0] - 1e-9) & (t < CFG.early_window_2d[1])
    early_spd = np.nan
    if int(early.sum()) >= 4:
        e_dt = np.diff(t[early])
        e_adj = (e_dt > 0) & (e_dt <= CFG.max_speed_gap_s)
        if e_adj.any():
            early_spd = float(np.hypot(np.diff(x[early]), np.diff(z[early]))[e_adj].sum() / e_dt[e_adj].sum() / 12.0)

    late_spd = np.nan
    if late_ok:
        l_dt = np.diff(t[late])
        l_adj = (l_dt > 0) & (l_dt <= CFG.max_speed_gap_s)
        if l_adj.any():
            late_spd = float(np.hypot(np.diff(x[late]), np.diff(z[late]))[l_adj].sum() / l_dt[l_adj].sum() / 12.0)

    fw = (t_all >= CFG.fpca_t_min - CFG.fpca_clamp_margin_s) & (t_all <= CFG.fpca_t_max + CFG.fpca_clamp_margin_s)
    tw, xw, zw = t_all[fw], x_all[fw], z_all[fw]
    if len(tw):
        nearest = np.abs(T_GRID_FPCA[:, None] - tw).min(axis=1)
        supported = ((nearest <= 0.5 / fps_vals[0] + 1e-9)
                     & (T_GRID_FPCA >= tw[0]) & (T_GRID_FPCA <= tw[-1]))
    else:
        nearest = np.full(len(T_GRID_FPCA), np.nan)
        supported = np.zeros(len(T_GRID_FPCA), dtype=bool)
    n_supported = int(supported.sum())

    wf_ok = False
    wave_vec, deriv_vec = None, None
    if (
        len(tw) >= CFG.fpca_min_frames
        and n_supported >= CFG.fpca_min_supported_points
        and tw[0] <= T_GRID_FPCA[0]
        and tw[-1] >= T_GRID_FPCA[-1]
        and float(np.diff(tw).max()) <= CFG.fpca_max_gap_s
    ):
        xg = np.interp(T_GRID_FPCA, tw, xw)
        zg = np.interp(T_GRID_FPCA, tw, zw)
        dx_c, dz_c = xg - xg[0], zg - zg[0]
        dt_g = float(T_GRID_FPCA[1] - T_GRID_FPCA[0])
        wave_vec = np.concatenate([dx_c, dz_c]).astype(np.float32)
        deriv_vec = np.concatenate([np.diff(dx_c) / dt_g, np.diff(dz_c) / dt_g]).astype(np.float32)
        wf_ok = True

    horiz_path, vert_path = float(np.abs(dx[adj]).sum()), float(np.abs(dz[adj]).sum())
    return {
        "status_2d": "eligible", "fps_pitch": float(fps_vals[0]),
        "median_x_in": float(np.median(x)), "median_z_in": float(np.median(z)),
        "range_x_in": float(np.ptp(x)), "range_z_in": float(np.ptp(z)),
        "net_dx_in": float(x[-1] - x[0]), "net_dz_in": float(z[-1] - z[0]),
        "observed_path_in": float(ds[adj].sum()), "mean_speed_in_s": float(ds[adj].sum() / dur.sum()),
        "p90_speed_in_s": float(np.quantile(speed_in_s, 0.90)), "max_speed_in_s": float(speed_in_s.max()),
        "stationary_time_fraction": float(dur[speed_in_s <= 3.0].sum() / dur.sum()),
        "peak_speed_time_s": float((t[peak_idx] + t[peak_idx + 1]) / 2.0),
        "late_dx_in": float(x[late][-1] - x[late][0]) if late_ok else np.nan,
        "late_dz_in": float(z[late][-1] - z[late][0]) if late_ok else np.nan,
        "horiz_path_in": horiz_path, "vert_path_in": vert_path,
        "horiz_to_vert_ratio": horiz_path / max(0.5, vert_path),
        "net_lat_disp_in": float(np.abs(x[-1] - x[0])), "net_vert_disp_in": float(np.abs(z[-1] - z[0])),
        "x_reversals": x_reversals, "early_setup_velo_fps": early_spd, "late_break_velo_fps": late_spd,
        "late_to_early_ratio": float(late_spd / max(0.25, early_spd)) if np.isfinite(late_spd) and np.isfinite(early_spd) else np.nan,
        "wf_ok": wf_ok, "wave_first_s": tw[0] if len(tw) else np.nan, "wave_last_s": tw[-1] if len(tw) else np.nan,
        "wave_max_gap_s": np.diff(tw).max() if len(tw) > 1 else np.nan,
        "wave_supported_grid_mask": "".join("1" if v else "0" for v in supported),
        "wave_supported_grid_points": n_supported,
        "wave_max_nearest_detection_ms": float(1000 * nearest.max()),
        "wave_vec": wave_vec, "deriv_vec": deriv_vec,
    }


def _resolve_game_file(yr: int, gpk: int) -> Tuple[str, str]:
    filename = f"{yr}/glove_locations/{gpk}.csv.gz"
    cached = try_to_load_from_cache(HF_REPO_ID, filename, repo_type="dataset", revision=HF_REVISION)
    if isinstance(cached, str) and Path(cached).is_file():
        return cached, "loaded"
    if cached is _CACHED_NO_EXIST:
        return "", "absent_at_revision"
    if not ALLOW_HF_DOWNLOAD:
        return "", "not_in_local_cache"
    try:
        fp = hf_hub_download(HF_REPO_ID, filename, repo_type="dataset")
        return fp, "loaded"
    except EntryNotFoundError:
        return "", "absent_at_revision"
    except (LocalEntryNotFoundError, HfHubHTTPError, OSError):
        return "", "download_or_cache_error"


def _process_single_game(args):
    yr, gpk, game_pids = args
    fp, file_status = _resolve_game_file(yr, gpk)
    if file_status != "loaded":
        return yr, gpk, file_status, [], {}, None

    try:
        gdf = pd.read_csv(fp)
    except Exception:
        return yr, gpk, "csv_read_error", [], {}, None

    required = {"x_in", "z_in", "fps", "frame_idx", "release_s"}
    if not required.issubset(gdf.columns) or not {"play_id", "pitch_id"}.intersection(gdf.columns):
        return yr, gpk, "invalid_csv_schema", [], {}, None

    play_col = "play_id" if "play_id" in gdf.columns else "pitch_id"
    gv = gdf.dropna(subset=["x_in", "z_in", "frame_idx", "fps", "release_s"]).copy()
    gv["t_aud"] = gv["frame_idx"] / gv["fps"] - gv["release_s"]
    gv["in_w10"] = (gv["t_aud"] >= -1.0) & (gv["t_aud"] <= 0.0)
    gl_stat = (
        gv.groupby(play_col, sort=True)
        .agg(fps=("fps", "first"), n_w10=("in_w10", "sum"))
        .reset_index()
        .rename(columns={play_col: "pitch_id"})
    )

    rows_g, status_g, wf_g = [], {}, {}
    gdf_h = gdf[gdf[play_col].isin(game_pids)]
    for pid, grp in gdf_h.groupby(play_col, sort=True):
        rec = extract_2d_and_waveform(grp)
        st = rec["status_2d"]
        status_g[st] = status_g.get(st, 0) + 1
        if st == "eligible":
            if rec["wf_ok"]:
                wf_g[pid] = (rec["wave_vec"], rec["deriv_vec"])
            rows_g.append({"pitch_id": pid, **{k: v for k, v in rec.items() if k not in ("wave_vec", "deriv_vec")}})

    return yr, gpk, "loaded", rows_g, status_g, wf_g, gl_stat


def main():
    # 1. Load ONLY Script 01's reserved spatial split (strictly disjoint from dev/holdout)
    spatial_path = OUTPUT_DIR / "spatial_scored.parquet"
    if not spatial_path.is_file():
        raise FileNotFoundError(f"Missing {spatial_path}. Run Script 01 first.")

    spatial = pd.read_parquet(spatial_path).sort_values(["season", "game_pk", "pitch_id"], kind="mergesort").reset_index(drop=True)
    holdout_path = OUTPUT_DIR / "holdout_scored.parquet"
    base_r2 = (
        float(pd.read_parquet(holdout_path, columns=["runner_on_2nd"])["runner_on_2nd"].mean())
        if holdout_path.is_file()
        else float(spatial["runner_on_2nd"].mean())
    )
    print(
        f"Loaded {len(spatial):,} reserved spatial pitches across {spatial['game_pk'].nunique():,} games "
        f"(ALLOW_HF_DOWNLOAD={ALLOW_HF_DOWNLOAD}, workers={CFG.max_workers})."
    )

    game_pid_groups = (
        spatial.groupby(["season", "game_pk"], sort=True)["pitch_id"]
        .apply(set)
        .to_dict()
    )
    tasks = [(int(yr), int(gpk), pids) for (yr, gpk), pids in sorted(game_pid_groups.items())]

    rows_2d, status_counts, wf_map, gl_spatial_stats, game_audit_rows = [], {}, {}, [], []
    with ProcessPoolExecutor(max_workers=CFG.max_workers) as ex:
        futures = [ex.submit(_process_single_game, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            yr, gpk, file_status = res[0], res[1], res[2]
            if file_status != "loaded":
                game_audit_rows.append({"season": yr, "game_pk": gpk, "file_status": file_status, "n_eligible_2d": 0})
            else:
                _, _, _, rows_g, status_g, wf_g, gl_stat = res
                game_audit_rows.append({"season": yr, "game_pk": gpk, "file_status": "loaded", "n_eligible_2d": len(rows_g)})
                rows_2d.extend(rows_g)
                for k, v in status_g.items():
                    status_counts[k] = status_counts.get(k, 0) + v
                wf_map.update(wf_g)
                gl_spatial_stats.append(gl_stat)
            if idx % 250 == 0 or idx == len(tasks):
                print(f"  Processed {idx:,}/{len(tasks):,} spatial games | 2D eligible: {len(rows_2d):,} | waveforms: {len(wf_map):,}")

    game_audit_df = pd.DataFrame(game_audit_rows).sort_values(["season", "game_pk"], kind="mergesort").reset_index(drop=True)
    print("Reserved Spatial Game File Status:")
    print(game_audit_df["file_status"].value_counts().to_string())

    if not rows_2d:
        raise RuntimeError("No 2D pitches extracted from local cache. Re-run with ALLOW_HF_DOWNLOAD=1 if needed.")

    # Deterministic sort before merge, FPCA, and detector fitting
    df_2d = (
        pd.DataFrame(rows_2d)
        .sort_values(["pitch_id"], kind="mergesort")
        .merge(spatial, on="pitch_id", how="inner")
        .sort_values(["season", "game_pk", "pitch_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    r2_2d_rate = float(df_2d["runner_on_2nd"].mean())
    print(
        f"Reserved Spatial 2D Extraction: {len(df_2d):,} eligible pitches | "
        f"R2={r2_2d_rate:.2%} vs Chronological Holdout {base_r2:.2%} | "
        f"fps=[{df_2d['fps_pitch'].min():.2f}, {df_2d['fps_pitch'].max():.2f}]"
    )
    print("2D Extraction Status Counts:", status_counts)

    # 2. Honest Full-Dataset Exclusion & Frame-Rate Audit
    df_pl = pl.read_csv(
        DATA_DIR / "pitches_2024_2026_onehot.csv",
        columns=["pitch_id", "game_pk", "game_date", "catcher_id", "pitcher_id", "glove_velo_fps"],
    ).with_columns([
        pl.col("game_date").str.slice(0, 4).cast(pl.Int32).alias("season"),
        (
            pl.col("glove_velo_fps").is_not_null() & pl.col("glove_velo_fps").is_finite() &
            (pl.col("glove_velo_fps") > 0.0) & (pl.col("glove_velo_fps") < 15.0) &
            pl.col("catcher_id").is_not_null() & pl.col("pitcher_id").is_not_null()
        ).alias("movement_eligible"),
    ])
    oh_elig_pl = df_pl.select(["pitch_id", "game_pk", "season", "glove_velo_fps", "movement_eligible"])

    inspected_games = set(game_audit_df["game_pk"].unique())
    loaded_games = set(game_audit_df.loc[game_audit_df["file_status"] == "loaded", "game_pk"])
    gl_sp_df = pd.concat(gl_spatial_stats, ignore_index=True) if gl_spatial_stats else pd.DataFrame(columns=["pitch_id", "fps", "n_w10"])

    aud_all = oh_elig_pl.to_pandas().merge(gl_sp_df, on="pitch_id", how="left")
    in_inspected = aud_all["game_pk"].isin(inspected_games)
    in_loaded = aud_all["game_pk"].isin(loaded_games)

    aud_all["fps_bucket"] = np.select(
        [
            ~in_inspected,
            in_inspected & ~in_loaded,
            aud_all["fps"].isna(),
            aud_all["fps"] < 45.0,
        ],
        [
            "uninspected_non_spatial_game",
            "spatial_file_absent_or_uncached",
            "no_gl_frames",
            "<45fps",
        ],
        default=">=45fps",
    )
    aud_all["w10_bucket"] = np.where(
        ~in_loaded,
        "not_inspected",
        np.where(aud_all["n_w10"].fillna(0) >= 23, ">=23_frames", "<23_frames"),
    )

    exclusion_summary = (
        aud_all.groupby(["season", "movement_eligible", "fps_bucket", "w10_bucket"], dropna=False)
        .size()
        .rename("n_pitches")
        .reset_index()
        .sort_values(["season", "movement_eligible", "fps_bucket", "w10_bucket"])
    )
    exclusion_summary.to_csv(FINAL_DIR / "spatial_exclusion_audit.csv", index=False)
    print("=== Full-Dataset Exclusion & Frame-Rate Audit ===")
    print(exclusion_summary.to_string(index=False))

    gstats = oh_elig_pl.group_by(["season", "game_pk"]).agg([
        pl.len().alias("n"),
        pl.col("movement_eligible").mean().alias("elig_rate"),
    ]).sort(["season", "elig_rate", "game_pk"])
    low_games = []
    for yr in (2024, 2025, 2026):
        for row in gstats.filter((pl.col("season") == yr) & (pl.col("elig_rate") == 0.0)).head(1).iter_rows(named=True):
            low_games.append((int(row["season"]), int(row["game_pk"])))
        for row in gstats.filter((pl.col("season") == yr) & (pl.col("elig_rate") > 0.0) & (pl.col("elig_rate") < 0.25)).head(5).iter_rows(named=True):
            low_games.append((int(row["season"]), int(row["game_pk"])))

    low_rows = []
    for yr, gpk in low_games:
        fp, status = _resolve_game_file(yr, gpk)
        if status == "loaded":
            try:
                gdf = pd.read_csv(fp, nrows=5)
                required = {"x_in", "z_in", "fps", "frame_idx", "release_s"}
                if not required.issubset(gdf.columns) or not {"play_id", "pitch_id"}.intersection(gdf.columns):
                    status = "invalid_csv_schema"
            except Exception:
                status = "csv_read_error"
        low_rows.append({"season": yr, "game_pk": gpk, "tracking_source_status": status})
    tracking_sources = pd.DataFrame(low_rows).sort_values(["season", "game_pk"])
    tracking_sources.to_csv(FINAL_DIR / "tracking_source_audit.csv", index=False)
    print(tracking_sources["tracking_source_status"].value_counts())

    # 3. Functional PCA (FPCA) & 2D Ablation (strictly within reserved spatial split)
    fit_games_2d = set()
    for season, group in df_2d.groupby("season", sort=True):
        games = group[["game_date", "game_pk"]].drop_duplicates().sort_values(["game_date", "game_pk"])
        fit_games_2d.update(games.game_pk.iloc[:round(0.7 * len(games))])

    df_wf = df_2d[df_2d["pitch_id"].isin(wf_map)].copy().reset_index(drop=True)
    W_all = np.vstack([wf_map[p][0] for p in df_wf["pitch_id"]])
    D_all = np.vstack([wf_map[p][1] for p in df_wf["pitch_id"]])
    fit_empty_mask = (df_wf["game_pk"].isin(fit_games_2d) & (df_wf["regime"] == "bases_empty")).to_numpy()
    eval_mask = (~df_wf["game_pk"].isin(fit_games_2d)).to_numpy()
    pca_fit_games = set(df_wf.loc[fit_empty_mask, "game_pk"])
    pca_eval_games = set(df_wf.loc[eval_mask, "game_pk"])
    assert pca_fit_games.isdisjoint(pca_eval_games)
    assert set(df_wf.loc[fit_empty_mask, "season"]) == set(df_wf.loc[eval_mask, "season"]) == {2024, 2025, 2026}
    print(f"Waveform split: {fit_empty_mask.sum():,} bases-empty fit pitches ({len(pca_fit_games):,} games), {eval_mask.sum():,} eval pitches ({len(pca_eval_games):,} games).")

    pca_w = PCA(n_components=CFG.fpca_n_components, random_state=CFG.seed).fit(W_all[fit_empty_mask])
    pca_d = PCA(n_components=CFG.fpca_n_components, random_state=CFG.seed).fit(D_all[fit_empty_mask])
    scores_w = pca_w.transform(W_all)
    recon_w = pca_w.inverse_transform(scores_w)
    recon_d = pca_d.inverse_transform(pca_d.transform(D_all))

    df_wf["fpca_recon_rmse_in"] = np.sqrt(np.mean((W_all - recon_w) ** 2, axis=1))
    df_wf["fpca_deriv_recon_rmse_in_s"] = np.sqrt(np.mean((D_all - recon_d) ** 2, axis=1))
    n_t = CFG.fpca_grid_points
    x_lat_share = np.sum(pca_w.components_[:, :n_t] ** 2, axis=1)
    late_x_energy = np.sum(pca_w.components_[:, n_t // 2 : n_t] ** 2, axis=1)
    lat_weights = x_lat_share * late_x_energy
    lat_weights = lat_weights / np.maximum(1e-8, lat_weights.sum())
    df_wf["fpca_lat_break_score"] = np.sqrt(np.sum((scores_w ** 2) * lat_weights, axis=1))
    for c_i in range(CFG.fpca_n_components):
        df_wf[f"fpca_pc{c_i+1}"] = scores_w[:, c_i]

    lat_pc_order = np.argsort(-(x_lat_share * pca_w.explained_variance_ratio_))
    top_lat_pcs = [f"fpca_pc{i + 1}" for i in lat_pc_order if x_lat_share[i] > 0.5][:2]
    if len(top_lat_pcs) < 2:
        top_lat_pcs = [f"fpca_pc{i + 1}" for i in lat_pc_order[:2]]
    fpca_eigen_anom_cols = top_lat_pcs + ["fpca_recon_rmse_in", "fpca_deriv_recon_rmse_in_s", "fpca_lat_break_score"]

    df_wf_eval = df_wf[eval_mask].reset_index(drop=True)
    fpca_export_cols = ["pitch_id"] + [f"fpca_pc{c_i+1}" for c_i in range(CFG.fpca_n_components)] + ["fpca_recon_rmse_in", "fpca_deriv_recon_rmse_in_s", "fpca_lat_break_score"]
    df_2d_full_out = df_2d.merge(df_wf[fpca_export_cols], on="pitch_id", how="left")
    df_2d_full_out.to_parquet(OUTPUT_DIR / "opendecoy_kinematics_2d.parquet", index=False)

    decomp_export = (
        df_2d_full_out.groupby(["regime", "gmm_cluster"])
        .agg(
            pitches=("pitch_id", "count"), horiz_path_in=("horiz_path_in", "mean"), vert_path_in=("vert_path_in", "mean"),
            horiz_to_vert_ratio=("horiz_to_vert_ratio", "mean"), net_lat_disp_in=("net_lat_disp_in", "mean"),
            net_vert_disp_in=("net_vert_disp_in", "mean"), x_reversals=("x_reversals", "mean"),
            early_setup_velo_fps=("early_setup_velo_fps", "median"), late_break_velo_fps=("late_break_velo_fps", "median"),
        ).reset_index()
    )
    decomp_export.to_csv(FINAL_DIR / "spatial_2d_decomposition.csv", index=False)

    df_2d_fit = df_wf[fit_empty_mask].copy()
    eval_r2_2d = df_wf_eval["runner_on_2nd"].to_numpy()
    eval_base_r2_2d = float(eval_r2_2d.mean())
    eval_res_2d = df_wf_eval["battery_residual_fps_full"].to_numpy()

    def fit_score_2d_arm(feat_cols, directional: bool) -> dict:
        med = df_2d_fit[feat_cols].median()
        sc_m = StandardScaler().fit(df_2d_fit[feat_cols].fillna(med).to_numpy())
        tr_s = sc_m.transform(df_2d_fit[feat_cols].fillna(med).to_numpy())
        ev_s = sc_m.transform(df_wf_eval[feat_cols].fillna(med).to_numpy())

        rng_lof = np.random.default_rng(CFG.seed)
        lof_idx = np.sort(rng_lof.choice(len(tr_s), size=min(CFG.lof_max_train, len(tr_s)), replace=False))

        raw_d = {
            "LOF": -LocalOutlierFactor(
                n_neighbors=min(35, len(lof_idx) - 1), metric="manhattan", novelty=True, algorithm="ball_tree"
            ).fit(tr_s[lof_idx]).score_samples(ev_s),
            "IsoForest": -IsolationForest(n_estimators=200, random_state=CFG.seed, n_jobs=-1).fit(tr_s).decision_function(ev_s),
            "GMM": -GaussianMixture(n_components=4, covariance_type="full", n_init=3, reg_covar=1e-5, random_state=CFG.seed).fit(tr_s).score_samples(ev_s),
        }
        return {k: orient_directional_score(v, eval_res_2d) for k, v in raw_d.items()} if directional else raw_d

    score_arrays = {}
    rows_2d_bench = []
    for arm_lbl, fcols, is_dir in [
        ("1. Raw OpenDecoy 14f", OPEND_14F, False),
        ("1b. Raw OpenDecoy 14f (Directional)", OPEND_14F, True),
        ("2. Scalar Lateral-Feint + Residual 2D (Directional)", FEINT_2D_FEATURES, True),
        ("3. Scalar Lateral-Feint + FPCA + Waveform (Directional)", FEINT_2D_FEATURES + fpca_eigen_anom_cols, True),
    ]:
        sdict = fit_score_2d_arm(fcols, directional=is_dir)
        score_arrays[arm_lbl] = sdict
        for det, sc in sdict.items():
            t50 = np.argsort(-sc, kind="stable")[:50]
            rows_2d_bench.append({
                "Feature Set": arm_lbl, "Detector": det, "Eval Pitches": len(df_wf_eval),
                "R2 @ Top-50": float(eval_r2_2d[t50].mean()),
                "R2 Lift @ Top-50": float(eval_r2_2d[t50].mean()) / eval_base_r2_2d,
                "ROC-AUC (vs R2)": float(roc_auc_score(eval_r2_2d, sc)),
                "PR-AUC (vs R2)": float(average_precision_score(eval_r2_2d, sc)),
            })

    bench_2d_df = pd.DataFrame(rows_2d_bench)
    bench_2d_df.to_csv(FINAL_DIR / "spatial_2d_benchmark.csv", index=False)
    print(f"=== 2D Spatial & FPCA Unseen Eval Benchmark (n={len(df_wf_eval):,}, Base R2={eval_base_r2_2d:.2%}) ===")
    print(bench_2d_df.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for m_idx, col in [(0, "#4a7bb0"), (1, "#d35e60")]:
        dom_axis = "Lateral-Dominant" if x_lat_share[m_idx] >= 0.5 else "Vertical-Dominant"
        lbl = f"PC{m_idx + 1} ({pca_w.explained_variance_ratio_[m_idx]:.1%}: {dom_axis}, {x_lat_share[m_idx]:.0%} X)"
        axes[0].plot(T_GRID_FPCA, pca_w.components_[m_idx, :n_t], linewidth=2.5, color=col, label=f"{lbl} dX(t)")
        axes[0].plot(T_GRID_FPCA, pca_w.components_[m_idx, n_t:], linewidth=1.8, linestyle="--", color=col, label=f"{lbl} dZ(t)")
    axes[0].axhline(0, color="black", linestyle=":", linewidth=1)
    axes[0].set_xlabel("Time Relative to Release (s)")
    axes[0].set_ylabel("FPCA Eigenfunction Loading")
    axes[0].set_title("Top Functional PCA Eigenfunctions (dx vs dz)", fontweight="bold")
    axes[0].legend(fontsize=8)

    sns.barplot(
        data=bench_2d_df, x="Detector", y="PR-AUC (vs R2)", hue="Feature Set",
        palette=["#9aaec2", "#6789b5", "#f0a45d", "#d35e60"], edgecolor="black", ax=axes[1]
    )
    axes[1].set_title("Occupancy average precision by feature set", fontweight="bold")
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_fpca_and_2d_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    scalar, waveform = list(score_arrays.values())[-2:]
    groups = [g.index.to_numpy() for _, g in df_wf_eval.groupby("game_pk", sort=True)]
    rng = np.random.default_rng(CFG.seed)

    def ap_gain(idx):
        return np.mean([
            average_precision_score(eval_r2_2d[idx], waveform[k][idx])
            - average_precision_score(eval_r2_2d[idx], scalar[k][idx])
            for k in scalar
        ])

    draws = [
        ap_gain(np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))]))
        for _ in range(CFG.fpca_bootstrap_draws)
    ]
    print(
        f"Incremental FPCA average precision and paired game-bootstrap 95% interval ({CFG.fpca_bootstrap_draws} draws):",
        ap_gain(np.arange(len(df_wf_eval))),
        np.quantile(draws, [0.025, 0.975]),
    )
    print("Native-frame supported grid points per accepted waveform (out of 32):")
    print(df_wf.wave_supported_grid_points.describe())


if __name__ == "__main__":
    main()