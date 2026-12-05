"""Post-pitch anomaly scoring of pre-release catcher glove movement via Empirical Bayes baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

DEFAULT_MIN_SD = 1e-6


@dataclass(frozen=True)
class BimodalCatcherProfile:
    """Two-component 1D Gaussian Mixture summary for a single catcher."""

    quiet_mean: float
    quiet_sd: float
    quiet_weight: float
    surge_mean: float
    surge_sd: float
    surge_weight: float
    high_mode_probs: np.ndarray


def compute_horizontal_weighted_velocity(
    df: pd.DataFrame,
    w_x: float = 0.85,
    w_z: float = 0.15,
    velo_col: str = "glove_velo_fps",
    naive_x_col: str = "naive_x_in",
    naive_z_col: str = "naive_z_in",
    inferred_x_col: str = "inferred_x_in",
    inferred_z_col: str = "inferred_z_in",
) -> pd.Series:
    """Weight scalar glove velocity toward horizontal movement to suppress vertical pop-ups.

    Follows the 5.7:1 (0.85 / 0.15) directional weighting evaluated in
    ``notebooks/03_eb_priors_anomaly_scoring.ipynb``.
    """
    if w_x < 0 or w_z < 0 or (w_x + w_z) <= 0:
        raise ValueError("Directional weights must be non-negative with positive sum.")

    dx = (df[inferred_x_col] - df[naive_x_col]).abs().to_numpy(dtype=float)
    dz = (df[inferred_z_in := inferred_z_col] - df[naive_z_col]).abs().to_numpy(dtype=float)
    disp = np.hypot(dx, dz) + 1e-6
    cos_h = dx / disp
    sin_v = dz / disp
    velo = df[velo_col].to_numpy(dtype=float)
    return pd.Series(velo * (w_x * cos_h + w_z * sin_v), index=df.index, name="hw_velo_fps")


def _filter_trailing_window(
    df: pd.DataFrame,
    date_col: str,
    as_of_date: Optional[pd.Timestamp],
    trailing_days: Optional[int],
) -> pd.DataFrame:
    if trailing_days is None:
        return df
    if date_col not in df.columns:
        raise KeyError(f"Column '{date_col}' is required when trailing_days is set.")

    dates = pd.to_datetime(df[date_col])
    cutoff_end = pd.Timestamp(as_of_date) if as_of_date is not None else dates.max()
    cutoff_start = cutoff_end - pd.Timedelta(days=int(trailing_days))
    mask = (dates >= cutoff_start) & (dates <= cutoff_end)
    return df.loc[mask]


def fit_eb_priors(
    df: pd.DataFrame,
    state_col: str = "base_state",
    value_col: str = "glove_velo_fps",
    catcher_col: str = "catcher_id",
    date_col: str = "game_date",
    min_catchers_per_state: int = 5,
    trailing_days: Optional[int] = 365,
    as_of_date: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit Empirical Bayes catcher x game-state velocity priors.

    Shrinks each catcher's state mean toward the league state prior via variance
    components: ``w = n / (n + kappa)`` where ``kappa = within_var / between_var``.

    Returns
    -------
    catcher_priors : pd.DataFrame
        Per-(catcher, state) posterior expectations, standard deviations, and shrinkage weights.
    state_hyperparams : pd.DataFrame
        Per-state league prior mean, within/between variance, kappa, and pooled residual SD.
    """
    required = {catcher_col, state_col, value_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = _filter_trailing_window(df, date_col=date_col, as_of_date=as_of_date, trailing_days=trailing_days)
    work = work.dropna(subset=[catcher_col, state_col, value_col]).copy()
    if work.empty:
        raise ValueError("No valid rows available to fit Empirical Bayes priors.")

    global_mean = float(work[value_col].mean())
    global_sd = float(max(work[value_col].std(ddof=1) if len(work) > 1 else 1.0, DEFAULT_MIN_SD))

    state_rows = []
    prior_rows = []

    for state, sdf in work.groupby(state_col, sort=True):
        league_mean = float(sdf[value_col].mean())
        c_stats = (
            sdf.groupby(catcher_col, as_index=False)[value_col]
            .agg(n="count", raw_mean="mean", raw_var=lambda s: float(s.var(ddof=1)) if len(s) > 1 else np.nan)
        )

        # Within-catcher variance (weighted average across catchers with >=2 pitches)
        multi = c_stats[c_stats["n"] >= 2]
        if not multi.empty:
            weights_dof = (multi["n"] - 1).to_numpy(dtype=float)
            within_var = float(np.average(multi["raw_var"].to_numpy(dtype=float), weights=weights_dof))
        else:
            within_var = float(sdf[value_col].var(ddof=1)) if len(sdf) > 1 else global_sd ** 2
        within_var = max(within_var, DEFAULT_MIN_SD)

        # Between-catcher variance via unweighted variance of catcher means minus sampling noise
        eligible = c_stats[c_stats["n"] >= 2]
        if len(eligible) >= min_catchers_per_state:
            total_mean_var = float(eligible["raw_mean"].var(ddof=1))
            mean_inv_n = float((1.0 / eligible["n"]).mean())
            between_var = max(total_mean_var - within_var * mean_inv_n, 1e-4)
            kappa = float(within_var / between_var)
        else:
            between_var = max(float(c_stats["raw_mean"].var(ddof=1)) if len(c_stats) > 1 else 0.1, 1e-4)
            kappa = float(within_var / between_var)

        state_sd = float(max(np.sqrt(within_var), DEFAULT_MIN_SD))
        state_rows.append(
            {
                state_col: state,
                "n_state_pitches": int(len(sdf)),
                "n_catchers": int(len(c_stats)),
                "league_prior_mean": league_mean,
                "within_var": within_var,
                "between_var": between_var,
                "kappa": kappa,
                "state_sd": state_sd,
            }
        )

        for row in c_stats.itertuples(index=False):
            n_i = int(row.n)
            w_i = float(n_i / (n_i + kappa))
            eb_mean = float(w_i * row.raw_mean + (1.0 - w_i) * league_mean)
            # Posterior predictive SD blends catcher sample SD with state pooled SD
            if n_i >= 5 and np.isfinite(row.raw_var):
                c_sd = float(np.sqrt(max(row.raw_var, DEFAULT_MIN_SD)))
                eb_sd = float(w_i * c_sd + (1.0 - w_i) * state_sd)
            else:
                eb_sd = state_sd
            prior_rows.append(
                {
                    catcher_col: getattr(row, catcher_col),
                    state_col: state,
                    "n_pitches": n_i,
                    "reliability_weight": w_i,
                    "raw_mean": float(row.raw_mean),
                    "league_prior_mean": league_mean,
                    "eb_expected_velo": eb_mean,
                    "eb_sd": max(eb_sd, DEFAULT_MIN_SD),
                    "kappa": kappa,
                }
            )

    state_df = pd.DataFrame(state_rows)
    priors_df = pd.DataFrame(prior_rows)
    priors_df.attrs["global_mean"] = global_mean
    priors_df.attrs["global_sd"] = global_sd
    return priors_df, state_df


def score_with_eb_priors(
    df: pd.DataFrame,
    priors: pd.DataFrame,
    state_hyperparams: Optional[pd.DataFrame] = None,
    value_col: str = "glove_velo_fps",
    state_col: str = "base_state",
    catcher_col: str = "catcher_id",
) -> pd.DataFrame:
    """Run post-pitch anomaly scoring on observed pre-release movement against catcher EB priors.

    Evaluates each pitch's observed pre-release (``[-2.00s, -0.25s]``) glove velocity
    against that catcher's trailing-window Catcher x Base-State Empirical Bayes prior,
    returning expected velocity, excess movement (``residual_fps``), and standardized
    anomaly ``z_score``. Unseen (catcher, state) pairs automatically fall back to the
    league state prior (if ``state_hyperparams`` is provided or inferable from ``priors``)
    or the global mean.
    """
    scored = df.copy()
    key_cols = [catcher_col, state_col]
    merged = scored[key_cols + [value_col]].merge(
        priors[[catcher_col, state_col, "eb_expected_velo", "eb_sd", "reliability_weight"]],
        on=key_cols,
        how="left",
    )

    if state_hyperparams is not None and not state_hyperparams.empty:
        state_fallback = state_hyperparams[[state_col, "league_prior_mean", "state_sd"]].drop_duplicates(state_col)
    else:
        state_fallback = (
            priors.groupby(state_col, as_index=False)
            .agg(league_prior_mean=("league_prior_mean", "first"), state_sd=("eb_sd", "median"))
        )

    merged = merged.merge(state_fallback, on=state_col, how="left")
    global_mean = float(priors.attrs.get("global_mean", priors["eb_expected_velo"].mean()))
    global_sd = float(priors.attrs.get("global_sd", priors["eb_sd"].median()))

    expected = (
        merged["eb_expected_velo"]
        .fillna(merged["league_prior_mean"])
        .fillna(global_mean)
        .to_numpy(dtype=float)
    )
    sd = (
        merged["eb_sd"]
        .fillna(merged["state_sd"])
        .fillna(global_sd)
        .clip(lower=DEFAULT_MIN_SD)
        .to_numpy(dtype=float)
    )
    observed = merged[value_col].to_numpy(dtype=float)
    residual = observed - expected
    z_score = residual / sd

    scored["eb_expected_velo"] = expected
    scored["eb_sd"] = sd
    scored["reliability_weight"] = merged["reliability_weight"].fillna(0.0).to_numpy(dtype=float)
    scored["residual_fps"] = residual
    scored["z_score"] = z_score
    return scored


def fit_catcher_bimodal_gmm(
    velocities: np.ndarray | pd.Series,
    random_state: int = 42,
) -> BimodalCatcherProfile:
    """Fit a 1D 2-component GMM to separate quiet vs. active surge modes for one catcher."""
    arr = np.asarray(velocities, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 10:
        raise ValueError("At least 10 finite pitch velocities are required to fit a 2-component GMM.")

    x = arr.reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, n_init=5, random_state=random_state).fit(x)
    order = np.argsort(gmm.means_.ravel())
    low_idx, high_idx = int(order[0]), int(order[1])

    means = gmm.means_.ravel()
    sds = np.sqrt(gmm.covariances_.ravel())
    weights = gmm.weights_.ravel()
    probs = gmm.predict_proba(x)[:, high_idx]

    return BimodalCatcherProfile(
        quiet_mean=float(means[low_idx]),
        quiet_sd=float(sds[low_idx]),
        quiet_weight=float(weights[low_idx]),
        surge_mean=float(means[high_idx]),
        surge_sd=float(sds[high_idx]),
        surge_weight=float(weights[high_idx]),
        high_mode_probs=probs,
    )
