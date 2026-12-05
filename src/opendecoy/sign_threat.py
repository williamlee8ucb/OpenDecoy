"""Opposing Catcher Sign-Threat Index via catcher-season demeaning and Empirical Bayes shrinkage."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_sign_threat_index(
    df: pd.DataFrame,
    club_col: str = "batting_club",
    catcher_col: str = "catcher_id",
    season_col: str = "season",
    game_col: str = "game_pk",
    value_col: str = "glove_velo_fps",
    r2_col: str = "runner_on_2nd",
    min_r2_pitches: int = 500,
) -> pd.DataFrame:
    """Rank MLB batting clubs by how fast opposing catchers move their glove on 2B.

    For each runner-on-2nd pitch, demeans ``value_col`` by the catcher's own
    ``(catcher_id, season)`` R2 mean, computes game-clustered standard errors per
    opposing batting club, and shrinks club effects toward zero using Empirical Bayes
    variance-component shrinkage.
    """
    required = {club_col, catcher_col, season_col, game_col, value_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = df.copy()
    if r2_col in work.columns:
        work = work.loc[work[r2_col].astype(bool)].copy()
    work = work.dropna(subset=[club_col, catcher_col, season_col, game_col, value_col])
    if work.empty:
        raise ValueError("No valid runner-on-2nd observations available.")

    # Demean within (catcher, season) so habitual catcher tempo does not leak into club scores
    cs_mean = work.groupby([catcher_col, season_col])[value_col].transform("mean")
    work["_r2_excess"] = work[value_col].to_numpy(dtype=float) - cs_mean.to_numpy(dtype=float)

    # Aggregate to game-level means first for valid game-clustered SEs
    game_agg = (
        work.groupby([club_col, game_col], as_index=False)
        .agg(
            game_pitches=("_r2_excess", "count"),
            game_sum=("_r2_excess", "sum"),
            game_mean=("_r2_excess", "mean"),
        )
    )

    club_rows = []
    for club, gdf in game_agg.groupby(club_col, sort=True):
        n_pitches = int(gdf["game_pitches"].sum())
        n_games = int(len(gdf))
        if n_pitches < min_r2_pitches:
            continue
        effect = float(gdf["game_sum"].sum() / n_pitches)

        # Pitch-weighted cluster variance of game deviations around club mean
        w = gdf["game_pitches"].to_numpy(dtype=float)
        gm = gdf["game_mean"].to_numpy(dtype=float)
        if n_games > 1:
            sum_w = float(w.sum())
            # Cluster-robust variance of weighted mean: sum(w_g^2 * (y_g - mu)^2) / (sum w_g)^2 * (G / (G - 1))
            var_eff = float(np.sum((w ** 2) * ((gm - effect) ** 2)) / (sum_w ** 2) * (n_games / (n_games - 1)))
            se = float(np.sqrt(max(var_eff, 1e-12)))
        else:
            se = float(0.1)

        club_rows.append(
            {
                club_col: club,
                "r2_pitches": n_pitches,
                "r2_games": n_games,
                "raw_effect": effect,
                "sampling_var": se ** 2,
                "raw_se": se,
            }
        )

    board = pd.DataFrame(club_rows)
    if board.empty:
        raise ValueError(f"No clubs met min_r2_pitches={min_r2_pitches}.")

    # Empirical Bayes shrinkage toward zero across clubs
    if len(board) > 1:
        total_var = float(board["raw_effect"].var(ddof=1))
        mean_samp_var = float(board["sampling_var"].mean())
        between_var = max(total_var - mean_samp_var, 1e-5)
    else:
        between_var = 1e-3

    reliability = between_var / (between_var + board["sampling_var"].to_numpy(dtype=float))
    eb_effect = reliability * board["raw_effect"].to_numpy(dtype=float)
    eb_se = np.sqrt(reliability * board["sampling_var"].to_numpy(dtype=float))

    board["reliability"] = reliability
    board["eb_effect"] = eb_effect
    board["eb_se"] = eb_se
    board["ci_95_lower"] = eb_effect - 1.96 * eb_se
    board["ci_95_upper"] = eb_effect + 1.96 * eb_se
    board = board.sort_values("eb_effect", ascending=False).reset_index(drop=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    return board
