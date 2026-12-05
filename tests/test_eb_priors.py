import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from opendecoy.eb_priors import (
    compute_horizontal_weighted_velocity,
    fit_catcher_bimodal_gmm,
    fit_eb_priors,
    score_with_eb_priors,
)


def _synthetic_pitches() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    dates = pd.date_range("2025-05-01", periods=100, freq="D")
    # 6 catchers with distinct tempos and sample sizes
    catchers = [
        ("c_quiet_hi", 1.20, 80, 0.25),
        ("c_active_hi", 2.40, 80, 0.25),
        ("c_low_sample", 3.50, 3, 0.25),
        ("c_mid_1", 1.70, 50, 0.25),
        ("c_mid_2", 1.90, 50, 0.25),
        ("c_mid_3", 1.50, 50, 0.25),
    ]
    for cid, mean_v, n, sd in catchers:
        for i in range(n):
            rows.append(
                {
                    "catcher_id": cid,
                    "base_state": "empty",
                    "game_date": dates[i % len(dates)],
                    "glove_velo_fps": float(rng.normal(mean_v, sd)),
                }
            )
            rows.append(
                {
                    "catcher_id": cid,
                    "base_state": "2B",
                    "game_date": dates[i % len(dates)],
                    "glove_velo_fps": float(rng.normal(mean_v + 0.45, sd)),
                }
            )
    return pd.DataFrame(rows)


def test_eb_shrinkage_monotonicity_and_zero_sample_fallback():
    df = _synthetic_pitches()
    priors, state_df = fit_eb_priors(df, trailing_days=365)

    w_hi = priors.loc[(priors["catcher_id"] == "c_active_hi") & (priors["base_state"] == "empty"), "reliability_weight"].iloc[0]
    w_lo = priors.loc[(priors["catcher_id"] == "c_low_sample") & (priors["base_state"] == "empty"), "reliability_weight"].iloc[0]
    assert w_hi > w_lo

    # Unseen catcher falls back cleanly to league prior for that state
    unseen = pd.DataFrame([{"catcher_id": "unseen_catcher", "base_state": "2B", "glove_velo_fps": 3.0}])
    scored = score_with_eb_priors(unseen, priors, state_hyperparams=state_df)
    league_2b = state_df.loc[state_df["base_state"] == "2B", "league_prior_mean"].iloc[0]
    assert scored["eb_expected_velo"].iloc[0] == pytest.approx(league_2b)
    assert scored["reliability_weight"].iloc[0] == 0.0
    assert scored["z_score"].iloc[0] > 0


def test_trailing_window_excludes_stale_rows():
    df = pd.DataFrame(
        [
            {"catcher_id": f"c{i}", "base_state": "empty", "game_date": "2024-01-01", "glove_velo_fps": 10.0}
            for i in range(6)
        ]
        + [
            {"catcher_id": f"c{i}", "base_state": "empty", "game_date": "2026-06-01", "glove_velo_fps": 1.5}
            for i in range(6)
        ]
        + [
            {"catcher_id": f"c{i}", "base_state": "empty", "game_date": "2026-06-02", "glove_velo_fps": 1.7}
            for i in range(6)
        ]
    )
    priors, state_df = fit_eb_priors(df, trailing_days=365)
    assert state_df["league_prior_mean"].iloc[0] == pytest.approx(1.6, abs=0.01)
    assert len(priors) == 6


def test_bimodal_gmm_separates_quiet_and_surge_modes():
    rng = np.random.default_rng(7)
    velos = np.concatenate([rng.normal(2.45, 0.25, 300), rng.normal(4.45, 0.25, 200)])
    profile = fit_catcher_bimodal_gmm(velos)
    assert profile.quiet_mean == pytest.approx(2.45, abs=0.1)
    assert profile.surge_mean == pytest.approx(4.45, abs=0.1)
    assert profile.quiet_weight == pytest.approx(0.60, abs=0.05)
    assert profile.high_mode_probs[:50].mean() < 0.05
    assert profile.high_mode_probs[-50:].mean() > 0.95


def test_horizontal_weighted_velocity_suppresses_vertical_motion():
    df = pd.DataFrame(
        {
            "glove_velo_fps": [4.0, 4.0],
            "naive_x_in": [0.0, 0.0],
            "inferred_x_in": [4.0, 0.0],
            "naive_z_in": [0.0, 0.0],
            "inferred_z_in": [0.0, 4.0],
        }
    )
    hw = compute_horizontal_weighted_velocity(df)
    assert hw.iloc[0] == pytest.approx(4.0 * 0.85, abs=1e-4)
    assert hw.iloc[1] == pytest.approx(4.0 * 0.15, abs=1e-4)
