import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from opendecoy.sign_threat import compute_sign_threat_index


def test_sign_threat_recovers_club_effect_and_demeans_catcher_tempo():
    rng = np.random.default_rng(123)
    clubs = ["LAD", "SF", "TEX", "NYY", "PIT"]
    club_true = {"LAD": 0.30, "SF": 0.18, "TEX": 0.10, "NYY": 0.00, "PIT": -0.15}
    catchers = {"c1": 1.2, "c2": 2.5, "c3": 1.8}

    rows = []
    game_id = 1
    for club in clubs:
        for _ in range(30):
            cid = list(catchers.keys())[game_id % 3]
            season = 2024 + (game_id % 2)
            base_tempo = catchers[cid] + (0.15 if season == 2025 else 0.0)
            for _ in range(25):
                rows.append(
                    {
                        "batting_club": club,
                        "catcher_id": cid,
                        "season": season,
                        "game_pk": game_id,
                        "runner_on_2nd": 1,
                        "glove_velo_fps": float(base_tempo + club_true[club] + rng.normal(0, 0.25)),
                    }
                )
            game_id += 1

    df = pd.DataFrame(rows)
    board = compute_sign_threat_index(df, min_r2_pitches=100)
    assert list(board["batting_club"])[:2] == ["LAD", "SF"]
    assert board.iloc[-1]["batting_club"] == "PIT"
    assert board.loc[board["batting_club"] == "LAD", "eb_effect"].iloc[0] > 0.20
    assert (board["reliability"] > 0).all() and (board["reliability"] <= 1.0).all()


def test_sign_threat_shrinks_small_sample_clubs_more():
    rng = np.random.default_rng(99)
    rows = []
    gid = 1
    # Big sample club and small sample club with identical raw offset
    for club, n_games in [("BIG", 60), ("SMALL", 4), ("NEUT", 60)]:
        offset = 0.25 if club != "NEUT" else -0.25
        for _ in range(n_games):
            for _ in range(20):
                rows.append(
                    {
                        "batting_club": club,
                        "catcher_id": "c1",
                        "season": 2025,
                        "game_pk": gid,
                        "runner_on_2nd": 1,
                        "glove_velo_fps": float(2.0 + offset + rng.normal(0, 0.4)),
                    }
                )
            gid += 1
    board = compute_sign_threat_index(pd.DataFrame(rows), min_r2_pitches=50)
    rel_big = board.loc[board["batting_club"] == "BIG", "reliability"].iloc[0]
    rel_small = board.loc[board["batting_club"] == "SMALL", "reliability"].iloc[0]
    assert rel_big > rel_small
