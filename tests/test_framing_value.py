import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from opendecoy.framing_value import (
    compute_r2_bb_k_swing,
    compute_r2_shadow_value_bounds,
    tost_equivalence,
)


def test_tost_passes_for_observed_command_shift():
    # Matches Slide 27: +0.0431 in dispersion shift, SE=0.1427, ±0.35 in bound
    res = tost_equivalence(estimate=0.0431, se=0.1427, df=5000, delta=0.35)
    assert res.equivalent is True
    assert res.p_tost == pytest.approx(0.0158, abs=0.002)


def test_tost_fails_for_large_dispersion_shift():
    res = tost_equivalence(estimate=0.45, se=0.10, df=500, delta=0.35)
    assert res.equivalent is False
    assert res.p_tost > 0.5


def test_r2_shadow_value_and_re24_swing():
    # Bases empty 0 outs BB-vs-K swing < 2B 0 outs swing
    empty_swing = compute_r2_bb_k_swing("empty", 0)
    r2_swing = compute_r2_bb_k_swing("2B", 0)
    assert r2_swing > empty_swing

    # Matches Avenue 4.1 framing cost magnitude (~0.0007 wOBA/PA)
    bounds = compute_r2_shadow_value_bounds(
        called_strike_delta=-0.0624,
        crossup_shadow_take_rate=0.02,  # shadow takes among cross-ups on R2
        rv_per_strike=0.125,
        pitches_per_pa=3.90,
        woba_scale=1.20,
    )
    assert bounds["rv_per_crossup_shadow_take"] == pytest.approx(-0.0078, abs=1e-4)
    assert bounds["break_even_dwoba_per_r2_pa"] == pytest.approx(0.00073, abs=1e-4)
