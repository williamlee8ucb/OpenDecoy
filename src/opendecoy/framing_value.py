"""Pitcher command equivalence testing (TOST) and shadow-zone framing economics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from scipy import stats

# Standard MLB RE24 matrix (2023-2025 ~4.45 R/G run environment) keyed by (base_state, outs)
RE24_DEFAULT: Dict[Tuple[str, int], float] = {
    ("empty", 0): 0.481, ("empty", 1): 0.254, ("empty", 2): 0.098,
    ("1B", 0): 0.859, ("1B", 1): 0.509, ("1B", 2): 0.224,
    ("2B", 0): 1.100, ("2B", 1): 0.664, ("2B", 2): 0.319,
    ("3B", 0): 1.350, ("3B", 1): 0.950, ("3B", 2): 0.353,
    ("1B_2B", 0): 1.437, ("1B_2B", 1): 0.884, ("1B_2B", 2): 0.429,
    ("1B_3B", 0): 1.784, ("1B_3B", 1): 1.130, ("1B_3B", 2): 0.478,
    ("2B_3B", 0): 1.964, ("2B_3B", 1): 1.376, ("2B_3B", 2): 0.580,
    ("loaded", 0): 2.292, ("loaded", 1): 1.541, ("loaded", 2): 0.736,
}

# Transitions on a walk (BB) and strikeout (K) for runner-on-2nd base states
_R2_BB_NEXT: Dict[Tuple[str, int], Tuple[str, int, float]] = {
    ("2B", 0): ("1B_2B", 0, 0.0), ("2B", 1): ("1B_2B", 1, 0.0), ("2B", 2): ("1B_2B", 2, 0.0),
    ("1B_2B", 0): ("loaded", 0, 0.0), ("1B_2B", 1): ("loaded", 1, 0.0), ("1B_2B", 2): ("loaded", 2, 0.0),
    ("2B_3B", 0): ("loaded", 0, 0.0), ("2B_3B", 1): ("loaded", 1, 0.0), ("2B_3B", 2): ("loaded", 2, 0.0),
    ("loaded", 0): ("loaded", 0, 1.0), ("loaded", 1): ("loaded", 1, 1.0), ("loaded", 2): ("loaded", 2, 1.0),
}


@dataclass(frozen=True)
class TOSTResult:
    """Two One-Sided Equivalence Test output."""

    estimate: float
    se: float
    df: float
    delta: float
    t_lower: float
    t_upper: float
    p_lower: float
    p_upper: float
    p_tost: float
    equivalent: bool


def tost_equivalence(
    estimate: float,
    se: float,
    df: float,
    delta: float = 0.35,
    alpha: float = 0.05,
) -> TOSTResult:
    """Run a Two One-Sided Equivalence Test (H0: |estimate| >= delta).

    Used in OpenDecoy to verify that excess R2 glove movement does not shift
    pitcher plate dispersion beyond ``±0.35`` inches (~1/4 of a ball radius).
    """
    if se <= 0:
        raise ValueError("Standard error must be strictly positive.")
    if df <= 0:
        raise ValueError("Degrees of freedom must be strictly positive.")
    if delta <= 0:
        raise ValueError("Equivalence bound delta must be strictly positive.")

    t_lower = (estimate - (-delta)) / se
    t_upper = (estimate - delta) / se
    p_lower = float(1.0 - stats.t.cdf(t_lower, df=df))
    p_upper = float(stats.t.cdf(t_upper, df=df))
    p_tost = max(p_lower, p_upper)

    return TOSTResult(
        estimate=float(estimate),
        se=float(se),
        df=float(df),
        delta=float(delta),
        t_lower=float(t_lower),
        t_upper=float(t_upper),
        p_lower=p_lower,
        p_upper=p_upper,
        p_tost=float(p_tost),
        equivalent=bool(p_tost < alpha),
    )


def compute_r2_bb_k_swing(base_state: str, outs: int) -> float:
    """Compute the RE24 run-expectancy swing between a walk and a strikeout."""
    if (base_state, outs) not in RE24_DEFAULT:
        raise KeyError(f"Unsupported (base_state, outs): {(base_state, outs)}")

    re_now = RE24_DEFAULT[(base_state, outs)]
    next_k_re = 0.0 if outs == 2 else RE24_DEFAULT[(base_state, outs + 1)]
    delta_re_k = next_k_re - re_now

    if (base_state, outs) in _R2_BB_NEXT:
        next_b, next_o, runs_scored = _R2_BB_NEXT[(base_state, outs)]
        delta_re_bb = runs_scored + RE24_DEFAULT[(next_b, next_o)] - re_now
    else:
        # Generic non-R2 fallback approximations
        next_b = {"empty": "1B", "1B": "1B_2B", "3B": "1B_3B", "1B_3B": "loaded"}[base_state]
        delta_re_bb = RE24_DEFAULT[(next_b, outs)] - re_now

    return float(delta_re_bb - delta_re_k)


def compute_r2_shadow_value_bounds(
    called_strike_delta: float,
    crossup_shadow_take_rate: float,
    rv_per_strike: float = 0.125,
    pitches_per_pa: float = 3.90,
    woba_scale: float = 1.20,
) -> Dict[str, float]:
    """Convert shadow-zone cross-up called-strike penalty into run value and ΔwOBA/PA.

    Parameters
    ----------
    called_strike_delta : float
        Change in called-strike probability on shadow-zone takes due to cross-up
        (e.g., ``-0.0624`` from Avenue 4.1).
    crossup_shadow_take_rate : float
        Share of R2 pitches that are opposite-side shadow takes (``~0.11`` overall
        cross-up rate or exact shadow-take share).
    """
    rv_per_crossup_take = called_strike_delta * rv_per_strike
    rv_per_r2_pitch = rv_per_crossup_take * crossup_shadow_take_rate
    dwoba_per_r2_pa = abs(rv_per_r2_pitch) * pitches_per_pa * woba_scale
    return {
        "rv_per_crossup_shadow_take": float(rv_per_crossup_take),
        "rv_per_r2_pitch": float(rv_per_r2_pitch),
        "break_even_dwoba_per_r2_pa": float(dwoba_per_r2_pa),
    }
