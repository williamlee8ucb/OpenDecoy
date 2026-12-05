"""OpenDecoy: Post-pitch anomaly scoring of pre-release catcher glove movement."""

from .catchers import CATCHER_NAMES, format_catcher_name
from .eb_priors import (
    BimodalCatcherProfile,
    compute_horizontal_weighted_velocity,
    fit_catcher_bimodal_gmm,
    fit_eb_priors,
    score_with_eb_priors,
)
from .framing_value import (
    RE24_DEFAULT,
    TOSTResult,
    compute_r2_bb_k_swing,
    compute_r2_shadow_value_bounds,
    tost_equivalence,
)
from .sign_threat import compute_sign_threat_index

__all__ = [
    "BimodalCatcherProfile",
    "CATCHER_NAMES",
    "RE24_DEFAULT",
    "TOSTResult",
    "compute_horizontal_weighted_velocity",
    "compute_r2_bb_k_swing",
    "compute_r2_shadow_value_bounds",
    "compute_sign_threat_index",
    "fit_catcher_bimodal_gmm",
    "fit_eb_priors",
    "format_catcher_name",
    "score_with_eb_priors",
    "tost_equivalence",
]
