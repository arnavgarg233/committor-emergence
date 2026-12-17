"""Training committor estimation and analysis."""

from .estimator import CommittorEstimate, estimate_committor
from .msm import absorption_committor, finite_horizon_committor
from .scoring import brier_score, roc_auc

__all__ = [
    "CommittorEstimate",
    "absorption_committor",
    "brier_score",
    "estimate_committor",
    "finite_horizon_committor",
    "roc_auc",
]

__version__ = "0.1.0"
