"""Explicit global intervention on active transport and contraction threshold."""
import math


def configure_global_activity(culture, alpha=1.0, beta=1.0):
    """Configure a restored, fixed-N Numba Grosmann culture before simulate().

    The pending shrink flags and RNG are deliberately left unchanged.
    Use a new output directory for every branch. Parameters remain on Culture
    when checkpointed. A subsequent call may only repeat the same values.
    No focal pulse or NumPy intervention is implemented here.
    """
    from tumorsphere.core.forces import Anisotropic_Grosmann

    alpha, beta = float(alpha), float(beta)
    if not (math.isfinite(alpha) and 0 <= alpha <= 1 and
            math.isfinite(beta) and 0 < beta <= 1):
        raise ValueError("Require 0 <= alpha <= 1 and 0 < beta <= 1")
    if (culture.backend != "numba" or culture.reproduction or
            not culture.movement or
            not isinstance(culture.force, Anisotropic_Grosmann) or
            culture.force.shrinking is not True or
            not math.isfinite(culture.cell_speed_max) or
            culture.cell_speed_max <= 0):
        raise ValueError("Requires moving fixed-N Numba Grosmann culture "
                         "with shrinking and positive reference speed")
    value = (alpha, beta)
    old = getattr(culture, "_activity_intervention", None)
    if old is not None and old != value:
        raise ValueError("Cannot change intervention on a resumed branch")
    culture._activity_intervention = value
