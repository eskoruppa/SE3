#!/bin/env python3
"""Geodesic interpolation on SE(3).

The one-parameter subgroup through ``g`` is ``g^t = exp(t log g)``; it traces the
constant-screw geodesic from the identity (``t = 0``) to ``g`` (``t = 1``). The
half-step ``g^{1/2}`` is the geodesic midpoint used when splitting a junction
into two equal parts. Both inherit the shape-agnostic batching of
`exp_se3`/`log_se3`: input ``(..., 4, 4)`` -> output ``(..., 4, 4)``.
"""

import numpy as np
from ._pycondec import cond_jit
from .se3 import exp_se3, log_se3


@cond_jit(nopython=True, cache=True)
def power(g: np.ndarray, t: float) -> np.ndarray:
    """Geodesic power ``g^t = exp(t log g)`` for scalar ``t`` (typically in ``[0, 1]``)."""
    return exp_se3(t * log_se3(g))


@cond_jit(nopython=True, cache=True)
def sqrtm(g: np.ndarray) -> np.ndarray:
    """Geodesic midpoint / matrix square root ``g^{1/2} = exp(1/2 log g)``.

    Satisfies ``sqrtm(g) @ sqrtm(g) == g`` (for ``g`` within the exp/log domain).
    """
    return exp_se3(0.5 * log_se3(g))
