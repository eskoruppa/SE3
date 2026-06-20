#!/bin/env python3
"""se3 — closed-form SO(3)/SE(3) Lie-group toolbox.

Conventions
-----------
* Euler vectors / twists carry their components on the last axis:
  ``Omega.shape == (..., 3)``, ``X = [Omega, omega]`` with ``X.shape == (..., 6)``.
* Rotations are ``(..., 3, 3)`` and group elements ``(..., 4, 4)`` homogeneous
  matrices ``g = [[R, r], [0, 1]]``.
* Every function preserves arbitrary leading batch axes.

The implementation is numba-accelerated when numba is importable (via pyConDec's
``cond_jit``) and falls back to pure NumPy otherwise.
"""

__version__ = "0.1.0"
__author__ = "Enrico Skoruppa"

from .generators import hat_map, vec_map
from .so3 import exp_so3, log_so3, Ad_so3
from .jacobians import (
    Jr_so3, Jl_so3, Jr_inv_so3, Jl_inv_so3,
    QR_block, QL_block,
    Jr_se3, Jl_se3, Jr_inv_se3, Jl_inv_se3,
    Jr, Jl, Jr_inv, Jl_inv,
)
from .se3 import (
    exp_se3, log_se3,
    compose, inverse, relative, act,
    from_Rr, to_Rr,
)
from .adjoint import Ad, Ad_inv, ad
from .interpolate import sqrtm, power

__all__ = [
    # generators
    "hat_map", "vec_map",
    # SO(3)
    "exp_so3", "log_so3", "Ad_so3",
    # SO(3) / SE(3) Jacobians
    "Jr_so3", "Jl_so3", "Jr_inv_so3", "Jl_inv_so3",
    "QR_block", "QL_block",
    "Jr_se3", "Jl_se3", "Jr_inv_se3", "Jl_inv_se3",
    "Jr", "Jl", "Jr_inv", "Jl_inv",
    # SE(3) group
    "exp_se3", "log_se3",
    "compose", "inverse", "relative", "act",
    "from_Rr", "to_Rr",
    # adjoints
    "Ad", "Ad_inv", "ad",
    # interpolation
    "sqrtm", "power",
]
