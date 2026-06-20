#!/bin/env python3
"""Shared scalar numerics for the closed-form SO(3)/SE(3) maps.

Every group/algebra formula in this package is a power series in the rotation
angle ``Om = ||Omega||`` whose closed form divides by ``Om``, ``sin Om``,
``Om**3`` or ``Om**5`` and is therefore singular as ``Om -> 0``. The helpers
below return the angle-dependent *coefficients* of those series and switch to a
Taylor expansion below a small-angle threshold, so the callers in `so3.py`,
`jacobians.py` and `se3.py` never have to repeat the branch.

All helpers take the *squared* angle ``Om2 = ||Omega||**2`` (cheaper, avoids a
spurious sqrt in the Taylor branch) and return plain Python floats / tuples, so
they compose inside ``@cond_jit(nopython=True)`` loops. They are scalar by
design; the shape-agnostic batching lives in the array-valued callers.
"""

import numpy as np
from ._pycondec import cond_jit

# Squared-angle thresholds below which the Taylor branch is used. The looser
# value covers coefficients that only suffer the (1-cos)/Om**2 cancellation;
# the tighter value covers coefficients that also divide by sin Om or by higher
# powers of Om and therefore lose precision sooner.
ANGLE_SQ_TINY = 1e-12
ANGLE_SQ_SMALL = 1e-8


@cond_jit(nopython=True, cache=True)
def rodrigues_coeffs(Om2: float):
    """Coefficients of the SO(3) exponential ``R = I + s1*H + s2*H**2``.

    ``s1 = sin(Om)/Om`` and ``s2 = (1-cos Om)/Om**2`` with ``Om = sqrt(Om2)``.
    """
    if Om2 < ANGLE_SQ_TINY:
        s1 = 1.0 - Om2 / 6.0
        s2 = 0.5 - Om2 / 24.0
    else:
        Om = np.sqrt(Om2)
        s1 = np.sin(Om) / Om
        s2 = (1.0 - np.cos(Om)) / Om2
    return s1, s2


@cond_jit(nopython=True, cache=True)
def jacobian_coeffs(Om2: float):
    """Coefficients ``(a, b)`` of the SO(3) Jacobians.

    ``J_L = I + a*H + b*H**2`` and ``J_R = I - a*H + b*H**2`` with
    ``a = (1-cos Om)/Om**2`` and ``b = (Om-sin Om)/Om**3``.
    """
    if Om2 < ANGLE_SQ_TINY:
        a = 0.5 - Om2 / 24.0
        b = 1.0 / 6.0 - Om2 / 120.0
    else:
        Om = np.sqrt(Om2)
        a = (1.0 - np.cos(Om)) / Om2
        b = (Om - np.sin(Om)) / (Om2 * Om)
    return a, b


@cond_jit(nopython=True, cache=True)
def jacobian_inv_coeff(Om2: float) -> float:
    """Coefficient ``c`` of the inverse SO(3) Jacobians.

    ``J_L^{-1} = I - 1/2*H + c*H**2`` and ``J_R^{-1} = I + 1/2*H + c*H**2``
    with ``c = 1/Om**2 - (1+cos Om)/(2 Om sin Om)``.
    """
    if Om2 < ANGLE_SQ_SMALL:
        c = 1.0 / 12.0 + Om2 / 720.0
    else:
        Om = np.sqrt(Om2)
        c = 1.0 / Om2 - (1.0 + np.cos(Om)) / (2.0 * Om * np.sin(Om))
    return c


@cond_jit(nopython=True, cache=True)
def qr_coeffs(Om2: float):
    """Coefficients ``(c1, c2, c3)`` of the SE(3) Jacobian off-diagonal block.

    ``c1 = (Om-sin Om)/Om**3``,
    ``c2 = (Om**2 + 2 cos Om - 2)/(2 Om**4)``,
    ``c3 = (2 Om - 3 sin Om + Om cos Om)/(2 Om**5)``.
    """
    if Om2 < ANGLE_SQ_SMALL:
        c1 = 1.0 / 6.0 - Om2 / 120.0
        c2 = 1.0 / 24.0 - Om2 / 720.0
        c3 = 1.0 / 120.0 - Om2 / 2520.0
    else:
        Om = np.sqrt(Om2)
        sO = np.sin(Om)
        cO = np.cos(Om)
        c1 = (Om - sO) / (Om2 * Om)
        c2 = (Om2 + 2.0 * cO - 2.0) / (2.0 * Om2 * Om2)
        c3 = (2.0 * Om - 3.0 * sO + Om * cO) / (2.0 * Om2 * Om2 * Om)
    return c1, c2, c3
