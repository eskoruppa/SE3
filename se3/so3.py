#!/bin/env python3
"""SO(3): exponential / logarithm maps and the adjoint.

Shape convention (matching `generators.py` and `jacobians.py`): an Euler vector
carries its three components on the last axis, ``Omega.shape == (..., 3)``, and a
rotation matrix on the last two, ``R.shape == (..., 3, 3)``. Every function
preserves arbitrary leading batch axes: a non-recursive single-element core
(``_*_single``) does the work and a thin wrapper loops it over the batch. The
wrappers deliberately avoid self-recursion (numba ``cache=True`` mis-compiles
recursive functions and segfaults on cache reload).
"""

import numpy as np
from ._pycondec import cond_jit
from .generators import hat_map, vec_map
from ._utils import rodrigues_coeffs


# ---------------------------------------------------------------------------
# Exponential map  exp : so(3) -> SO(3)
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _exp_so3_single(Omega: np.ndarray) -> np.ndarray:
    Om2 = Omega[0] * Omega[0] + Omega[1] * Omega[1] + Omega[2] * Omega[2]
    s1, s2 = rodrigues_coeffs(Om2)
    H = hat_map(Omega)
    return np.eye(3) + s1 * H + s2 * (H @ H)


@cond_jit(nopython=True, cache=True)
def exp_so3(Omega: np.ndarray) -> np.ndarray:
    """Rotation matrix ``R = exp(hat(Omega))`` via Rodrigues' formula.

    ``R = I + s1*H + s2*H**2`` with ``H = hat(Omega)`` and the angle-dependent
    coefficients ``s1, s2`` (Taylor-stabilised near ``Omega = 0``).
    Input shape ``(..., 3)`` -> output ``(..., 3, 3)``.
    """
    if Omega.ndim == 1:
        return _exp_so3_single(Omega)
    flat = np.ascontiguousarray(Omega).reshape(-1, 3)
    N = flat.shape[0]
    out = np.empty((N, 3, 3))
    for n in range(N):
        out[n] = _exp_so3_single(flat[n])
    return out.reshape(Omega.shape[:-1] + (3, 3))


# ---------------------------------------------------------------------------
# Logarithm map  log : SO(3) -> so(3)
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _log_so3_single(R: np.ndarray) -> np.ndarray:
    out = np.empty(3)
    # Skew part: w = vec(R - R^T) = 2 sin(Om) * axis.
    wx = R[2, 1] - R[1, 2]
    wy = R[0, 2] - R[2, 0]
    wz = R[1, 0] - R[0, 1]
    s = np.sqrt(wx * wx + wy * wy + wz * wz)   # = 2|sin Om|
    c = R[0, 0] + R[1, 1] + R[2, 2] - 1.0      # = 2 cos Om
    Om = np.arctan2(s, c)                      # angle in [0, pi]

    if s < 1e-7 and c > 0.0:
        # Om ~ 0: Omega = (Om / 2 sin Om) * w, with Om/(2 sin Om) -> 1/2.
        f = 0.5 + Om * Om / 12.0
        out[0] = f * wx
        out[1] = f * wy
        out[2] = f * wz
        return out

    if Om < np.pi - 1e-6:
        # General case: Omega = Om * axis = (Om / s) * w.
        f = Om / s
        out[0] = f * wx
        out[1] = f * wy
        out[2] = f * wz
        return out

    # Near Om = pi: recover the axis from the symmetric part.
    # (R + R^T)/2 = cos(Om) I + (1-cos Om) k k^T  =>  k k^T = (S - cos I)/(1-cos).
    cost = 0.5 * c
    denom = 1.0 - cost
    kx2 = (R[0, 0] - cost) / denom
    ky2 = (R[1, 1] - cost) / denom
    kz2 = (R[2, 2] - cost) / denom
    kxy = 0.5 * (R[0, 1] + R[1, 0]) / denom
    kxz = 0.5 * (R[0, 2] + R[2, 0]) / denom
    kyz = 0.5 * (R[1, 2] + R[2, 1]) / denom
    # Use the largest diagonal entry as pivot for sign-stable extraction.
    if kx2 >= ky2 and kx2 >= kz2:
        kx = np.sqrt(max(kx2, 0.0))
        ky = kxy / kx
        kz = kxz / kx
    elif ky2 >= kz2:
        ky = np.sqrt(max(ky2, 0.0))
        kx = kxy / ky
        kz = kyz / ky
    else:
        kz = np.sqrt(max(kz2, 0.0))
        kx = kxz / kz
        ky = kyz / kz
    # Fix the overall sign so the axis agrees with the (tiny) skew part.
    if kx * wx + ky * wy + kz * wz < 0.0:
        kx, ky, kz = -kx, -ky, -kz
    out[0] = Om * kx
    out[1] = Om * ky
    out[2] = Om * kz
    return out


@cond_jit(nopython=True, cache=True)
def log_so3(R: np.ndarray) -> np.ndarray:
    """Euler vector ``Omega`` such that ``exp(hat(Omega)) = R`` (inverse Rodrigues).

    Robust over the full angle range: a Taylor branch near ``Om = 0`` and a
    dedicated eigen-axis branch near ``Om = pi`` (where ``R - R^T`` vanishes and
    the naive formula is singular). Input ``(..., 3, 3)`` -> output ``(..., 3)``.
    """
    if R.ndim == 2:
        return _log_so3_single(R)
    flat = np.ascontiguousarray(R).reshape(-1, 3, 3)
    N = flat.shape[0]
    out = np.empty((N, 3))
    for n in range(N):
        out[n] = _log_so3_single(flat[n])
    return out.reshape(R.shape[:-2] + (3,))


# ---------------------------------------------------------------------------
# Adjoint of SO(3)  (non-recursive: safe to cache directly)
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def Ad_so3(R: np.ndarray) -> np.ndarray:
    """Adjoint of ``R``: the 3x3 matrix acting on Euler vectors by ``Omega -> R Omega``.

    For SO(3) the adjoint coincides with the rotation itself, since
    ``R hat(Omega) R^T = hat(R Omega)``. Returned as a copy so callers may not
    alias the input. Input ``(..., 3, 3)`` -> output ``(..., 3, 3)``.
    """
    return R.copy()
