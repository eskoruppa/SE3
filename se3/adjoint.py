#!/bin/env python3
"""Adjoint representations of SE(3).

The *large* adjoint ``Ad_g`` (6x6) maps twist coordinates between frames,
``g hat(X) g^{-1} = hat(Ad_g X)``; the *small* adjoint ``ad_X`` (6x6) realises
the Lie bracket, ``vec([hat(X1), hat(X2)]) = ad_{X1} X2``. Shape conventions
match `se3.py`: ``g`` is ``(..., 4, 4)``, ``X`` is ``(..., 6)``, outputs are
``(..., 6, 6)``; arbitrary leading batch axes are preserved. Each operation uses
a non-recursive ``_*_single`` core looped by a thin wrapper (numba ``cache=True``
segfaults on reload for self-recursive functions).
"""

import numpy as np
from ._pycondec import cond_jit
from .generators import hat_map


# ---------------------------------------------------------------------------
# Large adjoint Ad
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _Ad_single(g: np.ndarray) -> np.ndarray:
    R = np.ascontiguousarray(g[:3, :3])
    r = np.ascontiguousarray(g[:3, 3])
    out = np.zeros((6, 6))
    out[:3, :3] = R
    out[3:, 3:] = R
    out[3:, :3] = hat_map(r) @ R
    return out


@cond_jit(nopython=True, cache=True)
def Ad(g: np.ndarray) -> np.ndarray:
    """Large adjoint ``Ad_g = [[R, 0], [hat(r) R, R]]``. Input ``(..., 4, 4)`` -> ``(..., 6, 6)``."""
    if g.ndim == 2:
        return _Ad_single(g)
    flat = np.ascontiguousarray(g).reshape(-1, 4, 4)
    N = flat.shape[0]
    out = np.empty((N, 6, 6))
    for n in range(N):
        out[n] = _Ad_single(flat[n])
    return out.reshape(g.shape[:-2] + (6, 6))


@cond_jit(nopython=True, cache=True)
def _Ad_inv_single(g: np.ndarray) -> np.ndarray:
    Rt = np.ascontiguousarray(g[:3, :3].T)
    rr = Rt @ np.ascontiguousarray(g[:3, 3])   # R^T r
    out = np.zeros((6, 6))
    out[:3, :3] = Rt
    out[3:, 3:] = Rt
    out[3:, :3] = -(hat_map(rr) @ Rt)
    return out


@cond_jit(nopython=True, cache=True)
def Ad_inv(g: np.ndarray) -> np.ndarray:
    """Adjoint of the inverse, ``Ad_{g^{-1}} = (Ad_g)^{-1}``.

    Built directly as ``[[R^T, 0], [-hat(R^T r) R^T, R^T]]`` (avoids forming
    ``g^{-1}`` and re-deriving its blocks). Input ``(..., 4, 4)`` -> ``(..., 6, 6)``.
    """
    if g.ndim == 2:
        return _Ad_inv_single(g)
    flat = np.ascontiguousarray(g).reshape(-1, 4, 4)
    N = flat.shape[0]
    out = np.empty((N, 6, 6))
    for n in range(N):
        out[n] = _Ad_inv_single(flat[n])
    return out.reshape(g.shape[:-2] + (6, 6))


# ---------------------------------------------------------------------------
# Small adjoint ad
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _ad_single(X: np.ndarray) -> np.ndarray:
    H = hat_map(np.ascontiguousarray(X[:3]))
    V = hat_map(np.ascontiguousarray(X[3:]))
    out = np.zeros((6, 6))
    out[:3, :3] = H
    out[3:, 3:] = H
    out[3:, :3] = V
    return out


@cond_jit(nopython=True, cache=True)
def ad(X: np.ndarray) -> np.ndarray:
    """Small adjoint ``ad_X = [[hat(Omega), 0], [hat(omega), hat(Omega)]]``.

    Input ``(..., 6)`` -> ``(..., 6, 6)``.
    """
    if X.ndim == 1:
        return _ad_single(X)
    flat = np.ascontiguousarray(X).reshape(-1, 6)
    N = flat.shape[0]
    out = np.empty((N, 6, 6))
    for n in range(N):
        out[n] = _ad_single(flat[n])
    return out.reshape(X.shape[:-1] + (6, 6))
