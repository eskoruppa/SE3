#!/bin/env python3
"""SE(3): the group itself — exp/log, composition, inverse, action on points.

Group elements are stored as ``(..., 4, 4)`` homogeneous matrices

    g = [[R, r],
         [0, 1]],   R in SO(3),  r in R^3,

and twist coordinates as ``(..., 6)`` six-vectors ``X = [Omega, omega]`` (rotation
first, translation-screw second), matching `generators.py`. Every function
preserves arbitrary leading batch axes. Functions whose batched form would be
self-recursive delegate the single-element work to a ``_*_single`` core (numba
``cache=True`` segfaults on reload for self-recursive functions).
"""

import numpy as np
from ._pycondec import cond_jit
from .so3 import exp_so3, log_so3
from .jacobians import Jl_so3, Jl_inv_so3


# ---------------------------------------------------------------------------
# Exponential / logarithm  se(3) <-> SE(3)
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _exp_se3_single(X: np.ndarray) -> np.ndarray:
    Omega = X[:3]
    omega = X[3:]
    out = np.eye(4)
    out[:3, :3] = exp_so3(Omega)
    out[:3, 3] = Jl_so3(Omega) @ omega
    return out


@cond_jit(nopython=True, cache=True)
def exp_se3(X: np.ndarray) -> np.ndarray:
    """Group element ``g = exp(hat(X))`` for twist ``X = [Omega, omega]``.

    ``g = [[R, J_L(Omega) omega], [0, 1]]`` with ``R = exp(hat(Omega))``.
    Input ``(..., 6)`` -> output ``(..., 4, 4)``.
    """
    if X.ndim == 1:
        return _exp_se3_single(X)
    flat = np.ascontiguousarray(X).reshape(-1, 6)
    N = flat.shape[0]
    out = np.empty((N, 4, 4))
    for n in range(N):
        out[n] = _exp_se3_single(flat[n])
    return out.reshape(X.shape[:-1] + (4, 4))


@cond_jit(nopython=True, cache=True)
def _log_se3_single(g: np.ndarray) -> np.ndarray:
    Omega = log_so3(np.ascontiguousarray(g[:3, :3]))
    out = np.empty(6)
    out[:3] = Omega
    out[3:] = Jl_inv_so3(Omega) @ np.ascontiguousarray(g[:3, 3])
    return out


@cond_jit(nopython=True, cache=True)
def log_se3(g: np.ndarray) -> np.ndarray:
    """Twist ``X = [Omega, omega]`` such that ``exp(hat(X)) = g``.

    ``Omega = log(R)`` and ``omega = J_L(Omega)^{-1} r``.
    Input ``(..., 4, 4)`` -> output ``(..., 6)``.
    """
    if g.ndim == 2:
        return _log_se3_single(g)
    flat = np.ascontiguousarray(g).reshape(-1, 4, 4)
    N = flat.shape[0]
    out = np.empty((N, 6))
    for n in range(N):
        out[n] = _log_se3_single(flat[n])
    return out.reshape(g.shape[:-2] + (6,))


# ---------------------------------------------------------------------------
# Group operations
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def compose(g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Group product ``g1 @ g2``.

    Batched over matching leading axes; a single ``(4, 4)`` element on either
    side broadcasts against a batch on the other.
    """
    if g1.ndim == 2 and g2.ndim == 2:
        return g1 @ g2
    if g1.ndim == 2:
        f2 = np.ascontiguousarray(g2).reshape(-1, 4, 4)
        N = f2.shape[0]
        out = np.empty((N, 4, 4))
        for n in range(N):
            out[n] = g1 @ f2[n]
        return out.reshape(g2.shape)
    if g2.ndim == 2:
        f1 = np.ascontiguousarray(g1).reshape(-1, 4, 4)
        N = f1.shape[0]
        out = np.empty((N, 4, 4))
        for n in range(N):
            out[n] = f1[n] @ g2
        return out.reshape(g1.shape)
    f1 = np.ascontiguousarray(g1).reshape(-1, 4, 4)
    f2 = np.ascontiguousarray(g2).reshape(-1, 4, 4)
    N = f1.shape[0]
    out = np.empty((N, 4, 4))
    for n in range(N):
        out[n] = f1[n] @ f2[n]
    return out.reshape(g1.shape)


@cond_jit(nopython=True, cache=True)
def _inverse_single(g: np.ndarray) -> np.ndarray:
    Rt = np.ascontiguousarray(g[:3, :3].T)
    r = np.ascontiguousarray(g[:3, 3])
    out = np.eye(4)
    out[:3, :3] = Rt
    out[:3, 3] = -(Rt @ r)
    return out


@cond_jit(nopython=True, cache=True)
def inverse(g: np.ndarray) -> np.ndarray:
    """Group inverse ``g^{-1} = [[R^T, -R^T r], [0, 1]]``. Input/output ``(..., 4, 4)``."""
    if g.ndim == 2:
        return _inverse_single(g)
    flat = np.ascontiguousarray(g).reshape(-1, 4, 4)
    N = flat.shape[0]
    out = np.empty((N, 4, 4))
    for n in range(N):
        out[n] = _inverse_single(flat[n])
    return out.reshape(g.shape)


@cond_jit(nopython=True, cache=True)
def relative(g_a: np.ndarray, g_b: np.ndarray) -> np.ndarray:
    """Relative transformation ``g_a^{-1} g_b`` (the junction taking frame a to b)."""
    return compose(inverse(g_a), g_b)


@cond_jit(nopython=True, cache=True)
def act(g: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Apply ``g`` to 3-point(s): ``p -> R p + r``.

    ``g`` is ``(..., 4, 4)`` and ``p`` is ``(..., 3)``; a single ``g`` broadcasts
    over a batch of points and vice versa. Output matches the point shape.
    """
    if g.ndim == 2 and p.ndim == 1:
        return np.ascontiguousarray(g[:3, :3]) @ p + g[:3, 3]
    if g.ndim == 2:
        R = np.ascontiguousarray(g[:3, :3])
        r = np.ascontiguousarray(g[:3, 3])
        fp = np.ascontiguousarray(p).reshape(-1, 3)
        N = fp.shape[0]
        out = np.empty((N, 3))
        for n in range(N):
            out[n] = R @ fp[n] + r
        return out.reshape(p.shape)
    if p.ndim == 1:
        fg = np.ascontiguousarray(g).reshape(-1, 4, 4)
        N = fg.shape[0]
        out = np.empty((N, 3))
        for n in range(N):
            out[n] = np.ascontiguousarray(fg[n][:3, :3]) @ p + fg[n][:3, 3]
        return out.reshape(g.shape[:-2] + (3,))
    fg = np.ascontiguousarray(g).reshape(-1, 4, 4)
    fp = np.ascontiguousarray(p).reshape(-1, 3)
    N = fg.shape[0]
    out = np.empty((N, 3))
    for n in range(N):
        out[n] = np.ascontiguousarray(fg[n][:3, :3]) @ fp[n] + fg[n][:3, 3]
    return out.reshape(p.shape)


# ---------------------------------------------------------------------------
# Packing helpers  (R, r) <-> g
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _from_Rr_single(R: np.ndarray, r: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = R
    out[:3, 3] = r
    return out


@cond_jit(nopython=True, cache=True)
def from_Rr(R: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Assemble ``g`` from rotation ``R`` ``(..., 3, 3)`` and translation ``r`` ``(..., 3)``."""
    if R.ndim == 2:
        return _from_Rr_single(R, r)
    fR = np.ascontiguousarray(R).reshape(-1, 3, 3)
    fr = np.ascontiguousarray(r).reshape(-1, 3)
    N = fR.shape[0]
    out = np.empty((N, 4, 4))
    for n in range(N):
        out[n] = _from_Rr_single(fR[n], fr[n])
    return out.reshape(R.shape[:-2] + (4, 4))


@cond_jit(nopython=True, cache=True)
def to_Rr(g: np.ndarray):
    """Split ``g`` into rotation ``R`` ``(..., 3, 3)`` and translation ``r`` ``(..., 3)``."""
    if g.ndim == 2:
        return np.ascontiguousarray(g[:3, :3]), np.ascontiguousarray(g[:3, 3])
    flat = np.ascontiguousarray(g).reshape(-1, 4, 4)
    N = flat.shape[0]
    Rout = np.empty((N, 3, 3))
    rout = np.empty((N, 3))
    for n in range(N):
        Rout[n] = flat[n][:3, :3]
        rout[n] = flat[n][:3, 3]
    return (Rout.reshape(g.shape[:-2] + (3, 3)),
            rout.reshape(g.shape[:-2] + (3,)))
