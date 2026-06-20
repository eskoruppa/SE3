#!/bin/env python3
"""SO(3)/SE(3) right and left Jacobians, their inverses, and the coupling blocks.

Each operation is split into a non-recursive single-element core (``_*_single``)
and a thin batched wrapper that loops the core over arbitrary leading axes. The
wrappers must NOT call themselves: numba's ``cache=True`` produces a cache that
segfaults on reload for self-recursive functions, so batching is delegated to a
distinct core function instead.
"""

import numpy as np
from ._pycondec import cond_jit
from .generators import hat_map
from ._utils import jacobian_coeffs, jacobian_inv_coeff, qr_coeffs


# ---------------------------------------------------------------------------
# SO(3)
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _Jl_so3_single(Omega: np.ndarray) -> np.ndarray:
    a, b = jacobian_coeffs(Omega[0]*Omega[0] + Omega[1]*Omega[1] + Omega[2]*Omega[2])
    H = hat_map(Omega)
    return np.eye(3) + a * H + b * (H @ H)


@cond_jit(nopython=True, cache=True)
def Jl_so3(Omega: np.ndarray) -> np.ndarray:
    """Left Jacobian J_L of SO(3): J_L = I + a*H + b*H^2 with H = hat(Omega).

    a = (1-cos Om)/Om^2, b = (Om-sin Om)/Om^3, Om = ||Omega||. Taylor fallback
    near Om = 0. Input shape (..., 3) -> output (..., 3, 3).
    """
    if Omega.ndim == 1:
        return _Jl_so3_single(Omega)
    flat = np.ascontiguousarray(Omega).reshape(-1, 3)
    N = flat.shape[0]
    out = np.empty((N, 3, 3))
    for n in range(N):
        out[n] = _Jl_so3_single(flat[n])
    return out.reshape(Omega.shape[:-1] + (3, 3))


@cond_jit(nopython=True, cache=True)
def _Jr_so3_single(Omega: np.ndarray) -> np.ndarray:
    a, b = jacobian_coeffs(Omega[0]*Omega[0] + Omega[1]*Omega[1] + Omega[2]*Omega[2])
    H = hat_map(Omega)
    return np.eye(3) - a * H + b * (H @ H)


@cond_jit(nopython=True, cache=True)
def Jr_so3(Omega: np.ndarray) -> np.ndarray:
    """Right Jacobian J_R of SO(3): J_R = I - a*H + b*H^2 (same a, b as J_L)."""
    if Omega.ndim == 1:
        return _Jr_so3_single(Omega)
    flat = np.ascontiguousarray(Omega).reshape(-1, 3)
    N = flat.shape[0]
    out = np.empty((N, 3, 3))
    for n in range(N):
        out[n] = _Jr_so3_single(flat[n])
    return out.reshape(Omega.shape[:-1] + (3, 3))


@cond_jit(nopython=True, cache=True)
def _Jl_inv_so3_single(Omega: np.ndarray) -> np.ndarray:
    c = jacobian_inv_coeff(Omega[0]*Omega[0] + Omega[1]*Omega[1] + Omega[2]*Omega[2])
    H = hat_map(Omega)
    return np.eye(3) - 0.5 * H + c * (H @ H)


@cond_jit(nopython=True, cache=True)
def Jl_inv_so3(Omega: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian: J_L^{-1} = I - 1/2*H + c*H^2.

    c = 1/Om^2 - (1+cos Om)/(2 Om sin Om), Taylor c ~ 1/12 + Om^2/720 near 0.
    """
    if Omega.ndim == 1:
        return _Jl_inv_so3_single(Omega)
    flat = np.ascontiguousarray(Omega).reshape(-1, 3)
    N = flat.shape[0]
    out = np.empty((N, 3, 3))
    for n in range(N):
        out[n] = _Jl_inv_so3_single(flat[n])
    return out.reshape(Omega.shape[:-1] + (3, 3))


@cond_jit(nopython=True, cache=True)
def _Jr_inv_so3_single(Omega: np.ndarray) -> np.ndarray:
    c = jacobian_inv_coeff(Omega[0]*Omega[0] + Omega[1]*Omega[1] + Omega[2]*Omega[2])
    H = hat_map(Omega)
    return np.eye(3) + 0.5 * H + c * (H @ H)


@cond_jit(nopython=True, cache=True)
def Jr_inv_so3(Omega: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian: J_R^{-1} = I + 1/2*H + c*H^2 (same c as J_L^{-1})."""
    if Omega.ndim == 1:
        return _Jr_inv_so3_single(Omega)
    flat = np.ascontiguousarray(Omega).reshape(-1, 3)
    N = flat.shape[0]
    out = np.empty((N, 3, 3))
    for n in range(N):
        out[n] = _Jr_inv_so3_single(flat[n])
    return out.reshape(Omega.shape[:-1] + (3, 3))


# ---------------------------------------------------------------------------
# SE(3) off-diagonal Q blocks (rotation/translation coupling)
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _QR_block_single(X: np.ndarray) -> np.ndarray:
    Omega = X[:3]
    omega = X[3:]
    c1, c2, c3 = qr_coeffs(Omega[0]*Omega[0] + Omega[1]*Omega[1] + Omega[2]*Omega[2])
    H = hat_map(Omega)
    V = hat_map(omega)
    HV  = H @ V
    VH  = V @ H
    HVH = HV @ H
    H2V = H @ HV
    VH2 = VH @ H
    HVH2 = HVH @ H
    H2VH = H @ HVH
    return (-0.5) * V \
        + c1 * (HV + VH - HVH) \
        - c2 * (H2V + VH2 - 3.0 * HVH) \
        + c3 * (HVH2 + H2VH)


@cond_jit(nopython=True, cache=True)
def QR_block(X: np.ndarray) -> np.ndarray:
    """Lower-left 3x3 block of the SE(3) right Jacobian for twist X=[Omega, omega].

    Q_R = -1/2*V + c1(HV + VH - HVH) - c2(H^2 V + V H^2 - 3 HVH)
              + c3(H V H^2 + H^2 V H),
    with H = hat(Omega), V = hat(omega), and
        c1 = (Om-sin Om)/Om^3,
        c2 = (Om^2 + 2 cos Om - 2)/(2 Om^4),
        c3 = (2 Om - 3 sin Om + Om cos Om)/(2 Om^5).
    Input shape (..., 6) -> output (..., 3, 3).
    """
    if X.ndim == 1:
        return _QR_block_single(X)
    flat = np.ascontiguousarray(X).reshape(-1, 6)
    N = flat.shape[0]
    out = np.empty((N, 3, 3))
    for n in range(N):
        out[n] = _QR_block_single(flat[n])
    return out.reshape(X.shape[:-1] + (3, 3))


@cond_jit(nopython=True, cache=True)
def _QL_block_single(X: np.ndarray) -> np.ndarray:
    Omega = X[:3]
    omega = X[3:]
    c1, c2, c3 = qr_coeffs(Omega[0]*Omega[0] + Omega[1]*Omega[1] + Omega[2]*Omega[2])
    H = hat_map(Omega)
    V = hat_map(omega)
    HV  = H @ V
    VH  = V @ H
    HVH = HV @ H
    H2V = H @ HV
    VH2 = VH @ H
    HVH2 = HVH @ H
    H2VH = H @ HVH
    return 0.5 * V \
        + c1 * (HV + VH + HVH) \
        + c2 * (H2V + VH2 - 3.0 * HVH) \
        + c3 * (HVH2 + H2VH)


@cond_jit(nopython=True, cache=True)
def QL_block(X: np.ndarray) -> np.ndarray:
    """Lower-left 3x3 block of the SE(3) LEFT Jacobian (Barfoot/Solà form).

    Q_L = +1/2*V + c1(HV + VH + HVH) + c2(H^2 V + V H^2 - 3 HVH)
              + c3(H V H^2 + H^2 V H).
    Mirror of `QR_block` used by `Jl_se3` and `Jl_inv_se3`.
    """
    if X.ndim == 1:
        return _QL_block_single(X)
    flat = np.ascontiguousarray(X).reshape(-1, 6)
    N = flat.shape[0]
    out = np.empty((N, 3, 3))
    for n in range(N):
        out[n] = _QL_block_single(flat[n])
    return out.reshape(X.shape[:-1] + (3, 3))


# ---------------------------------------------------------------------------
# SE(3) Jacobians (block-lower-triangular 6x6)
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def _Jl_se3_single(X: np.ndarray) -> np.ndarray:
    JL = _Jl_so3_single(X[:3])
    Q = _QL_block_single(X)
    M = np.zeros((6, 6))
    M[:3, :3] = JL
    M[3:, :3] = Q
    M[3:, 3:] = JL
    return M


@cond_jit(nopython=True, cache=True)
def Jl_se3(X: np.ndarray) -> np.ndarray:
    """Left Jacobian of SE(3); X shape (..., 6) -> (..., 6, 6)."""
    if X.ndim == 1:
        return _Jl_se3_single(X)
    flat = np.ascontiguousarray(X).reshape(-1, 6)
    N = flat.shape[0]
    out = np.empty((N, 6, 6))
    for n in range(N):
        out[n] = _Jl_se3_single(flat[n])
    return out.reshape(X.shape[:-1] + (6, 6))


@cond_jit(nopython=True, cache=True)
def _Jr_se3_single(X: np.ndarray) -> np.ndarray:
    JR = _Jr_so3_single(X[:3])
    Q = _QR_block_single(X)
    M = np.zeros((6, 6))
    M[:3, :3] = JR
    M[3:, :3] = Q
    M[3:, 3:] = JR
    return M


@cond_jit(nopython=True, cache=True)
def Jr_se3(X: np.ndarray) -> np.ndarray:
    """Right Jacobian of SE(3); X shape (..., 6) -> (..., 6, 6)."""
    if X.ndim == 1:
        return _Jr_se3_single(X)
    flat = np.ascontiguousarray(X).reshape(-1, 6)
    N = flat.shape[0]
    out = np.empty((N, 6, 6))
    for n in range(N):
        out[n] = _Jr_se3_single(flat[n])
    return out.reshape(X.shape[:-1] + (6, 6))


@cond_jit(nopython=True, cache=True)
def _Jl_inv_se3_single(X: np.ndarray) -> np.ndarray:
    JLi = _Jl_inv_so3_single(X[:3])
    Q = _QL_block_single(X)
    M = np.zeros((6, 6))
    M[:3, :3] = JLi
    M[3:, :3] = -(JLi @ Q @ JLi)
    M[3:, 3:] = JLi
    return M


@cond_jit(nopython=True, cache=True)
def Jl_inv_se3(X: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian of SE(3) via block-triangular inversion:
    diagonal = J_L^{-1}, lower-left = -J_L^{-1} Q_L J_L^{-1}."""
    if X.ndim == 1:
        return _Jl_inv_se3_single(X)
    flat = np.ascontiguousarray(X).reshape(-1, 6)
    N = flat.shape[0]
    out = np.empty((N, 6, 6))
    for n in range(N):
        out[n] = _Jl_inv_se3_single(flat[n])
    return out.reshape(X.shape[:-1] + (6, 6))


@cond_jit(nopython=True, cache=True)
def _Jr_inv_se3_single(X: np.ndarray) -> np.ndarray:
    JRi = _Jr_inv_so3_single(X[:3])
    Q = _QR_block_single(X)
    M = np.zeros((6, 6))
    M[:3, :3] = JRi
    M[3:, :3] = -(JRi @ Q @ JRi)
    M[3:, 3:] = JRi
    return M


@cond_jit(nopython=True, cache=True)
def Jr_inv_se3(X: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian of SE(3) via block-triangular inversion:
    diagonal = J_R^{-1}, lower-left = -J_R^{-1} Q_R J_R^{-1}."""
    if X.ndim == 1:
        return _Jr_inv_se3_single(X)
    flat = np.ascontiguousarray(X).reshape(-1, 6)
    N = flat.shape[0]
    out = np.empty((N, 6, 6))
    for n in range(N):
        out[n] = _Jr_inv_se3_single(flat[n])
    return out.reshape(X.shape[:-1] + (6, 6))


# ---------------------------------------------------------------------------
# Shape-dispatching wrappers: pick SO(3) (last axis = 3) or SE(3) (last axis = 6)
# (Non-recursive: safe to cache directly.)
# ---------------------------------------------------------------------------

@cond_jit(nopython=True, cache=True)
def Jl(X: np.ndarray) -> np.ndarray:
    """Left Jacobian; SO(3) for last-axis 3, SE(3) for last-axis 6."""
    if X.shape[-1] == 3:
        return Jl_so3(X)
    return Jl_se3(X)


@cond_jit(nopython=True, cache=True)
def Jr(X: np.ndarray) -> np.ndarray:
    """Right Jacobian; SO(3) for last-axis 3, SE(3) for last-axis 6."""
    if X.shape[-1] == 3:
        return Jr_so3(X)
    return Jr_se3(X)


@cond_jit(nopython=True, cache=True)
def Jl_inv(X: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian; SO(3) for last-axis 3, SE(3) for last-axis 6."""
    if X.shape[-1] == 3:
        return Jl_inv_so3(X)
    return Jl_inv_se3(X)


@cond_jit(nopython=True, cache=True)
def Jr_inv(X: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian; SO(3) for last-axis 3, SE(3) for last-axis 6."""
    if X.shape[-1] == 3:
        return Jr_inv_so3(X)
    return Jr_inv_se3(X)
