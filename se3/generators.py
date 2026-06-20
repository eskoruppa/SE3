#!/bin/env python3

import numpy as np
from ._pycondec import cond_jit


@cond_jit(nopython=True,cache=True)
def hat_map(vX: np.ndarray) -> np.ndarray:
    """Map coordinate vector(s) to Lie-algebra generator(s).

    The last axis selects the algebra: size 3 -> so(3) (3x3 antisymmetric),
    size 6 -> se(3) (4x4, twist ordering [Omega, omega]). Any leading shape
    is preserved, so input (..., 3) -> (..., 3, 3) and (..., 6) -> (..., 4, 4).
    """
    n = vX.shape[-1]
    if n == 3:
        H = np.zeros(vX.shape[:-1] + (3, 3))
        H[..., 0, 1] = -vX[..., 2]
        H[..., 0, 2] =  vX[..., 1]
        H[..., 1, 0] =  vX[..., 2]
        H[..., 1, 2] = -vX[..., 0]
        H[..., 2, 0] = -vX[..., 1]
        H[..., 2, 1] =  vX[..., 0]
        return H
    if n == 6:
        H = np.zeros(vX.shape[:-1] + (4, 4))
        H[..., 0, 1] = -vX[..., 2]
        H[..., 0, 2] =  vX[..., 1]
        H[..., 1, 0] =  vX[..., 2]
        H[..., 1, 2] = -vX[..., 0]
        H[..., 2, 0] = -vX[..., 1]
        H[..., 2, 1] =  vX[..., 0]
        H[..., 0, 3] = vX[..., 3]
        H[..., 1, 3] = vX[..., 4]
        H[..., 2, 3] = vX[..., 5]
        return H
    raise ValueError("hat_map expects last axis of size 3 (so(3)) or 6 (se(3))")


@cond_jit(nopython=True,cache=True)
def vec_map(hX: np.ndarray) -> np.ndarray:
    """Inverse of `hat_map`: extract coordinate vector(s) from generator(s).

    Last two axes (3,3) -> so(3) vector of size 3; (4,4) -> se(3) vector of
    size 6 with twist ordering [Omega, omega]. Any leading shape is preserved.
    """
    n = hX.shape[-1]
    if n == 3:
        v = np.zeros(hX.shape[:-2] + (3,))
        v[..., 0] = hX[..., 2, 1]
        v[..., 1] = hX[..., 0, 2]
        v[..., 2] = hX[..., 1, 0]
        return v
    if n == 4:
        v = np.zeros(hX.shape[:-2] + (6,))
        v[..., 0] = hX[..., 2, 1]
        v[..., 1] = hX[..., 0, 2]
        v[..., 2] = hX[..., 1, 0]
        v[..., 3] = hX[..., 0, 3]
        v[..., 4] = hX[..., 1, 3]
        v[..., 5] = hX[..., 2, 3]
        return v
    raise ValueError("vec_map expects last two axes (3,3) (so(3)) or (4,4) (se(3))")
