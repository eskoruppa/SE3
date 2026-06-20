"""Shared constructors and assertions for the SE(3) test-suite.

The key utility is :func:`assert_batched_consistent`, which verifies that a
function applied to a batched input equals the same function applied element by
element and stacked back together. That single check pins down both the output
shape *and* the correctness of every vectorized code path, so the per-function
test modules can lean on it for shape-agnosticity coverage.
"""

import numpy as np

import se3

# Leading batch shapes exercised everywhere. Includes the scalar case (),
# trivial/degenerate batch dims, and genuinely multi-dimensional batches.
BATCH_SHAPES = [(), (1,), (5,), (2, 3), (2, 1, 4)]

# Batch shapes that actually have elements to loop over (drops the scalar case).
NONTRIVIAL_BATCH_SHAPES = [s for s in BATCH_SHAPES if s != ()]


# ---------------------------------------------------------------------------
# Random constructors (all accept an explicit leading batch `shape`)
# ---------------------------------------------------------------------------

def random_euler(rng, shape=(), min_angle=0.0, max_angle=2.8):
    """Random Euler vectors ``(*shape, 3)`` with rotation angle in the given range."""
    axis = rng.standard_normal(tuple(shape) + (3,))
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = rng.uniform(min_angle, max_angle, size=tuple(shape) + (1,))
    return axis * angle


def random_twist(rng, shape=(), min_angle=0.0, max_angle=2.8, trans_scale=1.0):
    """Random se(3) twists ``(*shape, 6)`` = [Omega, omega]."""
    Omega = random_euler(rng, shape, min_angle, max_angle)
    omega = rng.standard_normal(tuple(shape) + (3,)) * trans_scale
    return np.concatenate([Omega, omega], axis=-1)


def random_rotation(rng, shape=(), **kw):
    """Random SO(3) matrices ``(*shape, 3, 3)``."""
    return np.asarray(se3.exp_so3(random_euler(rng, shape, **kw)))


def random_group(rng, shape=(), **kw):
    """Random SE(3) elements ``(*shape, 4, 4)``."""
    return np.asarray(se3.exp_se3(random_twist(rng, shape, **kw)))


def random_points(rng, shape=()):
    """Random 3-points ``(*shape, 3)``."""
    return rng.standard_normal(tuple(shape) + (3,))


# ---------------------------------------------------------------------------
# Core assertion: vectorized call == element-wise application
# ---------------------------------------------------------------------------

def _batch_shape(arr, core_ndim):
    return arr.shape[: arr.ndim - core_ndim] if core_ndim else arr.shape


def assert_batched_consistent(func, arrays, core_ndims, atol=1e-10, rtol=1e-10):
    """Assert ``func`` is a pure vectorization of its single-element behaviour.

    Parameters
    ----------
    func : callable
        The function under test (extra scalar arguments should be bound via a
        lambda/closure so that ``func`` only receives the batched arrays).
    arrays : sequence of np.ndarray
        Inputs sharing a common leading batch shape.
    core_ndims : sequence of int
        Number of trailing "core" axes for each input (1 for a 3/6-vector,
        2 for a 3x3/4x4/6x6 matrix).

    The batched output of ``func`` is compared against the result of looping
    over every batch index and calling ``func`` on the individual elements.
    Tuple outputs (e.g. ``to_Rr``) are handled component-wise.
    """
    arrays = [np.asarray(a) for a in arrays]
    bshape = _batch_shape(arrays[0], core_ndims[0])
    # Every array must agree on the batch shape.
    for a, c in zip(arrays, core_ndims):
        assert _batch_shape(a, c) == bshape

    if bshape == ():
        return  # nothing to vectorize over

    full = func(*arrays)
    idxs = list(np.ndindex(bshape))
    elem = [func(*[a[idx] for a in arrays]) for idx in idxs]

    components = range(len(full)) if isinstance(full, tuple) else None
    if components is None:
        full = np.asarray(full)
        core_shape = np.asarray(elem[0]).shape
        expected = np.empty(bshape + core_shape, dtype=full.dtype)
        for idx, e in zip(idxs, elem):
            expected[idx] = np.asarray(e)
        assert full.shape == bshape + core_shape
        np.testing.assert_allclose(full, expected, atol=atol, rtol=rtol)
    else:
        for j in components:
            fj = np.asarray(full[j])
            core_shape = np.asarray(elem[0][j]).shape
            expected = np.empty(bshape + core_shape, dtype=fj.dtype)
            for idx, e in zip(idxs, elem):
                expected[idx] = np.asarray(e[j])
            assert fj.shape == bshape + core_shape
            np.testing.assert_allclose(fj, expected, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# Small linear-algebra helpers
# ---------------------------------------------------------------------------

def is_rotation(R, atol=1e-9):
    """True if ``R`` is a proper rotation: ``R R^T = I`` and ``det R = +1``."""
    R = np.asarray(R)
    eye = np.broadcast_to(np.eye(3), R.shape)
    ortho = np.allclose(np.swapaxes(R, -1, -2) @ R, eye, atol=atol)
    return ortho and np.allclose(np.linalg.det(R), 1.0, atol=atol)


def is_se3(g, atol=1e-9):
    """True if ``g`` is a valid SE(3) element (rotation block + [0,0,0,1] row)."""
    g = np.asarray(g)
    R = g[..., :3, :3]
    bottom = g[..., 3, :]
    ref = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), bottom.shape)
    return is_rotation(R, atol) and np.allclose(bottom, ref, atol=atol)
