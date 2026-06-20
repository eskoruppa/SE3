"""hat/vec maps on so(3) and se(3): round trips, defining identities, shapes."""

import numpy as np
import pytest

import se3
from helpers import (
    BATCH_SHAPES, NONTRIVIAL_BATCH_SHAPES,
    random_euler, random_twist, random_rotation,
    assert_batched_consistent,
)


# ---------------------------------------------------------------------------
# Round trips  vec(hat(.)) = id
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_hatvec_roundtrip_so3(rng, shape):
    w = random_euler(rng, shape, max_angle=5.0)
    back = np.asarray(se3.vec_map(se3.hat_map(w)))
    np.testing.assert_allclose(back, w, atol=1e-12)


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_hatvec_roundtrip_se3(rng, shape):
    X = random_twist(rng, shape, max_angle=5.0)
    back = np.asarray(se3.vec_map(se3.hat_map(X)))
    np.testing.assert_allclose(back, X, atol=1e-12)


# ---------------------------------------------------------------------------
# Defining structural identities
# ---------------------------------------------------------------------------

def test_so3_generator_is_antisymmetric(rng):
    H = np.asarray(se3.hat_map(random_euler(rng, (10,), max_angle=5.0)))
    np.testing.assert_allclose(H, -np.swapaxes(H, -1, -2), atol=1e-14)


def test_so3_liebracket_is_cross_product(rng):
    # vec([hat(a), hat(b)]) = hat(a) b = a x b
    a = random_euler(rng, (50,), max_angle=3.0)
    b = random_euler(rng, (50,), max_angle=3.0)
    Ha = np.asarray(se3.hat_map(a))
    Hb = np.asarray(se3.hat_map(b))
    bracket = np.asarray(se3.vec_map(Ha @ Hb - Hb @ Ha))
    np.testing.assert_allclose(bracket, np.cross(a, b), atol=1e-12)
    np.testing.assert_allclose((Ha @ b[..., None])[..., 0], np.cross(a, b), atol=1e-12)


def test_se3_generator_block_structure(rng):
    X = random_twist(rng, (8,), max_angle=3.0)
    H = np.asarray(se3.hat_map(X))
    # top-left 3x3 is hat(Omega), top-right column is omega, bottom row is zero.
    np.testing.assert_allclose(H[..., :3, :3], se3.hat_map(X[..., :3]), atol=1e-14)
    np.testing.assert_allclose(H[..., :3, 3], X[..., 3:], atol=1e-14)
    np.testing.assert_allclose(H[..., 3, :], 0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# Shape agnosticity (vectorized == element-wise)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_hat_map_vectorized(rng, shape):
    assert_batched_consistent(se3.hat_map, [random_euler(rng, shape, max_angle=4.0)], [1])
    assert_batched_consistent(se3.hat_map, [random_twist(rng, shape, max_angle=4.0)], [1])


@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_vec_map_vectorized(rng, shape):
    assert_batched_consistent(se3.vec_map, [se3.hat_map(random_euler(rng, shape, max_angle=4.0))], [2])
    assert_batched_consistent(se3.vec_map, [se3.hat_map(random_twist(rng, shape, max_angle=4.0))], [2])


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_hat_map_output_shapes(rng, shape):
    assert np.asarray(se3.hat_map(random_euler(rng, shape))).shape == tuple(shape) + (3, 3)
    assert np.asarray(se3.hat_map(random_twist(rng, shape))).shape == tuple(shape) + (4, 4)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_hat_map_rejects_bad_axis():
    with pytest.raises(Exception):
        se3.hat_map(np.zeros(4))


def test_vec_map_rejects_bad_axis():
    with pytest.raises(Exception):
        se3.vec_map(np.zeros((5, 5)))
