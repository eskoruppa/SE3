"""SO(3) exp/log/adjoint: round trips (incl. near-pi), scipy cross-check, shapes."""

import numpy as np
import pytest
from scipy.linalg import expm

import se3
from helpers import (
    BATCH_SHAPES, NONTRIVIAL_BATCH_SHAPES,
    random_euler, random_rotation, assert_batched_consistent, is_rotation,
)


# ---------------------------------------------------------------------------
# exp_so3 correctness
# ---------------------------------------------------------------------------

def test_exp_so3_matches_scipy_expm(rng):
    w = random_euler(rng, (200,), max_angle=3.1)
    R = np.asarray(se3.exp_so3(w))
    H = np.asarray(se3.hat_map(w))
    expected = np.stack([expm(H[i]) for i in range(H.shape[0])])
    np.testing.assert_allclose(R, expected, atol=1e-10)


def test_exp_so3_produces_rotations(rng):
    R = random_rotation(rng, (100,), max_angle=6.0)
    assert is_rotation(R)


def test_exp_so3_zero_is_identity():
    np.testing.assert_allclose(np.asarray(se3.exp_so3(np.zeros(3))), np.eye(3), atol=1e-14)


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_log_exp_roundtrip_vector(rng, shape):
    # Recover the Euler vector; angle kept in (0, pi) for uniqueness.
    w = random_euler(rng, shape, min_angle=1e-3, max_angle=np.pi - 1e-3)
    w_rt = np.asarray(se3.log_so3(se3.exp_so3(w)))
    np.testing.assert_allclose(w_rt, w, atol=1e-9)


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_exp_log_roundtrip_matrix(rng, shape):
    # Recover the matrix; full angle range allowed.
    R = random_rotation(rng, shape, max_angle=np.pi)
    R_rt = np.asarray(se3.exp_so3(se3.log_so3(R)))
    np.testing.assert_allclose(R_rt, R, atol=1e-8)


def test_log_so3_tiny_angle(rng):
    w = random_euler(rng, (200,), min_angle=0.0, max_angle=1e-8)
    R = np.asarray(se3.exp_so3(w))
    np.testing.assert_allclose(np.asarray(se3.log_so3(R)), w, atol=1e-12)


def test_log_so3_near_pi(rng):
    axis = random_euler(rng, (500,), min_angle=1.0, max_angle=1.0)  # unit axes
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = np.pi - rng.uniform(0.0, 1e-5, size=(500, 1))
    w = axis * angle
    R = np.asarray(se3.exp_so3(w))
    R_rt = np.asarray(se3.exp_so3(se3.log_so3(R)))
    np.testing.assert_allclose(R_rt, R, atol=1e-6)


def test_log_so3_exactly_pi(rng):
    axis = rng.standard_normal((300, 3))
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    w = axis * np.pi
    R = np.asarray(se3.exp_so3(w))
    R_rt = np.asarray(se3.exp_so3(se3.log_so3(R)))
    np.testing.assert_allclose(R_rt, R, atol=1e-6)


# ---------------------------------------------------------------------------
# Adjoint of SO(3)
# ---------------------------------------------------------------------------

def test_Ad_so3_equals_rotation_and_copies(rng):
    R = random_rotation(rng, (4,), max_angle=3.0)
    Ad = np.asarray(se3.Ad_so3(R))
    np.testing.assert_array_equal(Ad, R)
    assert se3.Ad_so3(R) is not R  # must be a copy, not an alias


def test_Ad_so3_conjugation_identity(rng):
    # R hat(w) R^T = hat(R w)
    R = random_rotation(rng, (50,), max_angle=3.0)
    w = random_euler(rng, (50,), max_angle=3.0)
    lhs = R @ np.asarray(se3.hat_map(w)) @ np.swapaxes(R, -1, -2)
    rhs = np.asarray(se3.hat_map((R @ w[..., None])[..., 0]))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12)


# ---------------------------------------------------------------------------
# Shape agnosticity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_exp_so3_vectorized(rng, shape):
    assert_batched_consistent(se3.exp_so3, [random_euler(rng, shape, max_angle=4.0)], [1])


@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_log_so3_vectorized(rng, shape):
    assert_batched_consistent(se3.log_so3, [random_rotation(rng, shape, max_angle=3.0)], [2])


@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_Ad_so3_vectorized(rng, shape):
    assert_batched_consistent(se3.Ad_so3, [random_rotation(rng, shape, max_angle=3.0)], [2])


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_so3_output_shapes(rng, shape):
    assert np.asarray(se3.exp_so3(random_euler(rng, shape))).shape == tuple(shape) + (3, 3)
    assert np.asarray(se3.log_so3(random_rotation(rng, shape))).shape == tuple(shape) + (3,)
