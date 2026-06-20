"""Large/small adjoints: defining identities, homomorphism, bracket, derivative, shapes."""

import numpy as np
import pytest

import se3
from helpers import (
    BATCH_SHAPES, NONTRIVIAL_BATCH_SHAPES,
    random_twist, random_group, assert_batched_consistent,
)


# ---------------------------------------------------------------------------
# Large adjoint Ad
# ---------------------------------------------------------------------------

def test_Ad_conjugation_identity(rng):
    # g hat(X) g^{-1} = hat(Ad_g X)
    g = random_group(rng, (60,), max_angle=3.0)
    X = random_twist(rng, (60,), max_angle=3.0)
    lhs = g @ np.asarray(se3.hat_map(X)) @ np.asarray(se3.inverse(g))
    rhs = np.asarray(se3.hat_map((np.asarray(se3.Ad(g)) @ X[..., None])[..., 0]))
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)


def test_Ad_block_structure(rng):
    # Ad_g = [[R, 0], [hat(r) R, R]]
    g = random_group(rng, (20,), max_angle=3.0)
    R, r = se3.to_Rr(g)
    R = np.asarray(R)
    Ad = np.asarray(se3.Ad(g))
    np.testing.assert_allclose(Ad[..., :3, :3], R, atol=1e-13)
    np.testing.assert_allclose(Ad[..., 3:, 3:], R, atol=1e-13)
    np.testing.assert_allclose(Ad[..., :3, 3:], 0.0, atol=1e-13)
    np.testing.assert_allclose(Ad[..., 3:, :3], np.asarray(se3.hat_map(np.asarray(r))) @ R, atol=1e-13)


def test_Ad_is_homomorphism(rng):
    # Ad_{g1 g2} = Ad_{g1} Ad_{g2}
    g1 = random_group(rng, (40,), max_angle=3.0)
    g2 = random_group(rng, (40,), max_angle=3.0)
    lhs = np.asarray(se3.Ad(se3.compose(g1, g2)))
    rhs = np.asarray(se3.Ad(g1)) @ np.asarray(se3.Ad(g2))
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)


def test_Ad_inv_is_inverse_and_matches_Ad_of_inverse(rng):
    g = random_group(rng, (50,), max_angle=3.0)
    Ad = np.asarray(se3.Ad(g))
    Ad_inv = np.asarray(se3.Ad_inv(g))
    eye = np.broadcast_to(np.eye(6), (50, 6, 6))
    np.testing.assert_allclose(Ad_inv @ Ad, eye, atol=1e-10)
    np.testing.assert_allclose(Ad_inv, np.asarray(se3.Ad(se3.inverse(g))), atol=1e-10)


# ---------------------------------------------------------------------------
# Small adjoint ad
# ---------------------------------------------------------------------------

def test_ad_realises_lie_bracket(rng):
    # vec([hat(X1), hat(X2)]) = ad_{X1} X2
    X1 = random_twist(rng, (60,), max_angle=3.0)
    X2 = random_twist(rng, (60,), max_angle=3.0)
    h1 = np.asarray(se3.hat_map(X1))
    h2 = np.asarray(se3.hat_map(X2))
    bracket = np.asarray(se3.vec_map(h1 @ h2 - h2 @ h1))
    np.testing.assert_allclose(bracket, (np.asarray(se3.ad(X1)) @ X2[..., None])[..., 0], atol=1e-11)


def test_ad_is_antisymmetric(rng):
    # ad_{X1} X2 = -ad_{X2} X1
    X1 = random_twist(rng, (60,), max_angle=3.0)
    X2 = random_twist(rng, (60,), max_angle=3.0)
    a = (np.asarray(se3.ad(X1)) @ X2[..., None])[..., 0]
    b = (np.asarray(se3.ad(X2)) @ X1[..., None])[..., 0]
    np.testing.assert_allclose(a, -b, atol=1e-13)


def test_ad_is_derivative_of_Ad(rng):
    # d/dt Ad_{exp(t X)}|_{t=0} = ad_X  (central difference)
    X = random_twist(rng, (30,), max_angle=2.0)
    t = 1e-5
    Ad_p = np.asarray(se3.Ad(se3.exp_se3(t * X)))
    Ad_m = np.asarray(se3.Ad(se3.exp_se3(-t * X)))
    deriv = (Ad_p - Ad_m) / (2 * t)
    np.testing.assert_allclose(deriv, np.asarray(se3.ad(X)), atol=1e-6)


# ---------------------------------------------------------------------------
# Shape agnosticity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_Ad_vectorized(rng, shape):
    g = random_group(rng, shape, max_angle=2.8)
    assert_batched_consistent(se3.Ad, [g], [2])
    assert_batched_consistent(se3.Ad_inv, [g], [2])


@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_ad_vectorized(rng, shape):
    assert_batched_consistent(se3.ad, [random_twist(rng, shape, max_angle=2.8)], [1])


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_adjoint_output_shapes(rng, shape):
    assert np.asarray(se3.Ad(random_group(rng, shape))).shape == tuple(shape) + (6, 6)
    assert np.asarray(se3.ad(random_twist(rng, shape))).shape == tuple(shape) + (6, 6)
