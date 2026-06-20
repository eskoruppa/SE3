"""SO(3)/SE(3) Jacobians: inter-relations, inverses, BCH linearizations, shapes."""

import numpy as np
import pytest

import se3
from helpers import (
    BATCH_SHAPES, NONTRIVIAL_BATCH_SHAPES,
    random_euler, random_twist, assert_batched_consistent,
)


# ===========================================================================
# SO(3) Jacobians
# ===========================================================================

def test_jr_jl_so3_zero_is_identity():
    np.testing.assert_allclose(np.asarray(se3.Jr_so3(np.zeros(3))), np.eye(3), atol=1e-14)
    np.testing.assert_allclose(np.asarray(se3.Jl_so3(np.zeros(3))), np.eye(3), atol=1e-14)


def test_jl_so3_relations(rng):
    # J_L(w) = J_R(-w) = J_R(w)^T = R J_R(w)
    w = random_euler(rng, (100,), max_angle=3.0)
    Jr = np.asarray(se3.Jr_so3(w))
    Jl = np.asarray(se3.Jl_so3(w))
    R = np.asarray(se3.exp_so3(w))
    np.testing.assert_allclose(Jl, np.asarray(se3.Jr_so3(-w)), atol=1e-12)
    np.testing.assert_allclose(Jl, np.swapaxes(Jr, -1, -2), atol=1e-12)
    np.testing.assert_allclose(Jl, R @ Jr, atol=1e-12)


def test_jr_jl_inv_so3_are_inverses(rng):
    w = random_euler(rng, (100,), max_angle=3.0)
    eye = np.broadcast_to(np.eye(3), (100, 3, 3))
    np.testing.assert_allclose(np.asarray(se3.Jr_inv_so3(w)) @ np.asarray(se3.Jr_so3(w)), eye, atol=1e-10)
    np.testing.assert_allclose(np.asarray(se3.Jl_inv_so3(w)) @ np.asarray(se3.Jl_so3(w)), eye, atol=1e-10)


def test_jr_inv_so3_matches_numpy_inverse(rng):
    w = random_euler(rng, (100,), min_angle=1e-2, max_angle=3.0)
    np.testing.assert_allclose(np.asarray(se3.Jr_inv_so3(w)), np.linalg.inv(np.asarray(se3.Jr_so3(w))), atol=1e-9)


def test_so3_right_jacobian_bch(rng):
    # exp(hat(w + dw)) ~ exp(hat w) exp(hat(Jr(w) dw))  for small dw
    w = random_euler(rng, (40,), max_angle=2.5)
    dw = rng.standard_normal((40, 3)) * 1e-6
    lhs = np.asarray(se3.exp_so3(w + dw))
    rhs = np.asarray(se3.exp_so3(w)) @ np.asarray(se3.exp_so3((np.asarray(se3.Jr_so3(w)) @ dw[..., None])[..., 0]))
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


def test_so3_left_jacobian_bch(rng):
    # exp(hat(w + dw)) ~ exp(hat(Jl(w) dw)) exp(hat w)
    w = random_euler(rng, (40,), max_angle=2.5)
    dw = rng.standard_normal((40, 3)) * 1e-6
    lhs = np.asarray(se3.exp_so3(w + dw))
    rhs = np.asarray(se3.exp_so3((np.asarray(se3.Jl_so3(w)) @ dw[..., None])[..., 0])) @ np.asarray(se3.exp_so3(w))
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


# ===========================================================================
# SE(3) Jacobians
# ===========================================================================

def test_jr_jl_se3_zero_is_identity():
    np.testing.assert_allclose(np.asarray(se3.Jr_se3(np.zeros(6))), np.eye(6), atol=1e-14)
    np.testing.assert_allclose(np.asarray(se3.Jl_se3(np.zeros(6))), np.eye(6), atol=1e-14)


def test_jl_se3_relations(rng):
    # J_L(X) = J_R(-X) = Ad_g J_R(X),  g = exp(X)
    X = random_twist(rng, (60,), max_angle=2.8)
    Jr = np.asarray(se3.Jr_se3(X))
    Jl = np.asarray(se3.Jl_se3(X))
    Ad = np.asarray(se3.Ad(se3.exp_se3(X)))
    np.testing.assert_allclose(Jl, np.asarray(se3.Jr_se3(-X)), atol=1e-11)
    np.testing.assert_allclose(Jl, Ad @ Jr, atol=1e-10)


def test_jr_jl_inv_se3_are_inverses(rng):
    X = random_twist(rng, (60,), max_angle=2.8)
    eye = np.broadcast_to(np.eye(6), (60, 6, 6))
    np.testing.assert_allclose(np.asarray(se3.Jr_inv_se3(X)) @ np.asarray(se3.Jr_se3(X)), eye, atol=1e-9)
    np.testing.assert_allclose(np.asarray(se3.Jl_inv_se3(X)) @ np.asarray(se3.Jl_se3(X)), eye, atol=1e-9)


def test_jr_inv_se3_matches_numpy_inverse(rng):
    X = random_twist(rng, (60,), min_angle=1e-2, max_angle=2.8)
    np.testing.assert_allclose(np.asarray(se3.Jr_inv_se3(X)), np.linalg.inv(np.asarray(se3.Jr_se3(X))), atol=1e-8)


def test_se3_block_structure(rng):
    # Jr_se3 = [[Jr_so3, 0], [QR, Jr_so3]]; Jl_se3 = [[Jl_so3, 0], [QL, Jl_so3]]
    X = random_twist(rng, (20,), max_angle=2.8)
    Jr = np.asarray(se3.Jr_se3(X))
    Jr_so3 = np.asarray(se3.Jr_so3(X[..., :3]))
    np.testing.assert_allclose(Jr[..., :3, :3], Jr_so3, atol=1e-13)
    np.testing.assert_allclose(Jr[..., 3:, 3:], Jr_so3, atol=1e-13)
    np.testing.assert_allclose(Jr[..., :3, 3:], 0.0, atol=1e-13)
    np.testing.assert_allclose(Jr[..., 3:, :3], np.asarray(se3.QR_block(X)), atol=1e-13)

    Jl = np.asarray(se3.Jl_se3(X))
    np.testing.assert_allclose(Jl[..., 3:, :3], np.asarray(se3.QL_block(X)), atol=1e-13)


def test_QL_equals_QR_of_negation(rng):
    # Because J_L(X) = J_R(-X), the coupling blocks satisfy QL(X) = QR(-X).
    X = random_twist(rng, (30,), max_angle=2.8)
    np.testing.assert_allclose(np.asarray(se3.QL_block(X)), np.asarray(se3.QR_block(-X)), atol=1e-12)


def test_se3_right_jacobian_bch(rng):
    # exp(hat(X + dX)) ~ exp(hat X) exp(hat(Jr_se3(X) dX))
    X = random_twist(rng, (30,), max_angle=2.5)
    dX = rng.standard_normal((30, 6)) * 1e-6
    lhs = np.asarray(se3.exp_se3(X + dX))
    rhs = np.asarray(se3.exp_se3(X)) @ np.asarray(se3.exp_se3((np.asarray(se3.Jr_se3(X)) @ dX[..., None])[..., 0]))
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


def test_se3_right_jacobian_inverse_corollary(rng):
    # exp(hat X) exp(hat eta) ~ exp(hat(X + Jr_inv_se3(X) eta))  for small eta
    X = random_twist(rng, (30,), max_angle=2.5)
    eta = rng.standard_normal((30, 6)) * 1e-6
    lhs = np.asarray(se3.exp_se3(X)) @ np.asarray(se3.exp_se3(eta))
    rhs = np.asarray(se3.exp_se3(X + (np.asarray(se3.Jr_inv_se3(X)) @ eta[..., None])[..., 0]))
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


# ===========================================================================
# Dispatchers
# ===========================================================================

def test_dispatchers_route_by_last_axis(rng):
    w = random_euler(rng, (10,), max_angle=3.0)
    X = random_twist(rng, (10,), max_angle=2.8)
    np.testing.assert_array_equal(np.asarray(se3.Jr(w)), np.asarray(se3.Jr_so3(w)))
    np.testing.assert_array_equal(np.asarray(se3.Jl(w)), np.asarray(se3.Jl_so3(w)))
    np.testing.assert_array_equal(np.asarray(se3.Jr_inv(w)), np.asarray(se3.Jr_inv_so3(w)))
    np.testing.assert_array_equal(np.asarray(se3.Jl_inv(w)), np.asarray(se3.Jl_inv_so3(w)))
    np.testing.assert_array_equal(np.asarray(se3.Jr(X)), np.asarray(se3.Jr_se3(X)))
    np.testing.assert_array_equal(np.asarray(se3.Jl(X)), np.asarray(se3.Jl_se3(X)))
    np.testing.assert_array_equal(np.asarray(se3.Jr_inv(X)), np.asarray(se3.Jr_inv_se3(X)))
    np.testing.assert_array_equal(np.asarray(se3.Jl_inv(X)), np.asarray(se3.Jl_inv_se3(X)))


# ===========================================================================
# Shape agnosticity
# ===========================================================================

@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_so3_jacobians_vectorized(rng, shape):
    w = random_euler(rng, shape, max_angle=3.0)
    for fn, cnd in [(se3.Jr_so3, 1), (se3.Jl_so3, 1), (se3.Jr_inv_so3, 1), (se3.Jl_inv_so3, 1)]:
        assert_batched_consistent(fn, [w], [cnd])


@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_se3_jacobians_vectorized(rng, shape):
    X = random_twist(rng, shape, max_angle=2.8)
    for fn in [se3.Jr_se3, se3.Jl_se3, se3.Jr_inv_se3, se3.Jl_inv_se3, se3.QR_block, se3.QL_block]:
        assert_batched_consistent(fn, [X], [1])


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_jacobian_output_shapes(rng, shape):
    w = random_euler(rng, shape)
    X = random_twist(rng, shape)
    assert np.asarray(se3.Jr_so3(w)).shape == tuple(shape) + (3, 3)
    assert np.asarray(se3.Jr_se3(X)).shape == tuple(shape) + (6, 6)
    assert np.asarray(se3.QR_block(X)).shape == tuple(shape) + (3, 3)
