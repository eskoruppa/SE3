"""SE(3) group layer: exp/log, group axioms, action, packing, broadcasting, shapes."""

import numpy as np
import pytest
from scipy.linalg import expm

import se3
from helpers import (
    BATCH_SHAPES, NONTRIVIAL_BATCH_SHAPES,
    random_twist, random_group, random_rotation, random_points,
    assert_batched_consistent, is_se3,
)


# ---------------------------------------------------------------------------
# exp / log
# ---------------------------------------------------------------------------

def test_exp_se3_matches_scipy_expm(rng):
    X = random_twist(rng, (150,), max_angle=3.0)
    g = np.asarray(se3.exp_se3(X))
    H = np.asarray(se3.hat_map(X))
    expected = np.stack([expm(H[i]) for i in range(H.shape[0])])
    np.testing.assert_allclose(g, expected, atol=1e-9)


def test_exp_se3_produces_valid_elements(rng):
    assert is_se3(random_group(rng, (100,), max_angle=6.0))


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_log_exp_roundtrip_twist(rng, shape):
    X = random_twist(rng, shape, min_angle=1e-3, max_angle=np.pi - 1e-3)
    X_rt = np.asarray(se3.log_se3(se3.exp_se3(X)))
    np.testing.assert_allclose(X_rt, X, atol=1e-8)


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_exp_log_roundtrip_group(rng, shape):
    g = random_group(rng, shape, max_angle=np.pi - 1e-2)
    g_rt = np.asarray(se3.exp_se3(se3.log_se3(g)))
    np.testing.assert_allclose(g_rt, g, atol=1e-8)


# ---------------------------------------------------------------------------
# Group axioms
# ---------------------------------------------------------------------------

def test_compose_matches_matmul(rng):
    a = random_group(rng, (50,), max_angle=3.0)
    b = random_group(rng, (50,), max_angle=3.0)
    np.testing.assert_allclose(np.asarray(se3.compose(a, b)), a @ b, atol=1e-12)


def test_compose_is_associative(rng):
    a = random_group(rng, (30,), max_angle=3.0)
    b = random_group(rng, (30,), max_angle=3.0)
    c = random_group(rng, (30,), max_angle=3.0)
    left = np.asarray(se3.compose(se3.compose(a, b), c))
    right = np.asarray(se3.compose(a, se3.compose(b, c)))
    np.testing.assert_allclose(left, right, atol=1e-11)


def test_inverse_is_group_inverse(rng):
    g = random_group(rng, (50,), max_angle=3.0)
    eye = np.broadcast_to(np.eye(4), (50, 4, 4))
    np.testing.assert_allclose(np.asarray(se3.compose(se3.inverse(g), g)), eye, atol=1e-11)
    np.testing.assert_allclose(np.asarray(se3.compose(g, se3.inverse(g))), eye, atol=1e-11)


def test_inverse_is_involution(rng):
    g = random_group(rng, (50,), max_angle=3.0)
    np.testing.assert_allclose(np.asarray(se3.inverse(se3.inverse(g))), g, atol=1e-12)


def test_relative_definition_and_roundtrip(rng):
    a = random_group(rng, (50,), max_angle=3.0)
    b = random_group(rng, (50,), max_angle=3.0)
    rel = np.asarray(se3.relative(a, b))
    np.testing.assert_allclose(rel, np.asarray(se3.inverse(a)) @ b, atol=1e-11)
    # a composed with the junction recovers b
    np.testing.assert_allclose(np.asarray(se3.compose(a, rel)), b, atol=1e-11)


# ---------------------------------------------------------------------------
# Action on points
# ---------------------------------------------------------------------------

def test_act_matches_homogeneous(rng):
    g = random_group(rng, (50,), max_angle=3.0)
    p = random_points(rng, (50,))
    ph = (g @ np.concatenate([p, np.ones((50, 1))], axis=-1)[..., None])[..., :3, 0]
    np.testing.assert_allclose(np.asarray(se3.act(g, p)), ph, atol=1e-12)


def test_act_is_action_homomorphism(rng):
    g1 = random_group(rng, (40,), max_angle=3.0)
    g2 = random_group(rng, (40,), max_angle=3.0)
    p = random_points(rng, (40,))
    lhs = np.asarray(se3.act(se3.compose(g1, g2), p))
    rhs = np.asarray(se3.act(g1, se3.act(g2, p)))
    np.testing.assert_allclose(lhs, rhs, atol=1e-11)


def test_act_inverse_roundtrip(rng):
    g = random_group(rng, (40,), max_angle=3.0)
    p = random_points(rng, (40,))
    p_rt = np.asarray(se3.act(se3.inverse(g), se3.act(g, p)))
    np.testing.assert_allclose(p_rt, p, atol=1e-11)


# ---------------------------------------------------------------------------
# Packing  (R, r) <-> g
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_to_from_Rr_roundtrip(rng, shape):
    g = random_group(rng, shape, max_angle=3.0)
    R, r = se3.to_Rr(g)
    np.testing.assert_allclose(np.asarray(se3.from_Rr(R, r)), g, atol=1e-13)


def test_from_to_Rr_roundtrip(rng):
    R = random_rotation(rng, (20,), max_angle=3.0)
    r = random_points(rng, (20,))
    g = np.asarray(se3.from_Rr(R, r))
    R2, r2 = se3.to_Rr(g)
    np.testing.assert_allclose(np.asarray(R2), R, atol=1e-13)
    np.testing.assert_allclose(np.asarray(r2), r, atol=1e-13)


# ---------------------------------------------------------------------------
# Broadcasting (single element against a batch)
# ---------------------------------------------------------------------------

def test_compose_broadcasts_single_against_batch(rng):
    gs = random_group(rng, (), max_angle=2.0)
    gb = random_group(rng, (7,), max_angle=2.0)
    np.testing.assert_allclose(np.asarray(se3.compose(gs, gb)), gs @ gb, atol=1e-12)
    np.testing.assert_allclose(np.asarray(se3.compose(gb, gs)), gb @ gs, atol=1e-12)


def test_act_broadcasts(rng):
    gs = random_group(rng, (), max_angle=2.0)
    pb = random_points(rng, (9,))
    one_g = np.asarray(se3.act(gs, pb))
    expected = (gs[:3, :3] @ pb[..., None])[..., 0] + gs[:3, 3]
    np.testing.assert_allclose(one_g, expected, atol=1e-12)

    gb = random_group(rng, (9,), max_angle=2.0)
    ps = random_points(rng, ())
    many_g = np.asarray(se3.act(gb, ps))
    expected2 = (gb[..., :3, :3] @ ps[..., None])[..., 0] + gb[..., :3, 3]
    np.testing.assert_allclose(many_g, expected2, atol=1e-12)


# ---------------------------------------------------------------------------
# Shape agnosticity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_exp_log_se3_vectorized(rng, shape):
    assert_batched_consistent(se3.exp_se3, [random_twist(rng, shape, max_angle=2.8)], [1])
    assert_batched_consistent(se3.log_se3, [random_group(rng, shape, max_angle=2.8)], [2])


@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_unary_group_ops_vectorized(rng, shape):
    g = random_group(rng, shape, max_angle=2.8)
    assert_batched_consistent(se3.inverse, [g], [2])
    assert_batched_consistent(se3.to_Rr, [g], [2])


@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_binary_group_ops_vectorized(rng, shape):
    a = random_group(rng, shape, max_angle=2.8)
    b = random_group(rng, shape, max_angle=2.8)
    assert_batched_consistent(se3.compose, [a, b], [2, 2])
    assert_batched_consistent(se3.relative, [a, b], [2, 2])
    assert_batched_consistent(se3.act, [a, random_points(rng, shape)], [2, 1])
    assert_batched_consistent(se3.from_Rr, [random_rotation(rng, shape, max_angle=2.8), random_points(rng, shape)], [2, 1])


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_se3_output_shapes(rng, shape):
    assert np.asarray(se3.exp_se3(random_twist(rng, shape))).shape == tuple(shape) + (4, 4)
    assert np.asarray(se3.log_se3(random_group(rng, shape))).shape == tuple(shape) + (6,)
