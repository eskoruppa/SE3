"""Geodesic interpolation: sqrt/power round trips, one-parameter subgroup, shapes."""

import numpy as np
import pytest

import se3
from helpers import (
    BATCH_SHAPES, NONTRIVIAL_BATCH_SHAPES,
    random_group, assert_batched_consistent, is_se3,
)


# ---------------------------------------------------------------------------
# sqrtm
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_sqrtm_squares_to_g(rng, shape):
    g = random_group(rng, shape, max_angle=np.pi - 0.5)
    s = np.asarray(se3.sqrtm(g))
    np.testing.assert_allclose(np.asarray(se3.compose(s, s)), g, atol=1e-9)


def test_sqrtm_is_valid_se3(rng):
    assert is_se3(np.asarray(se3.sqrtm(random_group(rng, (50,), max_angle=np.pi - 0.5))))


# ---------------------------------------------------------------------------
# power
# ---------------------------------------------------------------------------

def test_power_endpoints(rng):
    g = random_group(rng, (40,), max_angle=np.pi - 0.5)
    eye = np.broadcast_to(np.eye(4), (40, 4, 4))
    np.testing.assert_allclose(np.asarray(se3.power(g, 0.0)), eye, atol=1e-12)
    np.testing.assert_allclose(np.asarray(se3.power(g, 1.0)), g, atol=1e-9)


def test_power_half_equals_sqrtm(rng):
    g = random_group(rng, (40,), max_angle=np.pi - 0.5)
    np.testing.assert_allclose(np.asarray(se3.power(g, 0.5)), np.asarray(se3.sqrtm(g)), atol=1e-12)


def test_power_minus_one_is_inverse(rng):
    g = random_group(rng, (40,), max_angle=np.pi - 0.5)
    np.testing.assert_allclose(np.asarray(se3.power(g, -1.0)), np.asarray(se3.inverse(g)), atol=1e-9)


def test_power_is_additive_one_parameter_subgroup(rng):
    # g^s g^t = g^{s+t}  (same screw axis => commuting)
    g = random_group(rng, (30,), max_angle=np.pi - 0.8)
    s, t = 0.3, 0.45
    lhs = np.asarray(se3.compose(se3.power(g, s), se3.power(g, t)))
    np.testing.assert_allclose(lhs, np.asarray(se3.power(g, s + t)), atol=1e-9)


def test_power_multiplicative_exponent(rng):
    # (g^s)^t = g^{s t}
    g = random_group(rng, (30,), max_angle=np.pi - 0.8)
    s, t = 0.6, 0.7
    lhs = np.asarray(se3.power(se3.power(g, s), t))
    np.testing.assert_allclose(lhs, np.asarray(se3.power(g, s * t)), atol=1e-9)


def test_log_of_power_scales(rng):
    # log(g^t) = t log(g)
    g = random_group(rng, (30,), max_angle=np.pi - 0.8)
    t = 0.37
    np.testing.assert_allclose(np.asarray(se3.log_se3(se3.power(g, t))),
                               t * np.asarray(se3.log_se3(g)), atol=1e-10)


# ---------------------------------------------------------------------------
# Shape agnosticity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", NONTRIVIAL_BATCH_SHAPES)
def test_interpolate_vectorized(rng, shape):
    g = random_group(rng, shape, max_angle=np.pi - 0.5)
    assert_batched_consistent(se3.sqrtm, [g], [2])
    assert_batched_consistent(lambda x: se3.power(x, 0.37), [g], [2])


@pytest.mark.parametrize("shape", BATCH_SHAPES)
def test_interpolate_output_shapes(rng, shape):
    g = random_group(rng, shape, max_angle=2.5)
    assert np.asarray(se3.sqrtm(g)).shape == tuple(shape) + (4, 4)
    assert np.asarray(se3.power(g, 0.5)).shape == tuple(shape) + (4, 4)
