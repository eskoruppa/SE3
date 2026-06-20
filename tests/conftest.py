"""Pytest bootstrap for the SE(3) test-suite.

Ensures the repository root is importable (so ``import se3`` works regardless of
the directory pytest is launched from) and exposes a seeded RNG fixture.
"""

import os
import sys

import numpy as np
import pytest

# Make the repo root importable so `import se3` resolves to the package under test.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


@pytest.fixture
def rng():
    """A freshly seeded NumPy random generator (deterministic per test)."""
    return np.random.default_rng(20260620)
