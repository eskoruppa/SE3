#!/usr/bin/env python3
"""Backward-compatibility shim.

All package metadata and configuration live in ``pyproject.toml``. This file
exists only so that legacy tooling that still invokes ``python setup.py`` or
older ``pip`` versions (which expect a ``setup.py``) can build/install the
package. Modern installs (``pip install .``) read ``pyproject.toml`` directly.
"""

from setuptools import setup

setup()
