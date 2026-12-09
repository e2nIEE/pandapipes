import pytest

from pandapipes import _backend

# Registered here rather than via addopts in .pytest.toml so the plugin is also active when the
# installed package is tested (``pytest --pyargs pandapipes.test``, ``run_tests()``).
pytest_plugins = ["pandapipes.test.pytest_use_numba"]


@pytest.fixture(autouse=True)
def _reset_backend():
    """Reset _backend.use_backend() side-effect.

    _backend.use_backend() mutates module-level _curr_backend. This
    fixture, applied to all tests, resets this side-effect, so all
    tests are ran in isolation
    """
    _backend._curr_backend = None
    yield
    _backend._curr_backend = None
