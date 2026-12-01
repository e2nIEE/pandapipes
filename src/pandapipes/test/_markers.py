import importlib.util

import pytest

numba_required = pytest.mark.skipif(
    importlib.util.find_spec("numba") is None,
    reason="numba is not installed",
)
