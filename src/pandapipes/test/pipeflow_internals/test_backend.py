import sys
from types import SimpleNamespace

import pytest

from pandapipes import _backend


def test_unconfigured_backend_raises():
    with pytest.raises(RuntimeError, match="backend not initialized;"):
        _backend.calc_derived_values()


def test_unconfigured_backend_unknown_attribute_raises_runtime_error():
    with pytest.raises(RuntimeError, match="backend not initialized;"):
        _backend.this_does_not_exist()


def test_unsupported_backend_name_raises():
    with pytest.raises(RuntimeError, match="only .* backends are supported"):
        _backend.use_backend("bogus")


@pytest.fixture(params=_backend._SUPPORTED)
def backend(request):
    return request.param


def test_backend_choice_is_respected(backend):
    _backend.use_backend(backend)
    assert _backend._curr_backend.backend_name == backend


def test_unknown_backend_attribute_raises(backend):
    _backend.use_backend(backend)
    with pytest.raises(AttributeError, match="current backend has no attribute"):
        _backend.i_do_not_exist()


def test_failed_init_does_not_corrupt_state(backend):
    _backend.use_backend(backend)
    with pytest.raises(RuntimeError, match="only .* backends are supported"):
        _backend.use_backend("bogus")
    assert _backend._curr_backend.backend_name == backend


def test_use_backend_is_idempotent(backend):
    """Repeated use_backend calls with the same name are safe and stable."""
    _backend.use_backend(backend)
    _backend.use_backend(backend)
    assert _backend._curr_backend.backend_name == backend


@pytest.mark.parametrize("first, second", [("numpy", "numba"), ("numba", "numpy")])
def test_backend_is_overridable(first, second):
    _backend.use_backend(first)
    assert _backend._curr_backend.backend_name == first
    _backend.use_backend(second)
    assert _backend._curr_backend.backend_name == second


def test_numpy_fallback_when_no_numba(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba", None)
    with pytest.warns(
        UserWarning,
        match="use_numba=True was requested, but numba is not installed",
    ):
        _backend.use_backend("numba")
    assert _backend._curr_backend.backend_name == "numpy"


def test_dispatch_returns_backend_result(monkeypatch):
    sentinel = object()
    fake = SimpleNamespace(calc_derived_values=lambda: sentinel)
    monkeypatch.setattr(_backend, "_curr_backend", fake)
    assert _backend.calc_derived_values() is sentinel
