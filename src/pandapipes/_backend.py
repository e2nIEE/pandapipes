r"""Configure and dispatch to the active computational backend.

The backend must be selected explicitly via ``use_backend()`` before any
backend-provided function is accessed. There is deliberately no default
backend: a missing ``use_backend()`` call must fail loudly rather than
silently fall back to numpy.

Typical usage:

    >>> from pandapipes import _backend
    >>> _backend.use_backend("numpy")
    >>> _backend.calc_derived_values()   # dispatched to the "numpy" backend

Discouraged (captures the function at import time, defeating lazy
selection and later switching):

    >>> from pandapipes._backend import calc_derived_values

If ``"numba"`` is requested but numba is not installed, a warning is
emitted and the ``"numpy"`` backend is used instead.
"""

import importlib.util
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class _Backend:
    """The callables provided by one backend, resolved by `use_backend`."""

    backend_name: str
    calc_derived_values: Callable
    derivatives_hydraulic_incomp: Callable
    derivatives_hydraulic_comp: Callable
    calc_medium_pressure_with_derivative: Callable
    derivatives_branch_thermal: Callable
    derivatives_node_thermal: Callable
    get_branch_results_gas: Callable
    sum_by_group: Callable


def _init_numpy() -> _Backend:
    from pandapipes.pf import (
        derivative_toolbox,
        internals_toolbox,
        result_extraction,
    )

    return _Backend(
        backend_name="numpy",
        calc_derived_values=derivative_toolbox.calc_derived_values_np,
        derivatives_hydraulic_incomp=derivative_toolbox.derivatives_hydraulic_incomp_np,
        derivatives_hydraulic_comp=derivative_toolbox.derivatives_hydraulic_comp_np,
        calc_medium_pressure_with_derivative=derivative_toolbox.calc_medium_pressure_with_derivative_np,
        derivatives_branch_thermal=derivative_toolbox.derivatives_branch_thermal_np,
        derivatives_node_thermal=derivative_toolbox.derivatives_node_thermal_np,
        get_branch_results_gas=result_extraction.get_branch_results_gas,
        sum_by_group=internals_toolbox._sum_by_group_np,
    )


def _init_numba() -> _Backend:
    from pandapipes.pf import (
        derivative_toolbox_numba,
        internals_toolbox,
        result_extraction,
    )

    return _Backend(
        backend_name="numba",
        calc_derived_values=derivative_toolbox_numba.calc_derived_values_numba,
        derivatives_hydraulic_incomp=derivative_toolbox_numba.derivatives_hydraulic_incomp_numba,
        derivatives_hydraulic_comp=derivative_toolbox_numba.derivatives_hydraulic_comp_numba,
        calc_medium_pressure_with_derivative=derivative_toolbox_numba.calc_medium_pressure_with_derivative_numba,
        derivatives_branch_thermal=derivative_toolbox_numba.derivatives_branch_thermal_numba,
        derivatives_node_thermal=derivative_toolbox_numba.derivatives_node_thermal_numba,
        get_branch_results_gas=result_extraction.get_branch_results_gas_numba,
        sum_by_group=internals_toolbox._sum_by_group_numba,
    )


_BUILDERS = {
    "numpy": _init_numpy,
    "numba": _init_numba,
}
_SUPPORTED = tuple(_BUILDERS)

# No default on purpose: a missing use_backend() call in an entry point
# must fail loudly, not silently fall back to numpy.
_curr_backend: _Backend | None = None


def _apply_fallback(name: str) -> str:
    """Downgrade 'numba' to 'numpy' if numba isn't installed."""
    if name == "numba" and importlib.util.find_spec("numba") is None:
        msg = (
            "use_numba=True was requested, but numba is not installed. "
            "Falling back to the numpy backend. "
            "Install numba, or set use_numba=False"
        )
        warnings.warn(msg)
        return "numpy"
    return name


def use_backend(name: Literal["numpy", "numba"]) -> None:
    """Choose which backend pandapipes uses for internal computations."""
    global _curr_backend
    if name not in _SUPPORTED:
        msg = f"only {_SUPPORTED} backends are supported"
        raise RuntimeError(msg)
    name = _apply_fallback(name)
    _curr_backend = _BUILDERS[name]()


def __getattr__(name: str):
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    if _curr_backend is None:
        msg = "backend not initialized; call use_backend() first"
        raise RuntimeError(msg)
    try:
        return getattr(_curr_backend, name)
    except AttributeError:
        msg = f"current backend has no attribute {name!r}"
        raise AttributeError(msg) from None
