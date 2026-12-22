"""Static stubs for ``_backend``.

Exposes the backend's function surface to IDEs and type checkers. The
runtime module dispatches via ``__getattr__``, which tools cannot
introspect, so this file is the authoritative declaration of names,
signatures, and docstrings that editors show for ``_backend.<func>``.

Keep this file in sync with the backend implementations; it can also be
generated from the reference (numpy) implementation.
"""

from typing import Literal

def use_backend(name: Literal["numpy", "numba"]) -> None:
    """Choose which backend pandapipes uses for internal computations."""

def calc_derived_values(node_pit, from_nodes, to_nodes): ...
def derivatives_hydraulic_incomp(
    branch_pit,
    der_lambda,
    p_init_i_abs,
    p_init_i1_abs,
    height_difference,
    rho,
    eta,
    area,
): ...
def derivatives_hydraulic_comp(
    node_pit,
    branch_pit,
    lambda_,
    der_lambda,
    p_init_i_abs,
    p_init_i1_abs,
    height_difference,
    comp_fact,
    der_comp,
    der_comp1,
    rho,
    rho_n,
    eta,
    area,
): ...
def calc_medium_pressure_with_derivative(p_init_i_abs, p_init_i1_abs): ...
def derivatives_branch_thermal(
    branch_pit,
    branch_pit_old,
    branch_pit_old_lookup,
    t_init_i,
    t_init_i1,
    t_init_nt,
    cp_n,
    cp_b,
    rho,
    dt,
    transient,
    amb,
):
    """Branch-level thermal derivatives: fnt, dfnt_dt, dfnt_dtout, fb, dfb_dt, dfb_dtout."""

def derivatives_node_thermal(
    node_pit,
    branch_pit,
    node_pit_old,
    node_pit_old_lookup,
    from_nodes,
    to_nodes,
    t_init_i,
    t_init_n,
    cp_b,
    rho,
    dt,
    transient,
    amb,
):
    """Node stagnant thermal derivatives: fn, dfn_dt. Must be called with the full branch pit."""

def get_branch_results_gas(
    net, branch_pit, node_pit, from_nodes, to_nodes, v_mps, p_from, p_to
): ...
def sum_by_group(indices, *values):
    """Group by ``indices`` and sum each of ``values`` over each group."""
