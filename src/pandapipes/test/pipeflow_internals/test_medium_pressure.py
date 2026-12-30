# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import numpy as np
import pytest

import pandapipes as pp
from pandapipes.idx_branch import IdxBranch
from pandapipes.idx_node import IdxNode
from pandapipes.pf.derivative_calculation import calculate_derivatives_hydraulic
from pandapipes.pf.derivative_toolbox import calc_medium_pressure_with_derivative_np
from pandapipes.pf.pipeflow_setup import numba_installed


def _get_calc_medium_pressure(use_numba):
    if use_numba:
        if not numba_installed:
            pytest.skip("numba is not installed")
        from pandapipes.pf.derivative_toolbox_numba import (
            calc_medium_pressure_with_derivative_numba,
        )

        return calc_medium_pressure_with_derivative_numba
    return calc_medium_pressure_with_derivative_np


def test_medium_pressure_equal_pressures(use_numba):
    """At p0 == p1 == p, p_m == p and both partial derivatives equal 1/2."""
    calc_fn = _get_calc_medium_pressure(use_numba)
    p = np.array([1.0, 5.0, 42.5, 100.0], dtype=np.float64)
    p_m, der_p_m, der_p_m1 = calc_fn(p, p)

    np.testing.assert_allclose(p_m, p, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(der_p_m, 0.5, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(der_p_m1, 0.5, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("dp", [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 0.1, 1.0, -1e-10, -1.0])
def test_medium_pressure_near_equal_and_finite_difference(use_numba, dp):
    """Medium pressure and derivatives avoid cancellation near p0 == p1 and match finite differences."""
    calc_fn = _get_calc_medium_pressure(use_numba)
    p0 = np.array([5.0], dtype=np.float64)
    p1 = np.array([5.0 - dp], dtype=np.float64)

    p_m, der_p_m, der_p_m1 = calc_fn(p0, p1)

    lo, hi = min(p0[0], p1[0]), max(p0[0], p1[0])
    assert lo - 1e-14 <= p_m[0] <= hi + 1e-14

    # Degree-1 Euler homogeneity: p0 * dp_m/dp0 + p1 * dp_m/dp1 == p_m
    np.testing.assert_allclose(p0 * der_p_m + p1 * der_p_m1, p_m, rtol=1e-13, atol=0.0)

    # Symmetry under swapping p0 and p1
    p_m_swapped, der_p_m_swapped, der_p_m1_swapped = calc_fn(p1, p0)
    np.testing.assert_allclose(p_m, p_m_swapped, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(der_p_m, der_p_m1_swapped, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(der_p_m1, der_p_m_swapped, rtol=1e-14, atol=0.0)

    # Central finite difference reference
    h = 1e-6
    fd_p0 = (calc_fn(p0 + h, p1)[0] - calc_fn(p0 - h, p1)[0]) / (2.0 * h)
    fd_p1 = (calc_fn(p0, p1 + h)[0] - calc_fn(p0, p1 - h)[0]) / (2.0 * h)
    np.testing.assert_allclose(der_p_m, fd_p0, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(der_p_m1, fd_p1, rtol=1e-7, atol=1e-9)


def test_medium_pressure_boundary_and_empty(use_numba):
    """Boundary inputs (one zero, both zero, empty array) remain finite without warnings."""
    calc_fn = _get_calc_medium_pressure(use_numba)

    # One side zero: p_m = (2/3) * p, dp_m/dp_zero = 0, dp_m/dp_pos = 2/3
    p_m, d0, d1 = calc_fn(np.array([0.0, 6.0]), np.array([6.0, 0.0]))
    np.testing.assert_allclose(p_m, [4.0, 4.0], rtol=1e-14)
    np.testing.assert_allclose(d0, [0.0, 2.0 / 3.0], rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(d1, [2.0 / 3.0, 0.0], rtol=1e-14, atol=1e-15)

    # Both zero: no NaN/Inf
    p_m0, d00, d10 = calc_fn(np.array([0.0]), np.array([0.0]))
    np.testing.assert_allclose(p_m0, [0.0])
    np.testing.assert_allclose(d00, [0.5])
    np.testing.assert_allclose(d10, [0.5])

    # Empty input
    empty = np.array([], dtype=np.float64)
    p_me, d0e, d1e = calc_fn(empty, empty)
    assert p_me.shape == (0,)
    assert d0e.shape == (0,)
    assert d1e.shape == (0,)


@pytest.mark.parametrize("dp", [0.0, 1e-10, 1e-8])
def test_compressible_hydraulic_jacobian_near_equal_pressure(use_numba, dp):
    """Compressible gas Jacobian df_dp/df_dp1 matches finite differences at tiny pressure drops."""
    net = pp.create_empty_network(fluid="hgas")
    j0 = pp.create_junction(net, pn_bar=5.0, tfluid_k=293.15)
    j1 = pp.create_junction(net, pn_bar=5.0, tfluid_k=293.15)
    pp.create_pipe_from_parameters(net, j0, j1, length_km=0.1, inner_diameter_mm=200.0, k_mm=0.1)
    pp.create_ext_grid(net, j0, p_bar=5.0, t_k=293.15)
    pp.create_sink(net, j1, mdot_kg_per_s=1e-4)
    pp.pipeflow(net, use_numba=use_numba)

    node_pit = net._active_pit["node"].copy()
    branch_pit = net._active_pit["branch"].copy()
    node_pit[0, IdxNode.PINIT] = 5.0
    node_pit[1, IdxNode.PINIT] = 5.0 - dp
    branch_pit[0, IdxBranch.MDOTINIT] = 1.0
    opts = net._options

    _, df_dp, df_dp1, _, _, _, _ = calculate_derivatives_hydraulic(
        net, branch_pit.copy(), node_pit.copy(), opts
    )

    h = 1e-6
    np_p0 = node_pit.copy()
    np_m0 = node_pit.copy()
    np_p0[0, IdxNode.PINIT] += h
    np_m0[0, IdxNode.PINIT] -= h
    r_p0 = calculate_derivatives_hydraulic(net, branch_pit.copy(), np_p0, opts)[4][0]
    r_m0 = calculate_derivatives_hydraulic(net, branch_pit.copy(), np_m0, opts)[4][0]
    fd_dp = (r_p0 - r_m0) / (2.0 * h)

    np_p1 = node_pit.copy()
    np_m1 = node_pit.copy()
    np_p1[1, IdxNode.PINIT] += h
    np_m1[1, IdxNode.PINIT] -= h
    r_p1 = calculate_derivatives_hydraulic(net, branch_pit.copy(), np_p1, opts)[4][0]
    r_m1 = calculate_derivatives_hydraulic(net, branch_pit.copy(), np_m1, opts)[4][0]
    fd_dp1 = (r_p1 - r_m1) / (2.0 * h)

    np.testing.assert_allclose(df_dp[0], fd_dp, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(df_dp1[0], fd_dp1, rtol=1e-7, atol=1e-8)
