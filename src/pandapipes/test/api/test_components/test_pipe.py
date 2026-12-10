# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.
import copy
import logging

import numpy as np
import pytest

import pandapipes
import pandapipes as pp
from pandapipes.component_models.pipe_component import Pipe
from pandapipes.properties.fluids import _add_fluid_to_net


@pytest.fixture(params=["lgas", "water"])
def fluid(request):
    return request.param


@pytest.fixture
def run_pipeflow(fluid):
    """Build a 3-junction chain, add 3 pipes with given sections, solve, return (net, pipe_ids)."""

    def _run(sections):
        net = pp.create_empty_network("", add_stdtypes=False)
        pp.create_junctions(net, 4, 2, [300, 310, 320, 330])
        pp.create_ext_grid(net, 0, 2, 300)
        pp.create_sink(net, 3, 0.5)

        pipe_ids = pp.create_pipes_from_parameters(
            net,
            from_junctions=[0, 1, 2],
            to_junctions=[1, 2, 3],
            length_km=0.1,
            inner_diameter_mm=100,
            sections=sections,
            text_k=[300, 310, 320],
            u_w_per_m2k=[100, 110, 120],
        )
        pp.create_fluid_from_lib(net, name=fluid)
        pp.pipeflow(net, use_numba=False, mode="bidirectional")
        return net, pipe_ids

    return _run


def _check_internal_results(net, pipe_ids):
    """Validate the [idx, value] arrays from get_internal_results and return them."""
    # normalize for the sections lookup only -- get_internal_results must receive
    # the original pipe_ids, so the input normalization under test is exercised.
    _normalized_pipe_ids = np.atleast_1d(pipe_ids).astype(int)
    sections = net.pipe.loc[_normalized_pipe_ids, "sections"].to_numpy()
    res = Pipe.get_internal_results(net, pipe_ids)

    n_sections = sections.sum()
    n_nodes = (sections - 1).sum()
    for k, v in res.items():
        expected = n_nodes if k in {"PINIT", "TINIT"} else n_sections
        assert len(v) == expected, f"{k} has {len(v)}, expected {expected}"

    # Contract: rows are ordered by pipe, sections contiguous per pipe.
    np.testing.assert_array_equal(
        res["VINIT_MEAN"][:, 0], np.repeat(pipe_ids, sections)
    )
    np.testing.assert_array_equal(res["PINIT"][:, 0], np.repeat(pipe_ids, sections - 1))
    return res


def test_pipe_velocity_results(use_numba):
    """
        This test verifies the entries in the result table for a pipe network with pipes consisting
        of more than one section. The basic idea is that the computation is first done with only one
        section per pipe. Afterwards, the same network is calculated with more nodes. if everything
        works correctly, the entries in the result table for the velocities (from, to) should be the
        same.

        A T-junction is used for the test setup
        :return:
        :rtype:
        """
    net = pandapipes.create_empty_network("net", add_stdtypes=False)
    d = 209.1
    pandapipes.create_junction(net, pn_bar=51, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=51, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=51, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=51, tfluid_k=285.15)
    pandapipes.create_pipe_from_parameters(net, 0, 1, 6.0, d, k_mm=.5, sections=1)
    pandapipes.create_pipe_from_parameters(net, 1, 2, 6.0, d, k_mm=.5, sections=1)
    pandapipes.create_pipe_from_parameters(net, 1, 3, 6.0, d, k_mm=.5, sections=1)
    pandapipes.create_ext_grid(net, 0, p_bar=51 - 1.01325, t_k=285.15, type="pt")
    pandapipes.create_sink(net, 2, mdot_kg_per_s=0.82752 * 45000 / 3600 / 3)
    pandapipes.create_sink(net, 3, mdot_kg_per_s=0.82752 * 45000 / 3600 / 2)
    _add_fluid_to_net(net, pandapipes.create_constant_fluid(
        name="natural_gas", fluid_type="gas", viscosity=11.93e-6, heat_capacity=2185,
        compressibility=1, der_compressibility=0, density=0.82752
    ))
    max_iter_hyd = 5 if use_numba else 5
    pandapipes.pipeflow(
        net, stop_condition="tol", max_iter_hyd=max_iter_hyd, friction_model="nikuradse",
        transient=False, nonlinear_method="automatic", tol_p=1e-5, tol_m=1e-5, use_numba=use_numba
    )

    v_1_sec_from = net.res_pipe.v_from_m_per_s
    v_1_sec_to = net.res_pipe.v_from_m_per_s

    net = pandapipes.create_empty_network("net", add_stdtypes=False)
    d = 209.1
    pandapipes.create_junction(net, pn_bar=51, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=51, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=51, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=51, tfluid_k=285.15)
    pandapipes.create_pipe_from_parameters(net, 0, 1, 6.0, d, k_mm=.5, sections=3)
    pandapipes.create_pipe_from_parameters(net, 1, 2, 6.0, d, k_mm=.5, sections=4)
    pandapipes.create_pipe_from_parameters(net, 1, 3, 6.0, d, k_mm=.5, sections=2)
    pandapipes.create_ext_grid(net, 0, p_bar=51 - 1.01325, t_k=285.15, type="pt")
    pandapipes.create_sink(net, 2, mdot_kg_per_s=0.82752 * 45000 / 3600 / 3)
    pandapipes.create_sink(net, 3, mdot_kg_per_s=0.82752 * 45000 / 3600 / 2)
    _add_fluid_to_net(net, pandapipes.create_constant_fluid(
        name="natural_gas", fluid_type="gas", viscosity=11.93e-6, heat_capacity=2185,
        compressibility=1, der_compressibility=0, density=0.82752
    ))
    pandapipes.pipeflow(net, stop_condition="tol", max_iter_hyd=max_iter_hyd,
                        friction_model="nikuradse",
                        transient=False, nonlinear_method="automatic", tol_p=1e-5, tol_m=1e-5,
                        use_numba=use_numba)

    v_n_sec_from = net.res_pipe.v_from_m_per_s
    v_n_sec_to = net.res_pipe.v_from_m_per_s

    diff_from = v_1_sec_from - v_n_sec_from
    diff_to = v_1_sec_to - v_n_sec_to

    assert np.all(np.abs(diff_from) < 1e-9)
    assert np.all(np.abs(diff_to) < 1e-9)



def test_pipe_sections_temperature(use_numba):
    """
        This test verifies the results of the temperatures for a pipe network with pipes consisting
        of more than one section. The basic idea is that the computation is first done with only one
        section per pipe. Afterwards, the same network is calculated with more nodes. if everything
        works correctly, the entries in the result table for the velocities (from, to) should be the
        same.

        A T-junction is used for the test setup
        :return:
        :rtype:
        """
    net = pandapipes.create_empty_network("net", add_stdtypes=False)
    d = 209.1
    pandapipes.create_junction(net, pn_bar=5, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=5, tfluid_k=285.15)
    pandapipes.create_pipe_from_parameters(net, 0, 1, 6.0, d, k_mm=.5, sections=1, u_w_per_m2k=5, text_k=285.15)
    pandapipes.create_ext_grid(net, 0, p_bar=5, t_k=385.15, type="pt")
    pandapipes.create_sink(net, 1, mdot_kg_per_s=2)
    pandapipes.create_fluid_from_lib(net, "water")

    net2 = copy.deepcopy(net)
    net2.pipe.sections = 100

    max_iter_hyd = 3 if use_numba else 3
    max_iter_therm = 3 if use_numba else 3
    pf_args = {
        "mode": "sequential",
        "max_iter_hyd": max_iter_hyd,
        "max_iter_therm": max_iter_therm,
        "use_numba": use_numba
    }
    pandapipes.pipeflow(net, **pf_args)
    pandapipes.pipeflow(net2, **pf_args)

    assert np.allclose(
        net.res_junction.p_bar.to_numpy(), net2.res_junction.p_bar.to_numpy(), rtol=5e-4, atol=1e-5
    )
    assert np.allclose(
        net.res_junction.t_k.to_numpy(), net2.res_junction.t_k.to_numpy(), rtol=5e-4, atol=1e-5
    )


@pytest.mark.parametrize("sections", [2, 4, 8])
def test_get_internal_results_single_pipe(fluid, sections):
    net = pp.create_empty_network("", add_stdtypes=False)
    pp.create_junctions(net, 2, pn_bar=2, tfluid_k=[300, 310])
    pp.create_ext_grid(net, 0, p_bar=2, t_k=300)
    pp.create_sink(net, 1, mdot_kg_per_s=0.5)

    pipe_ids = pp.create_pipe_from_parameters(
        net,
        from_junction=0,
        to_junction=1,
        length_km=0.1,
        inner_diameter_mm=100,
        sections=sections,
        text_k=300,
        u_w_per_m2k=100,
    )
    pp.create_fluid_from_lib(net, name=fluid)
    pp.pipeflow(net, use_numba=False, mode="bidirectional")

    _check_internal_results(net, [pipe_ids])


@pytest.mark.parametrize(
    "sections",
    [[4, 4, 4], [2, 3, 4], [3, 10, 2]],
    ids=["same", "mixed", "wide-range"],
)
def test_get_internal_results_multiple_pipes(run_pipeflow, sections):
    net, pipe_ids = run_pipeflow(sections)
    _check_internal_results(net, pipe_ids)


def test_get_internal_results_warns_for_too_few_sections(run_pipeflow, caplog):
    net, pipe_ids = run_pipeflow(sections=[2, 3, 1])
    caplog.clear()  # don't capture pipeflow's own logs
    with caplog.at_level(logging.WARNING):
        res = Pipe.get_internal_results(net, pipe_ids)

    assert "no internal data is available" in caplog.text
    # warning path: arrays are zero-filled; idx columns stay 0 (see impl).
    for v in res.values():
        assert v.shape[1] == 2
        assert not v.any()


def test_get_internal_results_scalar_pipe_id(run_pipeflow):
    """Pins the int input type: scalar and [scalar] must produce identical results."""
    net, pipe_ids = run_pipeflow(sections=[4, 4, 4])
    scalar_id = int(pipe_ids[0])
    res_scalar = Pipe.get_internal_results(net, scalar_id)
    res_list = Pipe.get_internal_results(net, [scalar_id])
    for k in res_scalar:
        np.testing.assert_array_equal(res_scalar[k], res_list[k])


def test_get_internal_results_single_from_multi_pipe_net(run_pipeflow):
    net, _ = run_pipeflow(sections=[4, 4, 4])
    _check_internal_results(net, [2])


def test_get_internal_results_empty_selection(run_pipeflow):
    net, _ = run_pipeflow(sections=[4, 4, 4])
    res = _check_internal_results(net, [])
    for v in res.values():
        assert v.shape == (0, 2)


@pytest.fixture
def create_net_3_juncs():
    net = pandapipes.create_empty_network()
    pandapipes.create_junctions(net, 3, 3, 273)
    return net


def test_namechange_pipe_from_parameters(create_net_3_juncs):
    net = copy.deepcopy(create_net_3_juncs)
    length_km = 1
    inner_diameter_mm = 10
    alpha = 5
    with pytest.warns(DeprecationWarning):
        pandapipes.create_pipe_from_parameters(net, 0, 1, length_km, inner_diameter_mm,
                                               alpha_w_per_m2k=alpha)
        assert net.pipe.u_w_per_m2k.values == alpha


def test_namechange_pipes_from_parameters(create_net_3_juncs):
    net = copy.deepcopy(create_net_3_juncs)
    length_km = 1
    inner_diameter_mm = 10
    alpha = [5, 3]
    with pytest.warns(DeprecationWarning):
        pandapipes.create_pipes_from_parameters(net, [0, 1], [1, 2], length_km, inner_diameter_mm,
                                                alpha_w_per_m2k=alpha)
        assert net.pipe.u_w_per_m2k.values.tolist() == alpha
    net = copy.deepcopy(create_net_3_juncs)
    u = [1, 7]
    with pytest.warns(DeprecationWarning):
        pandapipes.create_pipes_from_parameters(net, [0, 1], [1, 2], length_km, inner_diameter_mm,
                                                alpha_w_per_m2k=alpha, u_w_per_m2k=np.array(u))
        assert net.pipe.u_w_per_m2k.values.tolist() == u


def test_zero_flow_pipes(use_numba):
    net = pandapipes.create_empty_network("net", add_stdtypes=False)
    d = 209.1
    pandapipes.create_junction(net, pn_bar=5, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=5, tfluid_k=285.15)
    pandapipes.create_junction(net, pn_bar=5, tfluid_k=285.15)
    pandapipes.create_pipe_from_parameters(net, 0, 1, 6.0, d, k_mm=.5, sections=1, u_w_per_m2k=5, text_k=285.15)
    pandapipes.create_pipe_from_parameters(net, 1, 2, 6.0, d, k_mm=.5, sections=1, u_w_per_m2k=5, text_k=285.15)
    pandapipes.create_ext_grid(net, 0, p_bar=5, t_k=385.15, type="pt")
    pandapipes.create_sink(net, 1, mdot_kg_per_s=2)
    pandapipes.create_fluid_from_lib(net, "water")
    pandapipes.pipeflow(net, mode='bidirectional', iter=5, use_numba=use_numba)
    assert net.res_pipe.t_outlet_k.at[1] == 293.15
    assert net.res_junction.t_k.at[2] == 293.15