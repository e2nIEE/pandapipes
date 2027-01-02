# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.
import numpy as np
import pytest

import pandapipes
from pandapipes.component_models import Pipe
from pandapipes.properties.fluids import _add_fluid_to_net
import copy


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

@pytest.mark.parametrize("fluid", ["hgas", "methane"])
@pytest.mark.parametrize("sections", [1, 6])
def test_gas_velocity_of_reversed_pipe(use_numba, fluid, sections):
    """
    The gas cools down along the pipe. A pipe that is drawn against the flow has to get the same
    velocities as the pipe drawn with the flow, with from and to exchanged.
    """
    res, internal = [], []
    for from_junction, to_junction in [(0, 1), (1, 0)]:
        net = pandapipes.create_empty_network("net", fluid=fluid)
        pandapipes.create_junctions(net, 2, pn_bar=5, tfluid_k=293.15)
        pandapipes.create_ext_grid(net, 0, p_bar=5, t_k=353.15, type="pt")
        pandapipes.create_sink(net, 1, mdot_kg_per_s=0.5)
        pandapipes.create_pipe_from_parameters(net, from_junction, to_junction, 2., 200., k_mm=.1, sections=sections,
                                               u_w_per_m2k=5, text_k=283.15)
        pandapipes.pipeflow(net, mode="sequential", use_numba=use_numba)
        res.append(net.res_pipe.loc[0])
        if sections > 1:
            internal.append(Pipe.get_internal_results(net, [0]))

    along, against = res
    assert along.t_from_k - along.t_outlet_k > 20
    for end, other_end in [("from", "to"), ("to", "from")]:
        # the pressures of the two networks differ slightly, so the velocities do, too
        assert np.isclose(along[f"normfactor_{end}"], against[f"normfactor_{other_end}"], rtol=5e-3)
        assert np.isclose(along[f"v_{end}_m_per_s"], -against[f"v_{other_end}_m_per_s"], rtol=5e-3)
    # by definition the norm factor is proportional to T / p
    ratio = (along.t_from_k / (along.p_from_bar + 1.01325)) / (along.t_to_k / (along.p_to_bar + 1.01325))
    assert along.normfactor_to > 0
    assert np.isclose(along.normfactor_from / along.normfactor_to, ratio, rtol=1e-2)
    assert np.isclose(along.v_mean_m_per_s, -against.v_mean_m_per_s, rtol=5e-3)

    if sections > 1:
        along, against = internal
        for end, other_end in [("FROM", "TO"), ("TO", "FROM"), ("MEAN", "MEAN")]:
            assert np.allclose(along[f"VINIT_{end}"][:, 1], -against[f"VINIT_{other_end}"][::-1, 1], rtol=5e-3)
        # the first and the last section end where the pipe ends
        assert np.isclose(along["VINIT_FROM"][0, 1], res[0].v_from_m_per_s)
        assert np.isclose(along["VINIT_TO"][-1, 1], res[0].v_to_m_per_s)


def test_internal_gas_velocity_without_heat_transfer(use_numba):
    """
    Without a temperature calculation the temperatures of the junctions are interpolated along the
    pipe. The velocity at the end of a section is the velocity at the start of the next one.
    """
    net = pandapipes.create_empty_network("net", fluid="hgas")
    pandapipes.create_junction(net, pn_bar=5, tfluid_k=353.15)
    pandapipes.create_junction(net, pn_bar=5, tfluid_k=293.15)
    pandapipes.create_ext_grid(net, 0, p_bar=5, t_k=353.15, type="pt")
    pandapipes.create_sink(net, 1, mdot_kg_per_s=0.5)
    pandapipes.create_pipe_from_parameters(net, 0, 1, 2., 200., k_mm=.1, sections=4)
    pandapipes.pipeflow(net, mode="hydraulics", use_numba=use_numba)

    internal = Pipe.get_internal_results(net, [0])
    assert np.allclose(internal["VINIT_TO"][:-1, 1], internal["VINIT_FROM"][1:, 1])
    assert np.isclose(internal["VINIT_FROM"][0, 1], net.res_pipe.v_from_m_per_s.at[0])
    assert np.isclose(internal["VINIT_TO"][-1, 1], net.res_pipe.v_to_m_per_s.at[0])
