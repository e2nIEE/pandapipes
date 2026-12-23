# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import copy
import os

import numpy as np
import pandapipes
import pandapower
import pandas as pd
import pytest
from packaging import version
from pandapipes import networks as nw, BranchComponent
from pandapipes.component_models import NodeComponent
from pandapipes.idx_branch import IdxBranch
from pandapipes.idx_node import IdxNode
from pandapipes.test.api.test_convert_format import found_versions, folder, minimal_version_two_nets

try:
    from pandapower import dataframes_equal
except ImportError:
    from pandapower.toolbox.comparison import dataframes_equal

def create_base_net(oos):
    net = pandapipes.create_empty_network(fluid="lgas")

    # create network elements, such as junctions, external grid, pipes, valves, sinks and sources
    junction1 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, in_service=not oos,
                                           name="Connection to External Grid", geodata=(0, 0))
    junction2 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 2",
                                           geodata=(2, 0), in_service=not oos)
    junction3 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 3",
                                           geodata=(7, 4), in_service=not oos)
    junction4 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 4",
                                           geodata=(7, -4), in_service=not oos)
    junction5 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 5",
                                           geodata=(5, 3), in_service=not oos)
    junction6 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 6",
                                           geodata=(5, -3))
    junction7 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 7",
                                           geodata=(9, -4))
    junction8 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 8",
                                           geodata=(9, 4))
    junction9 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 9",
                                           geodata=(9, 0))
    junction10 = pandapipes.create_junction(net, pn_bar=1.05, tfluid_k=293.15, name="Junction 10",
                                            geodata=(12, 0))

    pandapipes.create_ext_grid(net, junction=junction1, p_bar=1.1, t_k=293.15,
                               name="Grid Connection")
    pandapipes.create_pipe_from_parameters(net, from_junction=junction1, to_junction=junction2,
                                           length_km=10, inner_diameter_mm=300, name="Pipe 1",
                                           geodata=[(0, 0), (2, 0)], in_service=not oos)
    pandapipes.create_pipe_from_parameters(net, from_junction=junction2, to_junction=junction3,
                                           length_km=2, inner_diameter_mm=300, name="Pipe 2",
                                           geodata=[(2, 0), (2, 4), (7, 4)], in_service=not oos)
    pandapipes.create_pipe_from_parameters(net, from_junction=junction2, to_junction=junction4,
                                           length_km=2.5, inner_diameter_mm=300, name="Pipe 3",
                                           geodata=[(2, 0), (2, -4), (7, -4)], in_service=not oos)
    pandapipes.create_pipe_from_parameters(net, from_junction=junction3, to_junction=junction5,
                                           length_km=1, inner_diameter_mm=300, name="Pipe 4",
                                           geodata=[(7, 4), (7, 3), (5, 3)])
    pandapipes.create_pipe_from_parameters(net, from_junction=junction4, to_junction=junction6,
                                           length_km=1, inner_diameter_mm=300, name="Pipe 5",
                                           geodata=[(7, -4), (7, -3), (5, -3)])
    pandapipes.create_pipe_from_parameters(net, from_junction=junction7, to_junction=junction8,
                                           length_km=1, inner_diameter_mm=300, name="Pipe 6",
                                           geodata=[(9, -4), (9, 0)])
    pandapipes.create_pipe_from_parameters(net, from_junction=junction7, to_junction=junction8,
                                           length_km=1, inner_diameter_mm=300, name="Pipe 7",
                                           geodata=[(9, 0), (9, 4)])

    pandapipes.create_valve(net, junction5, junction6, et='ju', inner_diameter_mm=50,
                            opened=True)
    pandapipes.create_heat_exchanger(net, junction3, junction8, inner_diameter_mm=300, qext_w=20000)
    pandapipes.create_sink(net, junction=junction4, mdot_kg_per_s=0.545, name="Sink 1")
    pandapipes.create_source(net, junction=junction3, mdot_kg_per_s=0.234)
    pandapipes.create_pump_from_parameters(net, junction4, junction7, 'P1')
    pandapipes.create_pressure_control(net, junction9, junction10, junction10, 5.)

    if oos:
        pandapipes.create_ext_grid(net, junction=junction1, p_bar=1.1, t_k=293.15,
                                   name="Grid Connection", in_service=False)
        pandapipes.create_heat_exchanger(net, junction3, junction8, inner_diameter_mm=300, qext_w=20000,
                                         in_service=False)
        pandapipes.create_sink(net, junction=junction4, mdot_kg_per_s=0.545, name="Sink 2",
                               in_service=False)
        pandapipes.create_pump_from_parameters(net, junction4, junction7, 'P1', in_service=False)
        pandapipes.create_source(net, junction=junction3, mdot_kg_per_s=0.234, in_service=False)
        pandapipes.create_circ_pump_const_mass_flow(net, junction9, junction5, 1.05, 1,
                                                    in_service=False)
        pandapipes.create_circ_pump_const_pressure(net, junction9, junction6, 1.05, 0.5,
                                                   in_service=False)

    return net


def add_pumps(net):
    junction5 = net.junction.index[net.junction.name == "Junction 5"][0]
    junction6 = net.junction.index[net.junction.name == "Junction 6"][0]
    junction9 = net.junction.index[net.junction.name == "Junction 9"][0]

    pandapipes.create_circ_pump_const_mass_flow(net, junction9, junction5, 1.05, 1)
    pandapipes.create_circ_pump_const_pressure(net, junction9, junction6, 1.05, 0.5)
    return net


@pytest.fixture
def base_net_is_wo_pumps():
    return create_base_net(False)


@pytest.fixture
def base_net_is_with_pumps():
    net = create_base_net(False)
    add_pumps(net)
    return net


@pytest.fixture
def base_net_oos_wo_pumps():
    return create_base_net(True)


@pytest.fixture
def base_net_oos_with_pumps():
    net = create_base_net(True)
    add_pumps(net)
    return net


@pytest.fixture
def create_net_changed_indices(base_net_is_wo_pumps):
    net = copy.deepcopy(base_net_is_wo_pumps)

    new_junction_indices = [55, 38, 84, 65, 83, 82, 28, 49, 99, 105]
    new_pipe_indices = [30, 88, 72, 99, 0, 98, 70]
    new_valve_indices = [19]
    new_pump_indices = [93]
    new_hxc_indices = [67]
    new_sink_indices = [32]
    new_source_indices = [9]
    new_eg_indices = [20]
    new_pc_indices = [15]
    junction_lookup = dict(zip(net["junction"].index.values, new_junction_indices))

    net.junction.index = new_junction_indices
    net.junction_geodata.index = new_junction_indices
    for n_el in ["sink", "source", "ext_grid"]:
        net[n_el].junction = np.array([junction_lookup[k] for k in net[n_el].junction], dtype="int")

    for br_el in ["pipe", "heat_exchanger", "pump", "press_control"]:
        for junc_typ in ["from_junction", "to_junction"]:
            net[br_el][junc_typ] = np.array([junction_lookup[k] for k in net[br_el][junc_typ]],
                                            dtype="int")
    for junc_typ in ["junction", "element"]:
            net.valve[junc_typ] = np.array([junction_lookup[k] for k in net.valve[junc_typ]],
                                            dtype="int")
    net.press_control.controlled_junction = np.array(
        [junction_lookup[k] for k in net.press_control.controlled_junction], dtype="int")

    net.pipe.index = new_pipe_indices
    net.pipe_geodata.index = new_pipe_indices
    net.valve.index = new_valve_indices
    net.pump.index = new_pump_indices
    net.heat_exchanger.index = new_hxc_indices
    net.sink.index = new_sink_indices
    net.source.index = new_source_indices
    net.ext_grid.index = new_eg_indices
    net.press_control.index = new_pc_indices

    return net


def get_junction_indices(net, branch_comp=("pipe", "valve", "heat_exchanger", "pump"),
                         node_comp=("ext_grid", "source", "sink")):
    junction_index = copy.deepcopy(net.junction.index.values)
    previous_junctions = {k: dict() for k in branch_comp + node_comp}

    for bc in branch_comp:
        if bc == 'valve':
            previous_junctions[bc]["junction"] = copy.deepcopy(net[bc]["junction"])
            previous_junctions[bc]["element"] = copy.deepcopy(net[bc]["element"])
        else:
            previous_junctions[bc]["from_junction"] = copy.deepcopy(net[bc]["from_junction"])
            previous_junctions[bc]["to_junction"] = copy.deepcopy(net[bc]["to_junction"])
    for nc in node_comp:
        previous_junctions[nc]["junction"] = copy.deepcopy(net[nc]["junction"])
    return junction_index, previous_junctions


def test_reindex_junctions():
    net_orig = nw.simple_gas_networks.gas_tcross1()
    net = nw.simple_gas_networks.gas_tcross1()

    to_add = 5
    new_junction_idxs = np.array(list(net.junction.index)) + to_add
    junction_lookup = dict(zip(net["junction"].index.values, new_junction_idxs))
    # a more complexe junction_lookup of course should also work, but this one is easy to check
    _ = pandapipes.reindex_junctions(net, junction_lookup)

    for elm in net.keys():
        if isinstance(net[elm], pd.DataFrame) and net[elm].shape[0]:
            cols = pd.Series(net[elm].columns)
            junction_cols = cols.loc[cols.str.contains("junction")]
            if len(junction_cols):
                for junction_col in junction_cols:
                    assert all(net[elm][junction_col] == net_orig[elm][junction_col] + to_add)
            if (elm == "junction") | (elm == 'element'):
                assert all(np.array(list(net[elm].index)) == np.array(list(
                    net_orig[elm].index)) + to_add)


def test_reindex_pipes():
    net_orig = nw.simple_gas_networks.gas_tcross1()
    net = nw.simple_gas_networks.gas_tcross1()

    pandapipes.create_valve(net_orig, junction=0, element=0, et='pi', inner_diameter_mm=100)
    pandapipes.create_valve(net, junction=0, element=0, et='pi', inner_diameter_mm=100)

    to_add = 5
    new_pipe_idxs = np.array(list(net.pipe.index)) + to_add
    lookup = dict(zip(net["pipe"].index.values, new_pipe_idxs))
    # a more complexe junction_lookup of course should also work, but this one is easy to check
    pandapipes.reindex_pipes(net, lookup)

    assert np.all(net["pipe"].index == net_orig["pipe"].index + to_add)
    assert np.all(net["valve"]["element"].to_numpy() ==  net_orig["valve"]["element"].to_numpy() + to_add)


@pytest.fixture
def net_with_both_valve_types(base_net_is_wo_pumps):
    """
    Base net which contains a valve between two junctions (et = "ju") as well as a valve which is
    connected to a pipe (et = "pi"). The "element" column of the valve table therefore contains
    junction indices in one row and pipe indices in the other.
    """
    net = copy.deepcopy(base_net_is_wo_pumps)
    pipe = net.pipe.index[net.pipe.name == "Pipe 1"][0]
    pandapipes.create_valve(net, junction=net.pipe.at[pipe, "to_junction"], element=pipe, et="pi",
                            inner_diameter_mm=50, name="Valve at pipe")
    return net


def get_valve_indices(net):
    return net.valve.index[net.valve.et == "ju"][0], net.valve.index[net.valve.et == "pi"][0]


def test_reindex_elements_junctions(net_with_both_valve_types):
    net = net_with_both_valve_types
    net_orig = copy.deepcopy(net)
    ju_valve, pi_valve = get_valve_indices(net)

    to_add = 5
    lookup = dict(zip(net.junction.index.values, net.junction.index.values + to_add))
    pandapipes.reindex_elements(net, "junction", lookup)

    assert np.all(net.junction.index.values == net_orig.junction.index.values + to_add)
    assert np.all(net.junction_geodata.index.values
                  == net_orig.junction_geodata.index.values + to_add)

    for br_el in ["pipe", "heat_exchanger", "pump", "press_control"]:
        for junc_typ in ["from_junction", "to_junction"]:
            assert np.all(net[br_el][junc_typ].values == net_orig[br_el][junc_typ].values + to_add)
    for n_el in ["ext_grid", "sink", "source"]:
        assert np.all(net[n_el].junction.values == net_orig[n_el].junction.values + to_add)
    assert np.all(net.press_control.controlled_junction.values
                  == net_orig.press_control.controlled_junction.values + to_add)
    assert np.all(net.valve.junction.values == net_orig.valve.junction.values + to_add)

    # only the "element" of the junction valve is a junction and may be reindexed, the "element"
    # of the pipe valve is a pipe index and must stay untouched
    assert net.valve.at[ju_valve, "element"] == net_orig.valve.at[ju_valve, "element"] + to_add
    assert net.valve.at[pi_valve, "element"] == net_orig.valve.at[pi_valve, "element"]
    assert net.valve.at[pi_valve, "element"] in net.pipe.index


def test_reindex_elements_pipes(net_with_both_valve_types):
    net = net_with_both_valve_types
    net["res_pipe"] = pd.DataFrame({"v_mean_m_per_s": np.arange(len(net.pipe), dtype=np.float64)},
                                   index=net.pipe.index)
    net_orig = copy.deepcopy(net)
    ju_valve, pi_valve = get_valve_indices(net)

    to_add = 3
    lookup = dict(zip(net.pipe.index.values, net.pipe.index.values + to_add))
    pandapipes.reindex_elements(net, "pipe", lookup)

    assert np.all(net.pipe.index.values == net_orig.pipe.index.values + to_add)
    assert np.all(net.pipe_geodata.index.values == net_orig.pipe_geodata.index.values + to_add)
    assert np.all(net.res_pipe.index.values == net_orig.res_pipe.index.values + to_add)
    assert np.all(net.res_pipe.v_mean_m_per_s.values == net_orig.res_pipe.v_mean_m_per_s.values)

    # only the "element" of the pipe valve is a pipe and may be reindexed
    assert net.valve.at[pi_valve, "element"] == net_orig.valve.at[pi_valve, "element"] + to_add
    assert net.valve.at[ju_valve, "element"] == net_orig.valve.at[ju_valve, "element"]
    assert net.valve.at[ju_valve, "element"] in net.junction.index
    # junction references are not affected by a pipe reindex
    assert np.all(net.valve.junction.values == net_orig.valve.junction.values)
    for junc_typ in ["from_junction", "to_junction"]:
        assert np.all(net.pipe[junc_typ].values == net_orig.pipe[junc_typ].values)


def test_reindex_elements_partial_lookup(net_with_both_valve_types):
    net = net_with_both_valve_types
    net_orig = copy.deepcopy(net)
    ju_valve, pi_valve = get_valve_indices(net)

    valve_pipe = net.valve.at[pi_valve, "element"]
    new_index = net.pipe.index.max() + 10
    lookup = pandapipes.reindex_elements(net, "pipe", {valve_pipe: new_index})

    # pipes which are not part of the lookup keep their index
    assert lookup[valve_pipe] == new_index
    assert all(lookup[pipe] == pipe for pipe in net_orig.pipe.index if pipe != valve_pipe)
    assert set(net.pipe.index) == (set(net_orig.pipe.index) - {valve_pipe}) | {new_index}

    assert net.valve.at[pi_valve, "element"] == new_index
    assert net.valve.at[ju_valve, "element"] == net_orig.valve.at[ju_valve, "element"]


def test_reindex_elements_unknown_lookup_key(net_with_both_valve_types):
    net = net_with_both_valve_types
    net_orig = copy.deepcopy(net)
    ju_valve, pi_valve = get_valve_indices(net)

    # indices which are unknown to the net are ignored (an error is logged), all existing pipes
    # are added to the lookup as identity entries
    unknown_index = net.pipe.index.max() + 100
    lookup = pandapipes.reindex_elements(net, "pipe", {unknown_index: unknown_index + 1})

    assert all(lookup[pipe] == pipe for pipe in net_orig.pipe.index)
    assert np.all(net.pipe.index.values == net_orig.pipe.index.values)
    assert net.valve.at[pi_valve, "element"] == net_orig.valve.at[pi_valve, "element"]
    assert net.valve.at[ju_valve, "element"] == net_orig.valve.at[ju_valve, "element"]


def test_fuse_junctions(create_net_changed_indices):
    net = copy.deepcopy(create_net_changed_indices)
    junction_index, previous_junctions = get_junction_indices(net)

    j1, j2 = 84, 83
    pandapipes.fuse_junctions(net, j1, j2)
    new_junction_index = np.array([j for j in junction_index if j != j2])
    assert np.all(net.junction.index.values == new_junction_index)
    assert np.all(net.junction_geodata.index.values == new_junction_index)
    for comp, junc_dict in previous_junctions.items():
        for col, junctions in junc_dict.items():
            assert np.all(net[comp][col] == junctions.replace({j2: j1}))


@pytest.fixture
def net_with_pipe_valve():
    """
    Line of junctions 0 - 4 with a closed valve (et = "pi") between junction 1 and pipe 4. The index
    of this pipe is also the index of a junction to which the valve is not connected.
    """
    net = pandapipes.create_empty_network(fluid="water")
    pandapipes.create_junctions(net, 5, pn_bar=5, tfluid_k=293)
    pandapipes.create_ext_grid(net, 0, p_bar=5, t_k=293)
    for from_junction, to_junction, index in [(0, 1, 10), (1, 2, 4), (2, 3, 12), (3, 4, 13)]:
        pandapipes.create_pipe_from_parameters(net, from_junction, to_junction, length_km=0.1,
                                               inner_diameter_mm=100, k_mm=0.1, index=index)
    pandapipes.create_valve(net, junction=1, element=4, et="pi", inner_diameter_mm=100,
                            opened=False)
    pandapipes.create_sink(net, 1, mdot_kg_per_s=1)
    pandapipes.create_sink(net, 4, mdot_kg_per_s=1)
    return net


def test_fuse_junctions_pipe_valve(net_with_pipe_valve):
    net = net_with_pipe_valve
    pandapipes.fuse_junctions(net, 3, 4)
    assert net.valve.at[0, "element"] == 4

    pandapipes.fuse_junctions(net, 0, 1)
    assert net.valve.at[0, "junction"] == 0
    assert net.valve.at[0, "element"] == 4


def test_drop_junctions_pipe_valve(net_with_pipe_valve):
    net = net_with_pipe_valve
    # the valve is connected to pipe 4, not to junction 4
    pandapipes.drop_junctions(net, [4])
    assert list(net.pipe.index) == [10, 4, 12]
    assert list(net.valve.index) == [0]

    # junction 2 is the other end of pipe 4 -> the valve is dropped along with the pipe
    pandapipes.drop_junctions(net, [2])
    assert list(net.pipe.index) == [10]
    assert net.valve.empty


def test_drop_pipes_pipe_valve(net_with_pipe_valve):
    net = net_with_pipe_valve
    ju_valve = pandapipes.create_valve(net, 0, 4, et="ju", inner_diameter_mm=100)
    pandapipes.pipeflow(net)
    pandapipes.drop_pipes(net, [4])
    assert list(net.valve.index) == [ju_valve]
    assert list(net.res_valve.index) == [ju_valve]
    pandapipes.pipeflow(net)


def test_select_subnet_pipe_valve(net_with_pipe_valve):
    net = net_with_pipe_valve
    pandapipes.pipeflow(net)

    subnet = pandapipes.select_subnet(net, net.junction.index)
    assert list(subnet.valve.index) == [0]
    pandapipes.pipeflow(subnet)
    # the closed valve still separates junctions 2 - 4 from the external grid
    assert np.array_equal(subnet.res_junction.p_bar.isnull(), [False, False, True, True, True])

    # junction 4 is not selected, but pipe 4 is
    subnet = pandapipes.select_subnet(net, [0, 1, 2, 3], include_results=True)
    assert list(subnet.valve.index) == [0]
    assert list(subnet.res_valve.index) == [0]

    # junction 4 is selected, but pipe 4 is not
    subnet = pandapipes.select_subnet(net, [0, 1, 4])
    assert list(subnet.pipe.index) == [10]
    assert subnet.valve.empty


def test_select_subnet_valves_without_pipes():
    net = pandapipes.create_empty_network(fluid="water")
    pandapipes.create_junctions(net, 3, pn_bar=5, tfluid_k=293)
    pandapipes.create_valve(net, 0, 1, et="ju", inner_diameter_mm=100)
    pandapipes.create_valve(net, 1, 2, et="ju", inner_diameter_mm=100)
    net = pandapipes.select_subnet(net, net.junction.index, remove_unused_components=True)
    assert "pipe" not in net
    subnet = pandapipes.select_subnet(net, [0, 1])
    assert list(subnet.valve.index) == [0]


def test_create_continuous_index(create_net_changed_indices):
    net = copy.deepcopy(create_net_changed_indices)
    junction_index, previous_junctions = get_junction_indices(net)

    junction_lookup = pandapipes.create_continuous_junction_index(net)
    new_junction_index = np.array([junction_lookup[j] for j in sorted(junction_index)])
    assert np.all(net.junction.index == new_junction_index)
    for comp, junc_dict in previous_junctions.items():
        for col, junctions in junc_dict.items():
            assert np.all(
                net[comp][col] == pd.Series(np.array([junction_lookup[k] for k in junctions.values],
                                                     dtype="int"), index=junctions.index))

    pandapipes.create_continuous_elements_index(net)
    for comp in previous_junctions.keys():
        assert np.all(net[comp].index == np.arange(len(net[comp])))


def test_select_subnet(base_net_is_wo_pumps):
    net = copy.deepcopy(base_net_is_wo_pumps)

    # Do nothing
    same_net = pandapipes.select_subnet(net, net.junction.index)
    assert len(same_net.component_list) == len(net.component_list)
    assert set(same_net.component_list) == set(net.component_list)
    for comp in net.component_list:
        assert dataframes_equal(net[comp.table_name()], same_net[comp.table_name()])

    same_net2 = pandapipes.select_subnet(net, net.junction.index, include_results=True,
                                         keep_everything_else=True)
    assert pandapipes.nets_equal(net, same_net2)

    # Remove everything
    empty = pandapipes.select_subnet(net, set())
    for comp in net.component_list:
        assert len(empty[comp.table_name()]) == 0

    empty2 = pandapipes.select_subnet(net, set(), remove_unused_components=True)
    for comp in net.component_list:
        assert comp.table_name() not in empty2
        assert comp not in empty2.component_list

    # check length of results
    net = nw.gas_tcross2()
    max_iter_hyd = 3
    pandapipes.pipeflow(net, max_iter_hyd=max_iter_hyd)
    net2 = pandapipes.select_subnet(net, net.junction.index[:-3], include_results=True)
    for comp in net.component_list:
        if len(net[comp.table_name()]):
            assert len(net2["res_" + comp.table_name()]) == len(net2[comp.table_name()])
    assert len(net.junction) == len(net2.junction) + 3

def test_pit_extraction():
    max_ver = max(found_versions)
    if version.parse(max_ver) >= version.parse(minimal_version_two_nets):
        names = ["_gas", "_water"]
    else:
        names = [""]

    for name in names:
        filename = os.path.join(folder, "example_%s%s.json" % (max_ver, name))
        net = pandapipes.from_json(filename)
        if not "_gas" in name:
            pandapipes.create_ext_grid(net, junction=4, p_bar=6, t_k=290, name="External Grid 2", index=None)
            pandapipes.create_ext_grid(net, junction=5, p_bar=5, t_k=290, name="External Grid 3")
        max_iter_hyd = 12 if '_water' in name else 6
        pandapipes.pipeflow(net, max_iter_hyd=max_iter_hyd)

        node_table, branch_table = pandapipes.get_internal_tables_pandas(net)

        assert node_table.shape[1] == IdxNode.node_cols
        assert branch_table.shape[1] == IdxBranch.branch_cols

        for comp in net.component_list:
            tbl = comp.table_name()
            if len(net[tbl]) > 0:
                if issubclass(comp, NodeComponent):
                    assert tbl in node_table["TABLE_IDX"].values
                    assert np.all(np.isin(
                        net[tbl].index.values,
                        node_table.loc[node_table.TABLE_IDX == tbl].ELEMENT_IDX.values
                    ))
                elif issubclass(comp, BranchComponent):
                    assert tbl in branch_table["TABLE_IDX"].values
                    assert np.all(np.isin(
                        net[tbl].index.values,
                        branch_table.loc[branch_table.TABLE_IDX == tbl].ELEMENT_IDX.values
                    ))


def runpp_with_mark(net, **kwargs):
    pandapower.runpp(net, **kwargs)
    net['mark'] = "runpp"


def pipeflow_with_mark(net, **kwargs):
    pandapipes.pipeflow(net, **kwargs)
    net['mark'] = "pipeflow"


if __name__ == '__main__':
    n = pytest.main(["test_toolbox.py"])
