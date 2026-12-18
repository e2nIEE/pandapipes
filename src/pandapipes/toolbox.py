# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.
import copy
import os
from collections.abc import Iterable
import warnings

import numpy as np
import pandas as pd
from networkx import has_path
from shapely.geometry import LineString
from shapely.ops import substring
from pandapower.auxiliary import get_indices
from pandapower.toolbox import dataframes_equal
from pandapower.toolbox.result_info import clear_result_tables

import pandapipes
from pandapipes.component_models.abstract_models.branch_models import BranchComponent
from pandapipes.component_models.abstract_models.node_element_models import NodeElementComponent
from pandapipes.create import create_empty_network
from pandapipes.idx_branch import IdxBranch
from pandapipes.idx_node import IdxNode
from pandapipes.pandapipes_net import pandapipesNet
from pandapipes.topology import create_nxgraph

try:
    import pandaplan.core.pplog as logging
except ImportError:
    import logging

logger = logging.getLogger(__name__)


def nets_equal(net1, net2, check_only_results=False, exclude_elms=None, **kwargs):
    """Compares the DataFrames of two networks.

    The networks are considered equal if they share the same keys and values, except of the 'et'
    (elapsed time) entry which differs depending on runtime conditions and entries stating with '_'.

    :param net1: first net for comparison
    :type net1: pandapipesNet
    :param net2: second net for comparison
    :type net2: pandapipesNet
    :param check_only_results:
    :type check_only_results: bool, default False
    :param exclude_elms: element types that should be skipped in the comparison
    :type exclude_elms: list of strings, default None
    :param kwargs: key word arguments
    :type kwargs:
    :return: True, if nets are equal
    :rtype: Bool
    """
    eq = isinstance(net1, pandapipesNet) and isinstance(net2, pandapipesNet)
    exclude_elms = [] if exclude_elms is None else list(exclude_elms)
    exclude_elms += ["res_" + ex for ex in exclude_elms]
    not_equal = []

    if eq:
        # for two networks make sure both have the same keys that do not start with "_"...
        net1_keys = [key for key in net1.keys() if not (key.startswith("_") or key in exclude_elms)]
        net2_keys = [key for key in net2.keys() if not (key.startswith("_") or key in exclude_elms)]
        keys_to_check = set(net1_keys) & set(net2_keys)
        key_difference = set(net1_keys) ^ set(net2_keys)

        if len(key_difference) > 0:
            logger.info("Networks entries mismatch at: %s" % key_difference)
            if not check_only_results:
                return False

        # ... and then iter through the keys, checking for equality for each table
        for df_name in list(keys_to_check):
            # skip 'et' (elapsed time) and entries starting with '_' (internal vars)
            if df_name != 'et' and not df_name.startswith("_"):
                if check_only_results and not df_name.startswith("res_"):
                    continue  # skip anything that is not a result table

                if isinstance(net1[df_name], pd.DataFrame) and isinstance(net2[df_name],
                                                                          pd.DataFrame):
                    frames_equal = dataframes_equal(net1[df_name], net2[df_name], **kwargs)
                    eq &= frames_equal

                    if not frames_equal:
                        not_equal.append(df_name)

    if len(not_equal) > 0:
        logger.info("Networks do not match in DataFrame(s): %s" % (', '.join(not_equal)))

    return eq


def element_junction_tuples(include_node_elements=True, include_branch_elements=True,
                            include_res_elements=False, net=None):
    """Utility function.

    Provides the tuples of elements and corresponding columns for junctions they are connected to.

    :param include_node_elements: whether tuples for junction elements e.g. sink, source, are \
           included
    :type include_node_elements: bool
    :param include_branch_elements: whether branch elements e.g. pipe, pumps, ... are included
    :type include_branch_elements: bool
    :param include_res_elements: whether to include result tables
    :type include_res_elements: bool
    :param net: pandapipes net from which to derive component names
    :type net: pandapipesNet
    :return: set of tuples with element names and column names
    :rtype: set
    """
    from pandapipes.component_models import Sink, Source, ExtGrid, Pipe, Valve, Pump, \
        CirculationPumpMass, CirculationPumpPressure, HeatExchanger, PressureControlComponent, \
        Compressor, FlowControlComponent, MassStorage, HeatConsumer
    from pandapipes.converter.stanet.valve_pipe_component import ValvePipe
    special_elements_junctions = [("press_control", "controlled_junction")]
    move_elements = {"n2b": [], "b2n": []}
    node_elements = []
    branch_elements = []
    if net is not None:
        all_tables = {comp.table_name(): comp for comp in net.component_list}
    else:
        comp_list = [Sink, Source, ExtGrid, Pipe, Valve, Pump, CirculationPumpMass,
                     CirculationPumpPressure, HeatExchanger, PressureControlComponent, Compressor,
                     FlowControlComponent, ValvePipe, HeatConsumer, MassStorage]
        all_tables = {comp.table_name(): comp for comp in comp_list}

    ejts = set()
    if include_node_elements:
        node_elements = [tbl for tbl, comp in all_tables.items() if
                         issubclass(comp, NodeElementComponent) and tbl not in move_elements["n2b"]]
        node_elements += [me for me in move_elements["b2n"] if me in all_tables.keys()]
        for elm in node_elements:
            ejts.update([(elm, "junction")])

    if include_branch_elements:
        branch_elements = [(tbl, comp.from_to_node_col_tuples()) for tbl, comp in all_tables.items()
                           if issubclass(comp, BranchComponent) and tbl not in move_elements["b2n"]]
        branch_elements += [(me, all_tables[me].from_to_node_col_tuples())
                            for me in move_elements["n2b"] if me in all_tables.keys()]
        for elm, edges in branch_elements:
            ejts.update((elm, col) for edge in edges for col in edge)

    branch_tables = [br[0] for br in branch_elements]
    if include_res_elements:
        if net is not None:
            elements_without_res = [elm for elm in node_elements + branch_tables
                                    if "res_" + elm not in net]
        else:
            elements_without_res = []
        ejts.update(
            [("res_" + ejt[0], ejt[1]) for ejt in ejts if ejt[0] not in elements_without_res])
    ejts.update((el, jn) for el, jn in special_elements_junctions if el in node_elements
                or el in branch_tables)
    return ejts


def pp_elements(junction=True, include_node_elements=True, include_branch_elements=True,
                include_res_elements=False, net=None):
    """Provides a list of all pandapipes elements belonging to the desired element types.

    If a net is given, the elements are derived from the component list.

    :param junction: if True, return junction table name
    :type junction: bool, default True
    :param include_node_elements: if True, return node element table names
    :type include_node_elements: bool, default True
    :param include_branch_elements: if True, return branch element table names
    :type include_branch_elements: bool, default True
    :param include_res_elements: if True, return result table names for all the elements
    :type include_res_elements: bool, default False
    :param net: if a pandapipes network is given, the table names will be derived from its \
            component list
    :type net: pandapipesNet
    :return: pp_elms - set of table names for the desired element types
    :rtype: set
    """
    pp_elms = {"junction"} if junction else set()
    pp_elms |= set([el[0] for el in element_junction_tuples(
        include_node_elements, include_branch_elements, include_res_elements, net)])
    return pp_elms


def reindex_junctions(net, junction_lookup):
    """Changes the index of net.junction and considers the new junction indices in all other pandapipes element tables.

    :param net: pandapipes network
    :type net: pandapipesNet
    :param junction_lookup: the keys are the old junction indices, the values the new junction \
            indices
    :type junction_lookup: dict
    :return: junction_lookup - the finally reindexed junction lookup (with corrections if necessary)
    :rtype: dict
    """
    junction_lookup = reindex_elements(net, "junction", lookup=junction_lookup)
    return junction_lookup


def reindex_pipes(net, pipe_lookup):
    """Changes the index of net.pipe and considers the new pipe indices in pandapipes valve table.

    :param net: pandapipes network
    :type net: pandapipesNet
    :param pipe_lookup: the keys are the old pipe indices, the values the new pipe \
            indices
    :type pipe_lookup: dict
    :return: pipe_lookup - the finally reindexed pipe lookup (with corrections if necessary)
    :rtype: dict
    """
    pipe_lookup = reindex_elements(net, "pipe", lookup=pipe_lookup)
    return pipe_lookup


def reindex_elements(net, element, lookup):
    """Changes the index of net[element].

    :param net: pandapipes network
    :type net: pandapipesNet
    :param element: name of the element table
    :type element: str
    :param lookup: the keys are the old indices, the values the new indices
    :type lookup: dict
    :return: No output.
    """
    if element not in net:
        return lookup
    not_fitting_lookup_keys = set(lookup.keys()) - set(net[element].index)
    if len(not_fitting_lookup_keys):
        logger.error(f"These {element} indices are unknown to net. Thus, they cannot be reindexed: " +
                     str(not_fitting_lookup_keys))

    missing_indices = sorted(set(net[element].index) - set(lookup.keys()))
    if len(missing_indices):
        duplicates = set(missing_indices).intersection(set(lookup.values()))
        if len(duplicates):
            logger.error(f"The {element} %s are not listed in the lookup but their index is "
                         "used as a new index. This would result in duplicated indices."
                         % (str(duplicates)))
        else:
            lookup.update({j: j for j in missing_indices})

    # --- reindex
    net[element].index = get_indices(net[element].index, lookup)

    # --- adapt geodata index
    geo_table = element + "_geodata"
    if geo_table  in net and net[geo_table ].shape[0]:
        net[geo_table ].index = get_indices(net[geo_table ].index, lookup)

    res_table = "res_" + element
    if hasattr(net, res_table):
        net[res_table].index = get_indices(net[res_table].index, lookup)

    if element == "junction":
        for element, value in element_junction_tuples(net=net):
            if element in net.keys():
                if (element == "valve") and (value == "element"):
                    net[element].loc[net[element]["et"] == "ju", value] = (
                        get_indices(net[element].loc[net[element]["et"] == "ju", value], lookup))
                else:
                    net[element][value] = get_indices(net[element][value], lookup)
    elif element == "pipe":
        if "valve" in net:
            pipe_valves = net["valve"].loc[net["valve"]["et"] == "pi", "element"]
            net["valve"].loc[pipe_valves.index, "element"] = get_indices(pipe_valves, lookup)

    return lookup

def create_continuous_junction_index(net, start=0, store_old_index=False):
    """Creates a continuous junction index starting at 'start' and replaces all references of old indices by the new ones.

    :param net: pandapipes network
    :type net: pandapipesNet
    :param start: index begins with "start"
    :type start: int, default 0
    :param store_old_index: if True, stores the old index in net.junction["old_index"]
    :type store_old_index: bool, default False
    :return: junction_lookup - mapping of old to new index
    :rtype: dict
    """
    junction_lookup = create_continuous_element_index(net, "junction", start, store_old_index=store_old_index)
    return junction_lookup

def create_continuous_element_index(net, element, start=0, store_old_index=False):
    """Creates a continuous element index starting at 'start' and replaces all references of old indices by the new ones.

    :param net: pandapipes network
    :type net: pandapipesNet
    :param element: pandapipes element
    :type element: str
    :param start: index begins with "start"
    :type start: int, default 0
    :param store_old_index: if True, stores the old index in e.g. net.junction["old_index"]
    :type store_old_index: bool, default False
    :return: junction_lookup - mapping of old to new index
    :rtype: dict
    """
    if element not in net:
        return
    net[element].sort_index(inplace=True)
    if store_old_index:
        net[element]["old_index"] = net[element].index.values
    new_index = list(np.arange(start, len(net[element]) + start))
    lookup = dict(zip(net[element].index.values, new_index))
    if element in net and isinstance(net[element], pd.DataFrame):
        lookup = reindex_elements(net, element, lookup)
    else:
        logger.debug("No indices could be changed for element '%s'." % element)
    return lookup

def create_continuous_elements_index(net, start=0, add_df_to_reindex=None, store_old_index=False):
    """Creating a continuous index for all the elements and replaces all references of old indices by the new ones.

    :param net: pandapipes network with unodered indices
    :type net: pandapipesNet
    :param start: new index begins with "start"
    :type start: int
    :param add_df_to_reindex: by default all useful pandapower elements for power flow will be\
          selected. Customized DataFrames can also be considered here.
    :type add_df_to_reindex: iterable, default None
    :param store_old_index: if True, stores the old index in e.g. net.junction["old_index"]
    :type store_old_index: bool, default False
    :return: net - pandapipes network with odered and continuous indices
    :rtype: pandapipesNet
    """
    add_df_to_reindex = set() if add_df_to_reindex is None else set(add_df_to_reindex)
    elements = pp_elements(include_res_elements=True, net=net)
    elements |= add_df_to_reindex

    # run reindex_elements() for all elements
    lookups = dict()
    for elm in list(elements):
        if elm in ["junction_geodata", "pipe_geodata"]:
            logger.info(f"The table {elm} doesn't need to be included to 'add_df_to_reindex'. It is "
                        f"already included by element==\'{elm.split('_')[0]}\'.")
        else:
            lookups[elm] = create_continuous_element_index(net, elm, start, store_old_index=store_old_index)
    return lookups


def fuse_junctions(net, j1, j2, drop=True):
    """Reroutes any connections to junctions in j2 to the given junction j1.

    Additionally drops the junctions j2, if drop=True (default).

    :param net: pandapipes network
    :type net: pandapipesNet
    :param j1: junction into which to fuse the other junction(s)
    :type j1: int
    :param j2: junction(s) that shall be fused into junction 1
    :type j2: Iterable or int
    :param drop: if True, junction(s) j2 will be dropped after fusing all elements
    :type drop: boolean, default True
    :return: net - the new pandapipes network
    :rtype: pandapipesNet
    """
    j2 = set(j2) - {j1} if isinstance(j2, Iterable) else [j2]

    for element, value in element_junction_tuples(net=net):
        i = net[element][net[element][value].isin(j2)].index
        net[element].loc[i, value] = j1

    if drop:
        # drop_elements=False because the elements must be connected to new junctions now
        drop_junctions(net, j2, drop_elements=False)
        # TODO: If junctions j1 and j2 are connected by one branch element, it should be dropped.
    return net


def select_subnet(net, junctions, include_results=False, keep_everything_else=False,
                  remove_internals=True, remove_unused_components=False):
    """Selects a subnet by a list of junction indices and returns a net with all components connected to them."""
    junctions = list(junctions)

    if keep_everything_else:
        p2 = copy.deepcopy(net)
        if not include_results:
            clear_result_tables(p2)
        if remove_internals:
            for inter in [k for k in p2.keys() if k.startswith("_")]:
                p2.pop(inter)
    else:
        p2 = create_empty_network(add_stdtypes=False)
        p2["std_types"] = copy.deepcopy(net["std_types"])
        net_parameters = ["name", "fluid", "user_pf_options", "component_list"]
        for net_parameter in net_parameters:
            if net_parameter in net.keys():
                p2[net_parameter] = copy.deepcopy(net[net_parameter])

    p2.junction = net.junction.loc[junctions]
    comp_tuples = element_junction_tuples(include_node_elements=True, include_branch_elements=True,
                                          net=net)
    comp_junc_rows = {tbl: [jr for el, jr in comp_tuples if el == tbl] for tbl in
                      set([v[0] for v in comp_tuples])}
    for comp_tbl, junc_rows in comp_junc_rows.items():
        isin_all = np.all([net[comp_tbl][jr].isin(junctions) for jr in junc_rows], axis=0)
        p2[comp_tbl] = net[comp_tbl][isin_all]

    if include_results:
        for table in net.keys():
            if net[table] is None or not isinstance(net[table], pd.DataFrame) or not \
               net[table].shape[0] or not table.startswith("res_") or table[4:] not in \
               net.keys() or not isinstance(net[table[4:]], pd.DataFrame) or not \
               net[table[4:]].shape[0]:
                continue
            elif table == "res_junction":
                p2[table] = net[table].loc[net[table].index.intersection(junctions)]
            else:
                p2[table] = net[table].loc[p2[table[4:]].index.intersection(net[table].index)]
    if "junction_geodata" in net:
        p2["junction_geodata"] = net.junction_geodata.loc[p2.junction.index.intersection(
            net.junction_geodata.index)]
    if "pipe_geodata" in net:
        p2["pipe_geodata"] = net.pipe_geodata.loc[p2.pipe.index.intersection(
            net.pipe_geodata.index)]

    if remove_unused_components:
        remove_empty_components(p2)

    return pandapipesNet(p2)


def remove_empty_components(net):
    removed = set()
    for comp in net.component_list:
        if net[comp.table_name()].empty:
            del net[comp.table_name()]
            removed.add(comp)
    net.component_list = [c for c in net.component_list if c not in removed]


def drop_junctions(net, junctions, drop_elements=True):
    """Drops specified junctions, their junction_geodata and by default drops all elements connected to them as well.

    :param net: pandapipes network
    :type net: pandapipesNet
    :param junctions: junctions to drop
    :type junctions: Iterable
    :param drop_elements: if True, all elements connected to the junction will be dropped as well
    :type drop_elements: bool, default True
    :return: No output.
    """
    net["junction"].drop(junctions, inplace=True)
    net["junction_geodata"].drop(set(junctions) & set(net["junction_geodata"].index), inplace=True)
    if "res_junction" in net.keys():
        res_junctions = net.res_junction.index.intersection(junctions)
        net["res_junction"].drop(res_junctions, inplace=True)
    if drop_elements:
        drop_elements_at_junctions(net, junctions)


def drop_elements_at_junctions(net, junctions, node_elements=True, branch_elements=True):
    """Drop elements connected to given junctions.

    :param net: pandapipes network
    :type net: pandapipesNet
    :param junctions: junctions from which to remove all elements
    :type junctions: Iterable
    :param node_elements: flag stating if node elements (such as sinks or sources) shall be dropped
    :type node_elements: bool, default True
    :param branch_elements: flag stating if branch elements (such as pipes or valves) shall be \
            dropped
    :type branch_elements: bool, default True
    :return: No output.
    """
    for element, column in element_junction_tuples(node_elements, branch_elements,
                                                   include_res_elements=False, net=net):
        if any(net[element][column].isin(junctions)):
            eid = net[element][net[element][column].isin(junctions)].index
            if element == 'pipe':
                drop_pipes(net, eid)
            # elif element == 'trafo' or element == 'trafo3w':
            #     drop_trafos(net, eid, table=element)
            else:
                n_el = net[element].shape[0]
                net[element].drop(eid, inplace=True)
                # res_element
                res_element = "res_" + element
                if res_element in net.keys() and isinstance(net[res_element], pd.DataFrame):
                    res_eid = net[res_element].index.intersection(eid)
                    net[res_element].drop(res_eid, inplace=True)
                if net[element].shape[0] < n_el:
                    logger.info("dropped %d %s elements" % (n_el - net[element].shape[0], element))


def drop_pipes(net, pipes):
    """Deletes all pipes and their geodata in the given list of indices.

    :param net: pandapipes network
    :type net: pandapipesNet
    :param pipes: pipes to be dropped from the network
    :type pipes: Iterable
    :return: No output.
    """
    # drop lines and geodata
    net["pipe"].drop(pipes, inplace=True)
    net["pipe_geodata"].drop(set(pipes) & set(net["pipe_geodata"].index), inplace=True)
    if "res_pipe" in net.keys():
        res_pipes = net.res_pipe.index.intersection(pipes)
        net["res_pipe"].drop(res_pipes, inplace=True)
    logger.info("dropped %d pipes" % len(list(pipes)))


def check_pressure_controllability(net, to_junction, controlled_junction):
    mg = create_nxgraph(net, include_pressure_circ_pumps=False, include_compressors=False,
                        include_mass_circ_pumps=False, include_press_controls=False)
    return has_path(mg, to_junction, controlled_junction)


# TODO: change to pumps??
# def drop_trafos(net, trafos, table="trafo"):
#     """
#     Deletes all trafos and in the given list of indices and removes
#     any switches connected to it.
#     """
#     if table not in ('trafo', 'trafo3w'):
#         raise UserWarning("parameter 'table' must be 'trafo' or 'trafo3w'")
#     # drop any switches
#     num_switches = 0
#     if table == 'trafo':  # remove as soon as the trafo3w switches are implemented
#         i = net["switch"].index[(net["switch"]["element"].isin(trafos)) &
#                                 (net["switch"]["et"] == "t")]
#         net["switch"].drop(i, inplace=True)
#         num_switches = len(i)
#
#     # drop the trafos
#     net[table].drop(trafos, inplace=True)
#     res_trafos = net["res_" + table].index.intersection(trafos)
#     net["res_" + table].drop(res_trafos, inplace=True)
#     logger.info("dropped %d %s elements with %d switches" % (len(trafos), table, num_switches))


def split_pipe(net, pipe_idx, position_along_pipe=0.5, new_pipe_prefix="split"):
    """Splits a pipe into several pipes by inserting new junctions.

    :param position_along_pipe: float or list of floats (>0, <1), relative positions seen from
        the from_junction (0 = from_junction, 1 = to_junction), always related to the
        original pipe. Example: [1/3, 2/3] splits the pipe into 3 equally long parts.
    :return: if a single float is given: (new_pipe_idx, new_junction_idx);
        if a list is given: (list of new pipe indices, list of new junction indices)
    """
    single = np.isscalar(position_along_pipe)
    positions = sorted(float(x) for x in np.atleast_1d(position_along_pipe))
    assert len(positions) > 0, "At least one position is required."
    assert all(0 < x < 1 for x in positions), "Positions are relative and must be > 0 and < 1."
    assert len(set(positions)) == len(positions), "Positions must be unique."

    if new_pipe_prefix is not None and len(new_pipe_prefix):
        new_pipe_prefix = new_pipe_prefix + "_"

    old_fj = int(net.pipe.at[pipe_idx, "from_junction"])
    old_tj = int(net.pipe.at[pipe_idx, "to_junction"])
    orig_length = net.pipe.at[pipe_idx, "length_km"]
    std_type = net.pipe.at[pipe_idx, "std_type"]

    # pipe geodata (optional)
    line = None
    if "pipe_geodata" in net and pipe_idx in net.pipe_geodata.index:
        line = LineString(net.pipe_geodata.at[pipe_idx, "coords"])

    has_junc_geo = (old_fj in net.junction_geodata.index and old_tj in net.junction_geodata.index
                    and not net.junction_geodata.loc[[old_fj, old_tj], ["x", "y"]].isna().any().any())

    # 1. create all new junctions (interpolated from the ORIGINAL junctions)
    param = ["pn_bar", "tfluid_k", "height_m"]
    new_juncs = []
    for i, p in enumerate(positions):
        jparams = (net.junction.loc[old_fj, param] * (1 - p)
                   + net.junction.loc[old_tj, param] * p).to_dict()
        suffix = f"_{i}" if len(positions) > 1 else ""
        jparams["name"] = f"{new_pipe_prefix}{pipe_idx}{suffix}"

        if line is not None:
            pt = line.interpolate(p, normalized=True)
            jparams["geodata"] = (pt.x, pt.y)
        elif has_junc_geo:
            gd = net.junction_geodata
            jparams["geodata"] = (gd.at[old_fj, "x"] * (1 - p) + gd.at[old_tj, "x"] * p,
                                  gd.at[old_fj, "y"] * (1 - p) + gd.at[old_tj, "y"] * p)
        new_juncs.append(pandapipes.create_junction(net, **jparams))

    # 2. create new pipes (all parts except the first one)
    pipe_parameters = net.pipe.loc[pipe_idx].to_dict()
    for rmv in ["name", "from_junction", "to_junction", "std_type"]:
        pipe_parameters.pop(rmv)

    bounds = [0.0] + positions + [1.0]
    from_juncs = new_juncs            # new pipe i starts at new junction i
    to_juncs = new_juncs[1:] + [old_tj]
    new_pipes = []
    for i in range(len(positions)):
        start, end = bounds[i + 1], bounds[i + 2]
        pp = dict(pipe_parameters)
        pp["length_km"] = orig_length * (end - start)
        if line is not None:
            pp["geodata"] = list(substring(line, start, end, normalized=True).coords)
        suffix = f"_{i}" if len(positions) > 1 else ""
        idx = pandapipes.create_pipe_from_parameters(
            net, from_junction=from_juncs[i], to_junction=to_juncs[i],
            name=f"{new_pipe_prefix}{pipe_idx}{suffix}", **pp)
        net.pipe.loc[idx, "std_type"] = std_type
        new_pipes.append(idx)

    # 3. shorten original pipe (first part) and reroute it
    net.pipe.loc[pipe_idx, "to_junction"] = new_juncs[0]
    net.pipe.loc[pipe_idx, "length_km"] = orig_length * positions[0]
    if line is not None:
        net.pipe_geodata.at[pipe_idx, "coords"] = list(
            substring(line, 0, positions[0], normalized=True).coords)

    if single:
        return new_pipes[0], new_juncs[0]
    return new_pipes, new_juncs


node_pit_indices = {
    IdxNode.TABLE_IDX: "TABLE_IDX",
    IdxNode.ELEMENT_IDX: "ELEMENT_IDX",
    IdxNode.NODE_TYPE: "NODE_TYPE",
    IdxNode.NODE_TYPE_T: "NODE_TYPE_T",
    IdxNode.ACTIVE: "ACTIVE",
    IdxNode.HEIGHT: "HEIGHT",
    IdxNode.PAMB: "PAMB",
    IdxNode.LOAD: "LOAD",
    IdxNode.LOAD_T: "LOAD_T",
    IdxNode.INFEED: "INFEED",
    IdxNode.PINIT: "PINIT",
    IdxNode.TINIT: "TINIT",
    IdxNode.MDOTSLACKINIT: "MDOTSLACKINIT",
    IdxNode.COUNT_VAR_MASS_SLACK: "COUNT_VAR_MASS_SLACK",
}


def get_pit_lookup(pit_type="node"):
    """Retrieve a lookup for "indices" and "types" from the idx_branch or idx_node files.

    :param pit_type: the pit for which the lookup is generated ("branch" or "node")
    :type pit_type: str, default "node"
    :return: idx_lookup: dictionary of structure {column: name} derived from idx_node.py or \
        idx_branch.py to describe the structure of the pit
    :rtype: dict
    """
    idx_lookup = {"indices": dict(), "types": dict()}
    with open(os.path.join(pandapipes.pp_dir, f"idx_{pit_type}.py")) as f:
        lookup_type = None
        for ln in f.readlines():
            if ln.strip().startswith("#"):
                if "indices" in ln:
                    lookup_type = "indices"
                elif "types" in ln:
                    lookup_type = "types"
            if lookup_type is None:
                continue
            txt = ln.split("#")[0]
            if "=" not in txt:
                continue
            part1, part2 = txt.split("=")
            idx_lookup[lookup_type][int(part2.strip())] = part1.strip()
    return idx_lookup


pit_types = {IdxNode.P: "P", IdxNode.L: "L", IdxNode.T: "T", IdxNode.PC: "PC"}
int_cols = ["FROM_NODE", "TO_NODE", "ELEMENT_IDX"]
bool_cols = ["ACTIVE"]

def get_internal_tables_pandas(net, convert_types=True):
    """Convert the internal structure (pit) for nodes and branches into readable pandas DataFrames.

    :param net: pandapipes network
    :type net: pandapipesNet
    :param convert_types: if True, convert some columns into a more readable form
    :type convert_types: bool, default True
    :return: node_table, branch_table
    :rtype: pandas.DataFrame
    """
    if "_pit" not in net:
        logger.warning("The net does not contain an internal pandapipes structure. Please try "
                       "running a pipeflow first.")
        return None, None
    branch_pit = net["_pit"]["branch"]
    node_pit = net["_pit"]["node"]

    missing_nodes = node_pit.shape[1] - IdxNode.node_cols
    missing_branches = branch_pit.shape[1] - IdxBranch.branch_cols

    if missing_nodes > 0:
        logger.warning("%d node pit entries are missing. Please verify the correctness of the "
                       "table." % missing_nodes)
    if missing_branches > 0:
        logger.warning("%d branch pit entries are missing. Please verify the correctness of the "
                       "table." % missing_branches)

    node_lookup = get_pit_lookup("node")
    branch_lookup = get_pit_lookup("branch")

    node_table_lookup = pandapipes.get_lookup(net, "node", "table")
    node_table = pd.DataFrame(node_pit)
    node_table.rename(columns=node_lookup["indices"], inplace=True)

    branch_table_lookup = pandapipes.get_lookup(net, "branch", "table")
    branch_table = pd.DataFrame(branch_pit)
    branch_table.rename(columns=branch_lookup["indices"], inplace=True)

    if convert_types:
        # TODO: replace types with a version retrieved from get_pit_lookup, but before, the types
        #       need to be defined properly inside the files!
        node_table.replace({"NODE_TYPE": pit_types}, inplace=True)
        node_table.replace({"NODE_TYPE_T": pit_types}, inplace=True)
        node_table.replace( {"TABLE_IDX": node_table_lookup["n2t"]}, inplace=True)

        branch_table.replace({"BRANCH_TYPE": pit_types}, inplace=True)
        branch_table.replace({"TABLE_IDX": branch_table_lookup["n2t"]}, inplace=True)

        for col in int_cols + bool_cols:
            for tbl in (node_table, branch_table):
                if col in tbl.columns:
                    tbl[col] = tbl[col].astype(np.int32)
                    if col in bool_cols:
                        tbl[col] = tbl[col].astype(np.bool_)

    return node_table, branch_table

def _deprecation_check_u(kwargs):
    if ("alpha_w_per_m2k" in kwargs) and not ("u_w_per_m2k" in kwargs):
        warnings.warn("The parameter alpha_w_per_m2k has been renamed to u_w_per_m2k "
                      "and will be directly extracted from the std_type in the future."
                      , DeprecationWarning)
        u = kwargs.pop('alpha_w_per_m2k')
    elif "u_w_per_m2k" in kwargs:
        warnings.warn("The parameter u_w_per_m2k will be directly extracted from the std_type in the future."
                      , DeprecationWarning)
        u = kwargs.pop("u_w_per_m2k")
    else:
        u = None
    return u

def _deprecation_check_k(kwargs, params):
    if 'k_mm' in kwargs:
        warnings.warn("The parameter k_mm will be directly extracted from the std_type in the future."
                      , DeprecationWarning)
        k = kwargs.pop('k_mm')
    elif "k_mm" not in params:
        warnings.warn("Please update your std_types as k_mm-values are not given. These are set equals to zero.")
        k = 0
    else:
        k = None
    return k
