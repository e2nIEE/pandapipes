import numpy as np

from pandapipes.constants import NORMAL_PRESSURE, NORMAL_TEMPERATURE
from pandapipes.idx_branch import IdxBranch
from pandapipes.idx_node import IdxNode
from pandapipes.pf.internals_toolbox import _sum_by_group, branch_area
from pandapipes.pf.pipeflow_setup import get_table_number, get_lookup, get_net_option
from pandapipes.properties.fluids import get_fluid
from pandapipes.properties.properties_toolbox import get_branch_real_density
from pandapipes.enums import PhysDomain, SimMode

try:
    from numba import jit
except ImportError:
    from pandapower.pf.no_numba import jit

# numba's nopython mode can't type IdxBranch/IdxNode as globals (they're classes, see
# pandapipes.idx.IndexMeta, not plain ints/modules) - bind the column get_pressures_numba needs as a
# plain module-level int, same fix as pandapipes.pf.derivative_toolbox_numba, and reference this bare
# name inside that @jit(nopython=True) function instead of the class attribute. Every other (non-jitted)
# function in this module keeps using IdxBranch.X/IdxNode.X normally.
NODE_PAMB = IdxNode.PAMB


def extract_all_results(net):
    """Extract results from branch pit and node pit and write them to the different tables of the net,\
    as defined by the component models.

    :param net: pandapipes net for which to extract results into net.res_xy
    :type net: pandapipesNet
    :return: No output

    """
    sim_mode = SimMode(get_net_option(net, "sim_mode"))
    branch_pit = net["_pit"]["branch"]
    node_pit = net["_pit"]["node"]
    branch_results = get_basic_branch_results(net, branch_pit, node_pit)
    if get_fluid(net).is_gas:
        if get_net_option(net, "use_numba"):
            v_gas_from, v_gas_to, v_gas_mean, p_abs_from, p_abs_to, p_abs_mean, normfactor_from, \
                normfactor_to, normfactor_mean = get_branch_results_gas_numba(
                net, branch_pit, node_pit, branch_results['from_nodes'], branch_results['to_nodes'],
                branch_results['v_mps'], branch_results['p_from'], branch_results['p_to'])
        else:
            v_gas_from, v_gas_to, v_gas_mean, p_abs_from, p_abs_to, p_abs_mean, normfactor_from, \
                normfactor_to, normfactor_mean = get_branch_results_gas(
                net, branch_pit, node_pit, branch_results['from_nodes'], branch_results['to_nodes'],
                branch_results['v_mps'], branch_results['p_from'], branch_results['p_to'])
        gas_branch_results = {
            "v_gas_from": v_gas_from, "v_gas_to": v_gas_to, "v_gas_mean": v_gas_mean,
            "p_from": branch_results['p_from'], "p_to": branch_results['p_to'], "p_abs_from": p_abs_from,
            "p_abs_to": p_abs_to, "p_abs_mean": p_abs_mean, "normfactor_from": normfactor_from,
            "normfactor_to": normfactor_to, "normfactor_mean": normfactor_mean, "dp_frict_loss": np.abs(branch_results["dp_frict_loss"])
        }
        branch_results.update(gas_branch_results)
    for comp in net['component_list']:
        comp.extract_results(net, net["_options"], branch_results, sim_mode)


def get_basic_branch_results(net, branch_pit, node_pit):
    from_nodes = branch_pit[:, IdxBranch.FROM_NODE].astype(np.int32)
    to_nodes = branch_pit[:, IdxBranch.TO_NODE].astype(np.int32)
    t0 = node_pit[from_nodes, IdxNode.TINIT]
    t1 = node_pit[to_nodes, IdxNode.TINIT]
    fluid = get_fluid(net)
    if fluid.is_gas:
        vf = branch_pit[:, IdxBranch.MDOTINIT] / fluid.get_density(NORMAL_TEMPERATURE)
    else:
        vf = branch_pit[:, IdxBranch.MDOTINIT] / get_branch_real_density(fluid, node_pit, branch_pit)
    v = vf / branch_area(branch_pit)
    t_outlet = branch_pit[:, IdxBranch.TOUTINIT]
    branch_results = {"v_mps": v, "mf_from": branch_pit[:, IdxBranch.MDOTINIT], "mf_to": -branch_pit[:, IdxBranch.MDOTINIT],
                      "vf": vf, "p_from": node_pit[from_nodes, IdxNode.PINIT], "p_to": node_pit[to_nodes, IdxNode.PINIT],
                      "from_nodes": from_nodes, "to_nodes": to_nodes,  "temp_from": t0, "temp_to": t1,
                      "reynolds": branch_pit[:, IdxBranch.RE], "lambda": branch_pit[:, IdxBranch.LAMBDA], "pl": branch_pit[:, IdxBranch.PL],
                      "t_outlet": t_outlet, "qext": branch_pit[:, IdxBranch.QEXT], "loss_coeff": branch_pit[:, IdxBranch.LOSS_COEFFICIENT],
                      "dp_frict_loss": branch_pit[:, IdxBranch.DP_FRICT_LOSS]}
    return branch_results


def get_branch_end_temperatures(node_pit, from_nodes, to_nodes, t_outlet, switched):
    """Temperatures at the from and at the to end of the branches.

    The gas enters a branch with the temperature of the node it comes from and leaves it with the
    outlet temperature TOUTINIT. If the flow is reversed (FROM_NODE_T_SWITCHED), the inlet is at the
    to node and the outlet is at the from node.

    :param node_pit: The node pit
    :type node_pit: np.ndarray
    :param from_nodes: from nodes of the branches
    :type from_nodes: np.ndarray
    :param to_nodes: to nodes of the branches
    :type to_nodes: np.ndarray
    :param t_outlet: outlet temperatures of the branches (column TOUTINIT)
    :type t_outlet: np.ndarray
    :param switched: whether the flow is reversed (column FROM_NODE_T_SWITCHED)
    :type switched: np.ndarray
    :return: t_from, t_to
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    switched = switched.astype(np.bool_)
    t_from = np.where(switched, t_outlet, node_pit[from_nodes, IdxNode.TINIT])
    t_to = np.where(switched, node_pit[to_nodes, IdxNode.TINIT], t_outlet)
    return t_from, t_to


def get_branch_results_gas(net, branch_pit, node_pit, from_nodes, to_nodes, v_mps, p_from, p_to):
    p_abs_from = node_pit[from_nodes, IdxNode.PAMB] + p_from
    p_abs_to = node_pit[to_nodes, IdxNode.PAMB] + p_to
    mask = ~np.isclose(p_abs_from, p_abs_to)
    p_abs_mean = np.empty_like(p_abs_to)
    p_abs_mean[~mask] = p_abs_from[~mask]
    p_abs_mean[mask] = 2 / 3 * (p_abs_from[mask] ** 3 - p_abs_to[mask] ** 3) \
                       / (p_abs_from[mask] ** 2 - p_abs_to[mask] ** 2)

    fluid = get_fluid(net)
    t_from, t_to = get_branch_end_temperatures(node_pit, from_nodes, to_nodes, branch_pit[:, IdxBranch.TOUTINIT],
                                               branch_pit[:, IdxBranch.FROM_NODE_T_SWITCHED])
    tm = (t_from + t_to) / 2
    numerator_from = NORMAL_PRESSURE * t_from / NORMAL_TEMPERATURE
    numerator_to = NORMAL_PRESSURE * t_to / NORMAL_TEMPERATURE
    numerator = NORMAL_PRESSURE * tm / NORMAL_TEMPERATURE

    normal_z = fluid.get_normal_compressibility()
    normfactor_from = (numerator_from * fluid.get_compressibility(p_abs_from, t_from) / (p_abs_from * normal_z))
    normfactor_to = (numerator_to * fluid.get_compressibility(p_abs_to, t_to) / (p_abs_to * normal_z))
    normfactor_mean = (numerator * fluid.get_compressibility(p_abs_mean, tm) / (p_abs_mean * normal_z))

    v_gas_from = v_mps * normfactor_from
    v_gas_to = v_mps * normfactor_to
    v_gas_mean = v_mps * normfactor_mean

    return v_gas_from, v_gas_to, v_gas_mean, p_abs_from, p_abs_to, p_abs_mean, normfactor_from, \
        normfactor_to, normfactor_mean


def get_branch_results_gas_numba(net, branch_pit, node_pit, from_nodes, to_nodes, v_mps, p_from,
                                 p_to):
    p_abs_from, p_abs_to, p_abs_mean = get_pressures_numba(node_pit, from_nodes, to_nodes, v_mps,
                                                           p_from, p_to)

    fluid = get_fluid(net)
    t_from, t_to = get_branch_end_temperatures(node_pit, from_nodes, to_nodes, branch_pit[:, IdxBranch.TOUTINIT],
                                               branch_pit[:, IdxBranch.FROM_NODE_T_SWITCHED])
    args_from, args_to, args_mean = [p_abs_from], [p_abs_to], [p_abs_mean]
    if hasattr(fluid.all_properties["compressibility"], "allow_2d"):
        args_from.append(t_from)
        args_to.append(t_to)
        args_mean.append((t_from + t_to) / 2)

    normal_z = fluid.get_normal_compressibility()
    comp_from = fluid.get_compressibility(*args_from) / normal_z
    comp_to = fluid.get_compressibility(*args_to) / normal_z
    comp_mean = fluid.get_compressibility(*args_mean) / normal_z

    v_gas_from, v_gas_to, v_gas_mean, normfactor_from, normfactor_to, normfactor_mean = \
        get_gas_vel_numba(t_from, t_to, comp_from, comp_to, comp_mean, p_abs_from, p_abs_to,
                          p_abs_mean, v_mps)

    return v_gas_from, v_gas_to, v_gas_mean, p_abs_from, p_abs_to, p_abs_mean, normfactor_from, \
        normfactor_to, normfactor_mean


@jit(nopython=True)
def get_pressures_numba(node_pit, from_nodes, to_nodes, v_mps, p_from, p_to):
    p_abs_from, p_abs_to, p_abs_mean = [np.empty_like(v_mps) for _ in range(3)]

    for i in range(len(v_mps)):
        p_abs_from[i] = node_pit[from_nodes[i], NODE_PAMB] + p_from[i]
        p_abs_to[i] = node_pit[to_nodes[i], NODE_PAMB] + p_to[i]
        if np.less_equal(np.abs(p_abs_from[i] - p_abs_to[i]), 1e-8 + 1e-5 * abs(p_abs_to[i])):
            p_abs_mean[i] = p_abs_from[i]
        else:
            p_abs_mean[i] = np.divide(2 * (p_abs_from[i] ** 3 - p_abs_to[i] ** 3),
                                      3 * (p_abs_from[i] ** 2 - p_abs_to[i] ** 2))

    return p_abs_from, p_abs_to, p_abs_mean


@jit(nopython=True)
def get_gas_vel_numba(t_from, t_to, comp_from, comp_to, comp_mean, p_abs_from, p_abs_to,
                      p_abs_mean, v_mps):
    v_gas_from, v_gas_to, v_gas_mean, normfactor_from, normfactor_to, normfactor_mean = \
        [np.empty_like(v_mps) for _ in range(6)]
    for i in range(len(v_mps)):
        tm = (t_from[i] + t_to[i]) / 2
        numerator_from = np.divide(NORMAL_PRESSURE * t_from[i], NORMAL_TEMPERATURE)
        numerator_to = np.divide(NORMAL_PRESSURE * t_to[i], NORMAL_TEMPERATURE)
        numerator = np.divide(NORMAL_PRESSURE * tm, NORMAL_TEMPERATURE)
        normfactor_from[i] = np.divide(numerator_from * comp_from[i], p_abs_from[i])
        normfactor_to[i] = np.divide(numerator_to * comp_to[i], p_abs_to[i])
        normfactor_mean[i] = np.divide(numerator * comp_mean[i], p_abs_mean[i])
        v_gas_from[i] = v_mps[i] * normfactor_from[i]
        v_gas_to[i] = v_mps[i] * normfactor_to[i]
        v_gas_mean[i] = v_mps[i] * normfactor_mean[i]

    return v_gas_from, v_gas_to, v_gas_mean, normfactor_from, normfactor_to, normfactor_mean


def extract_branch_results_with_internals(net, branch_results, table_name,
                                          res_nodes_from_hydraulics, res_nodes_from_heat,
                                          res_nodes_to_hydraulics, res_nodes_to_heat,
                                          res_mean_hydraulics, res_branch_ht, res_mean_heat, internal_node_name,
                                          sim_mode: SimMode):
    """
    Extract the results from the branch result array derived from the pit to the result table of the
    net (only for branch components with internal nodes). Here, we need to consider which results
    exist for hydraulic calculation and for heat transfer calculation (wrt. connectivity).

    :param net: The pandapipes net that the internal structure belongs to
    :type net: pandapipesNet
    :param branch_results: Important branch results from the internal pit structure
    :type branch_results: dict[np.ndarray]
    :param table_name: The name of the table that the results should be written to
    :type table_name: str
    :param res_nodes_from_hydraulics:
    :type res_nodes_from_hydraulics:
    :param res_nodes_from_heat:
    :type res_nodes_from_heat:
    :param res_nodes_to_hydraulics:
    :type res_nodes_to_hydraulics:
    :param res_nodes_to_heat:
    :type res_nodes_to_heat:
    :param res_mean_hydraulics:
    :type res_mean_hydraulics:
    :param res_branch_ht:
    :type res_branch_ht:
    :param res_mean_heat:
    :type res_mean_heat:
    :param internal_node_name:
    :type internal_node_name:
    :param sim_mode: Simulation mode determining which results to extract.
    :type sim_mode: SimMode
    :return: No output
    :rtype: None
    """
    # the result table to write results to
    res_table = net["res_" + table_name]

    # lookup for the component calling this function (where in branch_pit are entries for this
    # table?)
    f, t = get_lookup(net, "branch", "from_to")[table_name]

    branch_pit = net["_pit"]["branch"]
    # since the function _sum_by_group sorts the entries by an index (in this case the index of the
    # respective table), the placement of the indices mus be known to allocate the values correctly
    placement_table = np.argsort(net[table_name].index.values)
    idx_pit = branch_pit[f:t, IdxBranch.ELEMENT_IDX]

    node_pit = net["_pit"]["node"]

    # the id of the external node table inside the node_pit (mostly this is "junction": 0)
    ext_node_tbl_idx = get_table_number(get_lookup(net, "node", "table"), internal_node_name)

    for (domain, res_nodes_from, res_nodes_to, res_mean, res_branch) in [
        (PhysDomain.HYD, res_nodes_from_hydraulics, res_nodes_to_hydraulics, res_mean_hydraulics, []),
        (PhysDomain.HEAT, res_nodes_from_heat, res_nodes_to_heat, res_mean_heat, res_branch_ht)
    ]:
        if domain == PhysDomain.HYD and sim_mode == SimMode.HEAT:
            continue
        lookup_name = PhysDomain.HYD
        if domain == PhysDomain.HEAT and sim_mode in {SimMode.HEAT, SimMode.SEQ, SimMode.BIDIR}:
            lookup_name = PhysDomain.HEAT
        comp_connected = get_lookup(net, "branch", "active_" + lookup_name)[f:t]
        for (res_ext, node_name) in ((res_nodes_from, "from_nodes"), (res_nodes_to, "to_nodes")):
            if len(res_ext) == 0:
                continue
            # results that relate to the from_node --> in case of many internal nodes, only the
            # single from_node that is the exterior node (e.g. junction vs. internal pipe_node)
            # result has to be extracted from the node_pit
            end_nodes = branch_results[node_name][f:t]
            end_nodes_external = node_pit[end_nodes, IdxNode.TABLE_IDX] != ext_node_tbl_idx
            considered = end_nodes_external & comp_connected
            external_active = comp_connected[end_nodes_external]
            for res_name, entry in res_ext:
                res_table[res_name].values[external_active] = branch_results[entry][f:t][considered]
        if len(res_mean) > 0:
            # results that relate to the whole branch and shall be averaged (by summing up all
            # values and dividing by number of internal sections)
            use_numba = get_net_option(net, "use_numba")
            res = _sum_by_group(use_numba, idx_pit, np.ones_like(idx_pit),
                                comp_connected.astype(np.int32),
                                *[branch_results[rn[1]][f:t] for rn in res_mean])
            connected_ind = res[2] > 0.99
            num_internals = res[1][connected_ind]

            # hint: idx_pit[placement_table] should result in the indices as ordered in the table
            pt = placement_table[connected_ind]

            for i, (res_name, entry) in enumerate(res_mean_hydraulics):
                res_table[res_name].values[pt] = res[i + 3][connected_ind] / num_internals
        if len(res_branch) > 0:
            use_numba = get_net_option(net, "use_numba")
            _, sections, connected_sum = _sum_by_group(use_numba, idx_pit, np.ones_like(idx_pit),
                                comp_connected.astype(np.int32))
            connected_ind = connected_sum > 0.99
            indices_last_section = (np.cumsum(sections) - 1).astype(int)[connected_ind]
            # hint: idx_pit[placement_table] should result in the indices as ordered in the table
            pt = placement_table[connected_ind]

            for i, (res_name, entry) in enumerate(res_branch):
                res_table[res_name].values[pt] = branch_results[entry][indices_last_section]


def extract_branch_results_without_internals(net, branch_results, required_results_hydraulic,
                                             required_results_heat, table_name, sim_mode: SimMode):
    """Extract the branch results derived from the pit into the net's result table.

    Only for branch components without internal nodes. Here, we need to consider which results
    exist for hydraulic calculation and for heat transfer calculation (wrt. connectivity).

    :param net: The pandapipes net that the internal structure belongs to
    :type net: pandapipesNet
    :param branch_results: Important branch results from the internal pit structure
    :type branch_results: dict[np.ndarray]
    :param required_results_hydraulic: The entries that should be extracted for the respective \
        component for hydraulic calculation
    :type required_results_hydraulic: list[tuple]
    :param required_results_heat: The entries that should be extracted for the respective \
        component for heat transfer calculation
    :type required_results_heat: list[tuple]
    :param table_name: The name of the table that the results should be written to
    :type table_name: str
    :param sim_mode: Simulation mode determining which results to extract.
    :type sim_mode: SimMode
    :return: No output
    :rtype: None
    """
    res_table = net["res_" + table_name]
    f, t = get_lookup(net, "branch", "from_to")[table_name]

    # extract hydraulic results
    if sim_mode in {SimMode.HYD, SimMode.SEQ, SimMode.BIDIR}:
        # lookup for connected branch elements (hydraulic results)
        comp_connected_hyd = get_lookup(net, "branch", "active_hydraulics")[f:t]
        for res_name, entry in required_results_hydraulic:
            res_table[res_name].values[:][comp_connected_hyd] = \
                branch_results[entry][f:t][comp_connected_hyd]
        if sim_mode == SimMode.HYD:
            for res_name, entry in required_results_heat:
                res_table[res_name].values[:][comp_connected_hyd] = \
                    branch_results[entry][f:t][comp_connected_hyd]

    # extract heat transfer results
    if sim_mode in {SimMode.HEAT, SimMode.SEQ, SimMode.BIDIR}:
        # lookup for connected branch elements (heat transfer results)
        comp_connected_ht = get_lookup(net, "branch", "active_heat_transfer")[f:t]
        for res_name, entry in required_results_heat:
            res_table[res_name].values[:][comp_connected_ht] = \
                branch_results[entry][f:t][comp_connected_ht]


def extract_results_active_pit_hydraulics(net):
    """Extract the hydraulic pipeflow results from the internal pit structure ("_active_pit") to the general pit structure.

    :param net: The pandapipes net that the internal structure belongs to
    :type net: pandapipesNet
    :return: No output
    """
    nodes_connected = get_lookup(net, "node", "active_hydraulics")
    branches_connected = get_lookup(net, "branch", "active_hydraulics")
    copied_node_cols = np.array([i for i in range(net["_pit"]["node"].shape[1])
                                 if i not in [IdxNode.TINIT]])
    rows_nodes = np.arange(net["_pit"]["node"].shape[0])[nodes_connected]

    copied_branch_cols = np.array([i for i in range(net["_pit"]["branch"].shape[1])
                                   if i not in [IdxBranch.FROM_NODE, IdxBranch.TO_NODE,
                                                IdxBranch.TOUTINIT]])
    rows_branches = np.arange(net["_pit"]["branch"].shape[0])[branches_connected]

    net["_pit"]["node"][~nodes_connected, IdxNode.PINIT] = np.nan
    net["_pit"]["node"][rows_nodes[:, np.newaxis], copied_node_cols[np.newaxis, :]] = \
        net["_active_pit"]["node"][:, copied_node_cols]
    net["_pit"]["branch"][~branches_connected, IdxBranch.MDOTINIT] = np.nan
    net["_pit"]["branch"][rows_branches[:, np.newaxis], copied_branch_cols[np.newaxis, :]] = \
        net["_active_pit"]["branch"][:, copied_branch_cols]


def extract_results_active_pit_heat_transfer(net):
    """Extract the heat transfer pipeflow results from the internal pit structure ("_active_pit") to the general pit structure.

    :param net: The pandapipes net that the internal structure belongs to
    :type net: pandapipesNet
    :return: No output
    """
    nodes_connected = get_lookup(net, "node", "active_heat_transfer")
    branches_connected = get_lookup(net, "branch", "active_heat_transfer")
    copied_node_cols = np.array([i for i in range(net["_pit"]["node"].shape[1])
                                 if i not in [IdxNode.PINIT]])
    rows_nodes = np.arange(net["_pit"]["node"].shape[0])[nodes_connected]

    copied_branch_cols = np.array([i for i in range(net["_pit"]["branch"].shape[1])
                                   if i not in [IdxBranch.FROM_NODE, IdxBranch.TO_NODE,
                                                IdxBranch.MDOTINIT]])
    rows_branches = np.arange(net["_pit"]["branch"].shape[0])[branches_connected]

    amb = get_net_option(net, 'ambient_temperature')

    net["_pit"]["node"][~nodes_connected, IdxNode.TINIT] = amb
    net["_pit"]["node"][rows_nodes[:, np.newaxis], copied_node_cols[np.newaxis, :]] = \
        net["_active_pit"]["node"][:, copied_node_cols]
    net["_pit"]["branch"][~branches_connected, IdxBranch.TOUTINIT] = \
        net["_pit"]["branch"][~branches_connected, IdxBranch.TEXT]
    net["_pit"]["branch"][rows_branches[:, np.newaxis], copied_branch_cols[np.newaxis, :]] = \
        net["_active_pit"]["branch"][:, copied_branch_cols]
