# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import numpy as np
from numpy import dtype

from pandapipes.component_models.abstract_models import BranchWOInternalsComponent
from pandapipes.component_models.component_toolbox import (
    build_pit_entries, standard_branch_wo_internals_result_lookup, get_component_array,
    get_hydraulic_options, get_thermal_options, register_node_hydraulic_equation,
    register_node_thermal_equation, register_branch_hydraulic_equation,
    register_branch_thermal_equation,
)
from pandapipes.component_models.junction_component import Junction
from pandapipes.idx_branch import IdxBranch
from pandapipes.pf.derivative_calculation import (
    calculate_derivatives_hydraulic_frictionless, calculate_derivatives_branch_thermal,
)
from pandapipes.pf.internals_toolbox import get_from_nodes_corrected, get_to_nodes_corrected
from pandapipes.pf.pipeflow_setup import get_fluid, get_lookup
from pandapipes.pf.result_extraction import extract_branch_results_without_internals
from pandapipes.pf.system_index import PitEntries
from pandapipes.enums import SimMode, PhysDomain


class FlowControlComponent(BranchWOInternalsComponent):
    """Flow control component that prescribes a fixed mass flow through a branch."""

    CONTROL_ACTIVE = 0
    CONTROLLED_MDOT = 1

    internal_cols = 2

    @classmethod
    def table_name(cls):
        return "flow_control"

    @classmethod
    def active_identifier(cls):
        return "in_service"

    @classmethod
    def get_connected_node_type(cls):
        return Junction

    @classmethod
    def from_to_node_cols(cls):
        return "from_junction", "to_junction"

    @classmethod
    def get_component_input(cls):
        return [("name", dtype(object)),
                ("from_junction", "u4"),
                ("to_junction", "u4"),
                ("controlled_mdot_kg_per_s", "f8"),
                ("control_active", "bool"),
                ("in_service", 'bool'),
                ("type", dtype(object))]

    @classmethod
    def register_pit_branch_entries(cls, net, branch_pit, node_pit, registry) -> None:
        super().register_pit_branch_entries(net, branch_pit, node_pit, registry)

        f, t = get_lookup(net, "branch", "from_to")[cls.table_name()]
        tbl = net[cls.table_name()]
        if not len(tbl):
            return

        rows = np.arange(f, t, dtype=np.int32)

        registry.add(PitEntries(*build_pit_entries(
            rows,
            [IdxBranch.MDOTINIT],
            [tbl.controlled_mdot_kg_per_s.values],
        )))

        ctrl_active = tbl.control_active.values.astype(bool)
        if np.any(ctrl_active):
            registry.add(PitEntries(*build_pit_entries(
                rows[ctrl_active],
                [IdxBranch.FLOW_RETURN_CONNECT],
                [1.0],
            )))

    @classmethod
    def create_component_array(cls, net, component_pits):
        tbl = net[cls.table_name()]
        fc_pit = np.zeros(shape=(len(tbl), cls.internal_cols), dtype=np.float64)
        fc_pit[:, cls.CONTROL_ACTIVE] = tbl.control_active.values
        fc_pit[:, cls.CONTROLLED_MDOT] = tbl.controlled_mdot_kg_per_s.values
        component_pits[cls.table_name()] = fc_pit

    @classmethod
    def register_equations(cls, net, branch_pit, node_pit, sys_idx, registry,
                           domain: PhysDomain) -> None:
        if domain == PhysDomain.HYD:
            cls._register_hydraulic_equations(net, branch_pit, node_pit, sys_idx, registry)
        elif domain == PhysDomain.HEAT:
            cls._register_thermal_equations(net, branch_pit, node_pit, sys_idx, registry)

    @classmethod
    def _register_hydraulic_equations(cls, net, branch_pit, node_pit, sys_idx, registry) -> None:
        f, t = get_lookup(net, "branch", "from_to_active_hydraulics")[cls.table_name()]
        branch_idx = np.arange(f, t, dtype=np.int32)
        if not len(branch_idx):
            return

        # A flow control has neither a length nor a loss coefficient, so it cannot lose any
        # pressure to friction - only the prescribed mass flow below acts on the branch.
        df_dm, df_dp, df_dp1, df_dm_node, residual, residual_fn, residual_tn = (
            calculate_derivatives_hydraulic_frictionless(net, branch_pit[f:t], node_pit,
                                                         get_hydraulic_options(net))
        )

        b_pit = branch_pit[f:t]
        fn = b_pit[:, IdxBranch.FROM_NODE].astype(np.int32)
        tn = b_pit[:, IdxBranch.TO_NODE].astype(np.int32)
        # fc_array is filtered by the same active_hydraulics mask, over the same table row
        # range, as b_pit itself - so its rows are already aligned 1:1 with b_pit's rows (see
        # Pump._compute_pl's docstring for the full reasoning). Indexing net[table_name] via
        # IdxBranch.ELEMENT_IDX (a pandas index label) instead was a bug: .values is positional,
        # so a label-based index breaks as soon as the table's index isn't a contiguous 0..n-1
        # range.
        fc_array = get_component_array(net, cls.table_name())
        ctrl_active = fc_array[:, cls.CONTROL_ACTIVE].astype(bool)
        controlled_mdot = fc_array[:, cls.CONTROLLED_MDOT]

        # For control-active branches: prescribe mass flow (override branch equation)
        df_dm[ctrl_active] = 1.0
        df_dp[ctrl_active] = 0.0
        df_dp1[ctrl_active] = 0.0
        residual[ctrl_active] = b_pit[ctrl_active, IdxBranch.MDOTINIT] - controlled_mdot[ctrl_active]
        # residual_fn / residual_tn keep their MDOTINIT values — correct for all node mass balances

        register_branch_hydraulic_equation(sys_idx, registry, branch_idx, fn, tn,
                                           df_dm, df_dp, df_dp1, residual)
        register_node_hydraulic_equation(sys_idx, registry, branch_idx, fn, tn, df_dm_node,
                                         -residual_fn, residual_tn)

    @classmethod
    def _register_thermal_equations(cls, net, branch_pit, node_pit, sys_idx, registry):
        f, t = get_lookup(net, "branch", "from_to_active_heat_transfer")[cls.table_name()]
        branch_idx = np.arange(f, t, dtype=np.int32)
        if not len(branch_idx):
            return
        branch_pit_old = net["_active_old_pit"]["branch"]
        fnt, dfnt_dt, dfnt_dtout, fb, dfb_dt, dfb_dtout = (
            calculate_derivatives_branch_thermal(net, branch_pit[f:t], node_pit, branch_pit_old[f:t],
                                                 get_thermal_options(net))
        )

        b_pit = branch_pit[f:t]
        fn = get_from_nodes_corrected(b_pit).astype(np.int32)
        tn = get_to_nodes_corrected(b_pit).astype(np.int32)

        register_branch_thermal_equation(sys_idx, registry, branch_idx, fn, dfb_dt, dfb_dtout, fb)
        register_node_thermal_equation(sys_idx, registry, branch_idx, tn, dfnt_dt, dfnt_dtout, fnt)

    @classmethod
    def extract_results(cls, net, options, branch_results, sim_mode: SimMode):
        """
        Class method to extract pipeflow results from the internal structure into the results table.

        :param net: The pandapipes network
        :type net: pandapipesNet
        :param options: pipeflow options
        :type options: dict
        :param branch_results: important branch results
        :type branch_results: dict
        :param sim_mode: Simulation mode determining which results to extract.
        :type sim_mode: SimMode
        :return: No Output.
        :rtype: None
        """
        required_results_hyd, required_results_ht = standard_branch_wo_internals_result_lookup(net)

        extract_branch_results_without_internals(net, branch_results, required_results_hyd,
                                                 required_results_ht, cls.table_name(), sim_mode)

    @classmethod
    def get_result_table(cls, net):
        if get_fluid(net).is_gas:
            output = ["p_from_bar", "p_to_bar",
                      "t_from_k", "t_to_k", "t_outlet_k", "mdot_from_kg_per_s", "mdot_to_kg_per_s",
                      "vdot_norm_m3_per_s", "normfactor_from",
                      "normfactor_to"]
        else:
            output = ["p_from_bar", "p_to_bar", "t_from_k", "t_to_k", "t_outlet_k",
                      "mdot_from_kg_per_s", "mdot_to_kg_per_s", "vdot_m3_per_s"]
        return output, True
