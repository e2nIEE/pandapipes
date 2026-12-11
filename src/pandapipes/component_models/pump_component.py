# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from operator import itemgetter

import numpy as np
from numpy import dtype

from pandapipes.component_models import standard_branch_wo_internals_result_lookup
from pandapipes.component_models.abstract_models.branch_wo_internals_models import \
    BranchWOInternalsComponent
from pandapipes.component_models.component_toolbox import (
    build_pit_entries,
    get_component_array,
    get_std_type_lookup,
    get_hydraulic_options,
    get_thermal_options,
    register_node_hydraulic_equation,
    register_node_thermal_equation,
    register_branch_hydraulic_equation,
    register_branch_thermal_equation,
)
from pandapipes.component_models.junction_component import Junction
from pandapipes.constants import NORMAL_TEMPERATURE, NORMAL_PRESSURE, R_UNIVERSAL, P_CONVERSION
from pandapipes.idx_branch import IdxBranch
from pandapipes.idx_node import IdxNode
from pandapipes.pf.derivative_calculation import (
    calculate_derivatives_hydraulic_frictionless, calculate_derivatives_branch_thermal,
)
from pandapipes.pf.internals_toolbox import get_from_nodes_corrected, get_to_nodes_corrected
from pandapipes.pf.pipeflow_setup import get_fluid, get_net_option, get_lookup, is_transient_warm_start
from pandapipes.pf.result_extraction import extract_branch_results_without_internals
from pandapipes.pf.system_index import PitEntries
from pandapipes.enums import SimMode, PhysDomain

try:
    import pandaplan.core.pplog as logging
except ImportError:
    import logging

logger = logging.getLogger(__name__)


class Pump(BranchWOInternalsComponent):
    """Pump component that lifts pressure according to a characteristic curve."""

    STD_TYPE = 0

    internal_cols = 1

    @classmethod
    def table_name(cls):
        return "pump"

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
                ("std_type", dtype(object)),
                ("in_service", 'bool'),
                ("type", dtype(object))]

    @classmethod
    def register_pit_branch_entries(cls, net, branch_pit, node_pit, registry) -> None:
        super().register_pit_branch_entries(net, branch_pit, node_pit, registry)

        f, t = get_lookup(net, "branch", "from_to")[cls.table_name()]
        tbl = net[cls.table_name()]
        if not len(tbl) or is_transient_warm_start(net):
            return

        rows = np.arange(f, t, dtype=np.int32)
        # Starting value for the Newton iteration only - a pump has no geometry, so the mass flow
        # of a DN 100 pipe at 0.1 m/s is used as a generic order of magnitude to start from.
        seed_velocity_m_per_s = 0.1
        seed_area_m2 = 0.1 ** 2 * np.pi / 4
        mdotinit = (seed_velocity_m_per_s * seed_area_m2
                    * get_fluid(net).get_density(NORMAL_TEMPERATURE))
        registry.add(PitEntries(*build_pit_entries(
            rows, [IdxBranch.MDOTINIT], [mdotinit],
        )))

    @classmethod
    def create_component_array(cls, net, component_pits):
        tbl = net[cls.table_name()]
        if len(tbl):
            pump_array = np.zeros(shape=(len(tbl), cls.internal_cols), dtype=np.float64)

            std_types_lookup = get_std_type_lookup(net, cls.table_name())
            std_type, pos = np.where(net[cls.table_name()]['std_type'].values
                                     == std_types_lookup[:, np.newaxis])
            pump_array[pos, cls.STD_TYPE] = std_type
            component_pits[cls.table_name()] = pump_array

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

        b_pit = branch_pit[f:t]
        dpl_dm, dpl_dp = cls._compute_pl(net, b_pit, node_pit)

        # A pump has neither a length nor a loss coefficient, so the only pressure difference it
        # imposes is its own pressure lift PL - there is no friction term to compute.
        df_dm, df_dp, df_dp1, df_dm_node, residual, residual_fn, residual_tn = (
            calculate_derivatives_hydraulic_frictionless(net, b_pit, node_pit,
                                                         get_hydraulic_options(net))
        )
        # PL enters the branch residual with a plus sign, so its own dependence on mdot and on the
        # from-node pressure belongs into the jacobi matrix - without it, PL is only updated from
        # one Newton step to the next and the solver converges linearly instead of quadratically.
        df_dm += dpl_dm
        df_dp += dpl_dp

        fn = b_pit[:, IdxBranch.FROM_NODE].astype(np.int32)
        tn = b_pit[:, IdxBranch.TO_NODE].astype(np.int32)

        register_branch_hydraulic_equation(sys_idx, registry, branch_idx, fn, tn,
                                           df_dm, df_dp, df_dp1, residual)
        register_node_hydraulic_equation(sys_idx, registry, branch_idx, fn, tn, df_dm_node,
                                         -residual_fn, residual_tn)

    @classmethod
    def _compute_pl(cls, net, b_pit, node_pit):
        """Compute pressure lift from pump characteristic and write it into b_pit[:, PL].

        Returns the derivatives of PL with respect to MDOTINIT and to the from-node's PINIT
        (dpl_dm, dpl_dp). For a pump, PL only depends on mdot via the volume flow; for gases, the
        dependence of the volume flow on the inlet pressure (normfactor) is neglected.

        get_component_array(net, cls.table_name()) is filtered by the same active_hydraulics
        mask, over the same table row range, as b_pit itself (see _register_hydraulic_equations
        above and get_component_array's own only_active filtering) - so its rows are already
        aligned 1:1 with b_pit's rows without needing any extra index. Indexing it via
        IdxBranch.ELEMENT_IDX (a pandas index *label*) instead of positionally was a bug: that
        array is built positionally (row i = i-th row of net[table_name()]), so a label-based
        index silently breaks as soon as the table's index isn't a contiguous 0..n-1 range (e.g.
        after dropping a row and adding a new one).
        """
        pump_array = get_component_array(net, cls.table_name())
        idx = pump_array[:, cls.STD_TYPE].astype(np.int32)
        std_types = get_std_type_lookup(net, cls.table_name())[idx]

        from_nodes = b_pit[:, IdxBranch.FROM_NODE].astype(np.int32)
        fluid = get_fluid(net)
        rho_n = fluid.get_density(NORMAL_TEMPERATURE)

        if fluid.is_gas:
            p_from = (node_pit[from_nodes, IdxNode.PAMB] + node_pit[from_nodes, IdxNode.PINIT])
            t_from = node_pit[from_nodes, IdxNode.TINIT]
            normal_z = fluid.get_normal_compressibility()
            normfactor = (NORMAL_PRESSURE * t_from
                          * fluid.get_compressibility(p_from, t_from)
                          / (p_from * NORMAL_TEMPERATURE * normal_z))
        else:
            normfactor = np.ones(len(b_pit))

        # volume flow at the inlet: vol = mdot / rho_n * normfactor
        dvol_dm = normfactor / rho_n
        vol = b_pit[:, IdxBranch.MDOTINIT] * dvol_dm
        dpl_dm = np.zeros(len(b_pit))
        if len(std_types):
            fcts = itemgetter(*std_types)(net['std_types']['pump'])
            fcts = [fcts] if not isinstance(fcts, tuple) else fcts
            b_pit[:, IdxBranch.PL] = np.array([fct.get_pressure(v) for fct, v in zip(fcts, vol)])
            dpl_dm = np.array([fct.get_pressure_derivative(v) for fct, v in zip(fcts, vol)]) * dvol_dm
        return dpl_dm, np.zeros(len(b_pit))

    @classmethod
    def _register_thermal_equations(cls, net, branch_pit, node_pit, sys_idx, registry) -> None:
        f, t = get_lookup(net, "branch", "from_to_active_heat_transfer")[cls.table_name()]
        branch_idx = np.arange(f, t, dtype=np.int32)
        if not len(branch_idx):
            return
        branch_pit_old = net["_active_old_pit"]["branch"]
        fnt, dfnt_dt, dfnt_dtout, fb, dfb_dt, dfb_dtout = (
            calculate_derivatives_branch_thermal(net, branch_pit[f:t], node_pit,
                                          branch_pit_old[f:t], get_thermal_options(net))
        )

        b_pit = branch_pit[f:t]
        fn = get_from_nodes_corrected(b_pit).astype(np.int32)
        tn = get_to_nodes_corrected(b_pit).astype(np.int32)

        register_branch_thermal_equation(sys_idx, registry, branch_idx, fn, dfb_dt, dfb_dtout, fb)
        register_node_thermal_equation(sys_idx, registry, branch_idx, tn, dfnt_dt, dfnt_dtout, fnt)

    @classmethod
    def get_result_table(cls, net):
        calc_compr_pow = get_net_option(net, 'calc_compression_power')

        if get_fluid(net).is_gas:
            output = ["deltap_bar",
                      "p_from_bar", "p_to_bar",
                      "t_from_k", "t_to_k", "t_outlet_k", "mdot_from_kg_per_s", "mdot_to_kg_per_s",
                      "vdot_norm_m3_per_s", "normfactor_from", "normfactor_to"]
        else:
            output = ["deltap_bar", "p_from_bar", "p_to_bar", "t_from_k",
                      "t_to_k", "t_outlet_k", "mdot_from_kg_per_s", "mdot_to_kg_per_s", "vdot_m3_per_s"]
        if calc_compr_pow:
            output += ["compr_power_mw"]

        return output, True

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
        required_results_hyd.extend([("deltap_bar", "pl")])

        extract_branch_results_without_internals(net, branch_results, required_results_hyd,
                                                 required_results_ht, cls.table_name(), sim_mode)

        calc_compr_pow = options['calc_compression_power']
        if calc_compr_pow:
            f, t = get_lookup(net, "branch", "from_to")[cls.table_name()]
            from_nodes = branch_results["from_nodes"][f:t]

            res_table = net["res_" + cls.table_name()]
            if net.fluid.is_gas:
                p_from = branch_results["p_abs_from"][f:t]
                p_to = branch_results["p_abs_to"][f:t]
                t0 = net["_pit"]["node"][from_nodes, IdxNode.TINIT]
                mf_sum_int = branch_results["mf_from"][f:t]
                compr = get_fluid(net).get_compressibility(p_from, t0)
                try:
                    molar_mass = net.fluid.get_molar_mass()
                except UserWarning:
                    logger.error('Molar mass is missing in your fluid. Before you are able to '
                                 'retrieve the compression power make sure that the molar mass is'
                                 ' defined')
                else:
                    r_spec = 1e3 * R_UNIVERSAL / molar_mass
                    cp = net.fluid.get_heat_capacity(t0)
                    cv = cp - r_spec
                    k = cp / cv
                    w_real_isentr = (k / (k - 1)) * r_spec * compr * t0 * \
                                    (np.divide(p_to, p_from) ** ((k - 1) / k) - 1)
                    res_table['compr_power_mw'].values[:] = \
                        w_real_isentr * np.abs(mf_sum_int) / 1e6
            else:
                vf_sum_int = branch_results["vf"][f:t]
                pl = branch_results["pl"][f:t]
                res_table['compr_power_mw'].values[:] = pl * P_CONVERSION * vf_sum_int / 1e6
