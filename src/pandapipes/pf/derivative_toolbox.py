# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import logging
import numpy as np
from scipy.optimize import newton
from pandapipes.pf.internals_toolbox import _sum_by_group_np, stagnant_branch_area
from pandapipes.pf.pipeflow_setup import branches_not_zero_flow
from pandapipes.constants import P_CONVERSION, GRAVITATION_CONSTANT, NORMAL_PRESSURE, \
    NORMAL_TEMPERATURE
from pandapipes.idx_branch import IdxBranch
from pandapipes.idx_node import IdxNode

logger = logging.getLogger(__name__)


def _add_laminar_slope_at_standstill(df_dm, branch_pit, const_term_m, eta, area):
    """At standstill the quadratic friction loss ``lambda * m * |m|`` has no slope, which leaves
    e.g. parallel stagnant pipes with a singular Jacobian. Its actual slope there is the laminar
    one (Hagen-Poiseuille, ``lambda = 64 / Re``). ``const_term_m`` is the factor in front of
    ``lambda * m * |m| * L / d`` in the momentum residual.
    """
    stagnant = np.isclose(branch_pit[:, IdxBranch.RE], 0)
    df_dm[stagnant] -= (const_term_m[stagnant] * 64 * eta[stagnant] * area[stagnant]
                        * branch_pit[stagnant, IdxBranch.LENGTH] / branch_pit[stagnant, IdxBranch.D] ** 2)


def derivatives_hydraulic_incomp_np(branch_pit, der_lambda, p_init_i_abs, p_init_i1_abs,
                                    height_difference, rho, eta, area):
    # Formulas for pressure loss in incompressible flow
    # Use medium density ((rho_from + rho_to) / 2) for Darcy Weisbach according to
    # https://www.schweizer-fn.de/rohr/rohrleitung/rohrleitung.php#fluessigkeiten
    m_init_abs = np.abs(branch_pit[:, IdxBranch.MDOTINIT])
    m_abs_deriv = np.maximum(m_init_abs, 1e-8)
    m_init2 = m_init_abs * branch_pit[:, IdxBranch.MDOTINIT]
    p_diff = p_init_i_abs - p_init_i1_abs
    length = branch_pit[:, IdxBranch.LENGTH]
    lambd = branch_pit[:, IdxBranch.LAMBDA]
    lc = branch_pit[:, IdxBranch.LOSS_COEFFICIENT]
    pl = branch_pit[:, IdxBranch.PL]

    d = branch_pit[:, IdxBranch.D]

    const_height = rho * GRAVITATION_CONSTANT * height_difference / P_CONVERSION
    friction_term = length * lambd / d + lc
    const_term = 1 / (area ** 2 * rho * P_CONVERSION * 2)

    df_dm = - const_term * (2 * m_abs_deriv * friction_term + der_lambda
                            * length / d * m_init2)
    _add_laminar_slope_at_standstill(df_dm, branch_pit, const_term, eta, area)

    residual_vec = p_diff + pl + const_height - const_term * m_init2 * friction_term

    df_dp = np.ones_like(der_lambda)
    df_dp1 = np.ones_like(der_lambda) * (-1)

    df_dm_nodes = np.ones_like(der_lambda)

    residual_vec_nodes_from = branch_pit[:, IdxBranch.MDOTINIT]
    residual_vec_nodes_to = branch_pit[:, IdxBranch.MDOTINIT]

    dp_frict_loss = const_term * m_init2 * friction_term

    return residual_vec, residual_vec_nodes_from, residual_vec_nodes_to, df_dm, df_dm_nodes, df_dp, df_dp1, dp_frict_loss


def derivatives_hydraulic_comp_np(node_pit, branch_pit, lambda_, der_lambda, p_init_i_abs, p_init_i1_abs,
                                  height_difference, comp_fact, der_comp, der_comp1, rho, rho_n, eta, area):
    # Formulas for gas pressure loss according to laminar version
    m_init_abs = np.abs(branch_pit[:, IdxBranch.MDOTINIT])
    m_abs_deriv = np.maximum(m_init_abs, 1e-8)
    m_init2 = branch_pit[:, IdxBranch.MDOTINIT] * m_init_abs
    p_diff = p_init_i_abs - p_init_i1_abs
    p_sum = p_init_i_abs + p_init_i1_abs
    p_sum_div = np.divide(1, p_sum)
    from_nodes = branch_pit[:, IdxBranch.FROM_NODE].astype(np.int32)
    tm = (node_pit[from_nodes, IdxNode.TINIT] + branch_pit[:, IdxBranch.TOUTINIT]) / 2
    const_height = rho * GRAVITATION_CONSTANT * height_difference / P_CONVERSION
    friction_term = np.divide(lambda_ * branch_pit[:, IdxBranch.LENGTH], branch_pit[:, IdxBranch.D]) + branch_pit[:, IdxBranch.LOSS_COEFFICIENT]
    normal_term = np.divide(NORMAL_PRESSURE, NORMAL_TEMPERATURE * P_CONVERSION * rho_n)
    const_term = normal_term / area ** 2

    const_term_p = const_term * m_init2 * friction_term * tm
    df_dp = 1. - const_term_p * p_sum_div * (der_comp - comp_fact * p_sum_div)
    df_dp1 = -1. - const_term_p * p_sum_div * (der_comp1 - comp_fact * p_sum_div)

    const_term_m = const_term * p_sum_div * tm * comp_fact
    df_dm = - const_term_m * (2 * m_abs_deriv * friction_term +
                            np.divide(der_lambda * branch_pit[:, IdxBranch.LENGTH] * m_init2, branch_pit[:, IdxBranch.D]))
    _add_laminar_slope_at_standstill(df_dm, branch_pit, const_term_m, eta, area)

    residual_vec = p_diff + branch_pit[:, IdxBranch.PL] + const_height \
                   - const_term * comp_fact * m_init2 * friction_term * p_sum_div * tm

    df_dm_nodes = np.ones_like(lambda_)

    residual_vec_nodes_from = branch_pit[:, IdxBranch.MDOTINIT]
    residual_vec_nodes_to = branch_pit[:, IdxBranch.MDOTINIT]
    dp_frict_loss = const_term * comp_fact * m_init2 * friction_term * p_sum_div * tm

    return residual_vec, residual_vec_nodes_from, residual_vec_nodes_to, df_dm, df_dm_nodes, df_dp, df_dp1, dp_frict_loss

def derivatives_branch_thermal_np(branch_pit,
                                   branch_pit_old, branch_pit_old_lookup,
                                   t_init_i, t_init_i1, t_init_nt,
                                   cp_n, cp_b,
                                   rho, dt, transient, amb):
    """Branch-level thermal derivatives: fnt, dfnt_dt, dfnt_dtout, fb, dfb_dt, dfb_dtout."""
    mdot = np.abs(branch_pit[:, IdxBranch.MDOTINIT])
    t_amb = branch_pit[:, IdxBranch.TEXT]
    length = branch_pit[:, IdxBranch.LENGTH]
    alpha = branch_pit[:, IdxBranch.U] * np.pi * branch_pit[:, IdxBranch.DO]
    tl = branch_pit[:, IdxBranch.TL]
    qext = branch_pit[:, IdxBranch.QEXT]

    branches_flow = branches_not_zero_flow(branch_pit)

    fnt = cp_n * mdot * (t_init_i1 - t_init_nt)
    dfnt_dt = - cp_n * mdot
    dfnt_dtout = cp_n * mdot

    if transient:
        # the area only enters as a thermal capacity: multiplied by the length in the regular
        # equation below (and thus irrelevant for a zero length branch), and as the regularization
        # of a stagnant zero length branch further down, which is the one place it has to fall back
        # to a reference value for the components that have no diameter
        area = stagnant_branch_area(branch_pit)
        tvor = branch_pit_old[:, branch_pit_old_lookup[IdxBranch.TOUTINIT]]

        fb = (
                rho * area * cp_b * (t_init_i1 - tvor) * (1 / dt) * length
                + cp_b * mdot * (-t_init_i + t_init_i1 - tl)
                - alpha * (t_amb - t_init_i1) * length + qext
        )

        dfb_dt = - cp_b * mdot
        dfb_dtout = rho * area * cp_b / dt * length + cp_b * mdot + alpha * length

        if np.any(~branches_flow):
            # TODO: maybe replace this statement with a component lookup
            zero_length = np.isclose(branch_pit[:, IdxBranch.LENGTH], 0, atol=1e-10)
            mask = zero_length & ~branches_flow
            if np.any(mask):
                fb[mask] = (
                        rho[mask] * area[mask] * cp_b[mask] * (t_init_i1[mask] - tvor[mask]) * (1 / dt)
                        - alpha[mask] * (t_amb[mask] - t_init_i1[mask]) + qext[mask]
                )
                dfb_dt[mask] = 0
                dfb_dtout[mask] = (rho[mask] * area[mask] * cp_b[mask] / dt +
                                   alpha[mask])
    else:
        non_zero_length_mask = ~np.isclose(branch_pit[:, IdxBranch.LENGTH], 0, rtol=1e-6, atol=1e-10)
        if np.any(non_zero_length_mask & (np.abs(branch_pit[:, IdxBranch.QEXT]) > 1e-12)):
            logger.warning(
                "A branch with non zero length has a non zero external heat load. This might lead "
                "to errors in the calculation, as the overlap of temperature reduction from heat "
                "losses to ambient and a constant heat flux cannot be solved with the implmented "
                "method."
            )

        fb = np.zeros_like(cp_b)
        fb[branches_flow] = (
                t_amb[branches_flow] + (t_init_i[branches_flow] - t_amb[branches_flow])
                * np.exp(- alpha[branches_flow] * length[branches_flow] / (cp_b[branches_flow] * mdot[branches_flow]))
                - t_init_i1[branches_flow] + tl[branches_flow]
                - qext[branches_flow] / (cp_b[branches_flow] * mdot[branches_flow])
        )
        fb[~branches_flow] = amb - t_init_i1[~branches_flow]
        dfb_dt = np.zeros_like(cp_b)
        dfb_dt[branches_flow] = np.exp(- alpha[branches_flow] * length[branches_flow] /
                                       (cp_b[branches_flow] * mdot[branches_flow]))
        dfb_dtout = - np.ones_like(cp_b)

        fnt[~branches_flow] = 0
        dfnt_dt[~branches_flow] = 0
        dfnt_dtout[~branches_flow] = 0

    return fnt, dfnt_dt, dfnt_dtout, fb, dfb_dt, dfb_dtout


def derivatives_node_thermal_np(node_pit, branch_pit,
                                 node_pit_old, node_pit_old_lookup,
                                 from_nodes, to_nodes,
                                 t_init_i, t_init_n,
                                 cp_b, rho, dt, transient, amb):
    """Node stagnant thermal derivatives: fn, dfn_dt. Must be called with the full branch pit."""
    branches_flow = branches_not_zero_flow(branch_pit)
    nodes_flow = np.isin(np.arange(len(node_pit)),
                         np.concatenate([from_nodes[branches_flow], to_nodes[branches_flow]]))

    fn = np.zeros_like(t_init_n)
    dfn_dt = np.zeros_like(t_init_n)

    if transient:
        # see derivatives_branch_thermal_np: the area is the thermal capacity regularizing the
        # stagnant node, so branches without a diameter fall back to a reference area
        area = stagnant_branch_area(branch_pit)
        alpha = branch_pit[:, IdxBranch.U] * np.pi * branch_pit[:, IdxBranch.DO]
        t_amb = branch_pit[:, IdxBranch.TEXT]

        if np.any(~nodes_flow):
            fn_zero = ~nodes_flow[from_nodes]
            tn_zero = ~nodes_flow[to_nodes]

            t_from_node_vor_zero = node_pit_old[from_nodes[fn_zero], node_pit_old_lookup[IdxNode.TINIT]]
            t_to_node_vor_zero = node_pit_old[to_nodes[tn_zero], node_pit_old_lookup[IdxNode.TINIT]]
            t_to_node = node_pit[to_nodes[tn_zero], IdxNode.TINIT]

            fn_eq = (rho[fn_zero] * area[fn_zero] * cp_b[fn_zero] * (1 / dt)
                     * (t_init_i[fn_zero] - t_from_node_vor_zero)
                     - alpha[fn_zero] * (t_amb[fn_zero] - t_init_i[fn_zero]))

            tn_eq = (rho[tn_zero] * area[tn_zero] * cp_b[tn_zero] * (1 / dt)
                     * (t_to_node - t_to_node_vor_zero)
                     - alpha[tn_zero] * (t_amb[tn_zero] - t_to_node))

            fn_deriv = (rho[fn_zero] * area[fn_zero] * cp_b[fn_zero] * (1 / dt) + alpha[fn_zero])
            tn_deriv = (rho[tn_zero] * area[tn_zero] * cp_b[tn_zero] * (1 / dt) + alpha[tn_zero])

            fn_nodes, fn_eq_sum, fn_deriv_sum = _sum_by_group_np(
                from_nodes[fn_zero], fn_eq, fn_deriv
            )
            tn_nodes, tn_eq_sum, tn_deriv_sum = _sum_by_group_np(
                to_nodes[tn_zero], tn_eq, tn_deriv
            )

            fn[fn_nodes] += fn_eq_sum
            fn[tn_nodes] += tn_eq_sum
            dfn_dt[fn_nodes] += fn_deriv_sum
            dfn_dt[tn_nodes] += tn_deriv_sum
    else:
        fn[~nodes_flow] = amb - t_init_n[~nodes_flow]
        dfn_dt[~nodes_flow] = - np.ones(np.sum(~nodes_flow))

    return fn, dfn_dt


def calc_medium_pressure_with_derivative_np(p_init_i_abs, p_init_i1_abs):
    val = 2 / 3
    p_m = p_init_i_abs.copy()
    der_p_m = np.ones_like(p_init_i_abs)
    der_p_m1 = np.ones_like(p_init_i_abs) * (-1)
    p_differs = p_init_i_abs != p_init_i1_abs

    if not np.any(p_differs):
        return p_m, der_p_m, der_p_m1

    p_sq = p_init_i_abs[p_differs] ** 2
    p1_sq = p_init_i1_abs[p_differs] ** 2
    diff_p_sq = p_sq - p1_sq
    diff_p_sq_div = np.divide(1, diff_p_sq)
    diff_p_cub = p_init_i_abs[p_differs] ** 3 - p_init_i1_abs[p_differs] ** 3
    factor = diff_p_sq_div ** 2 * val

    p_m[p_differs] = val * diff_p_cub * diff_p_sq_div
    der_p_m[p_differs] = (3 * p_sq * diff_p_sq - 2 * p_init_i_abs[p_differs] * diff_p_cub) * factor
    der_p_m1[p_differs] = (-3 * p1_sq * diff_p_sq + 2 * p_init_i1_abs[p_differs] * diff_p_cub) \
                          * factor

    return p_m, der_p_m, der_p_m1


def calc_derived_values_np(node_pit, from_nodes, to_nodes):
    tinit_branch = (node_pit[from_nodes, IdxNode.TINIT] + node_pit[to_nodes, IdxNode.TINIT]) / 2
    height_difference = node_pit[from_nodes, IdxNode.HEIGHT] - node_pit[to_nodes, IdxNode.HEIGHT]
    p_init_i_abs = node_pit[from_nodes, IdxNode.PINIT] + node_pit[from_nodes, IdxNode.PAMB]
    p_init_i1_abs = node_pit[to_nodes, IdxNode.PINIT] + node_pit[to_nodes, IdxNode.PAMB]
    return tinit_branch, height_difference, p_init_i_abs, p_init_i1_abs
