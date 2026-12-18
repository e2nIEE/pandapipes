# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import numpy as np

from pandapipes.component_models.abstract_models.base_component import Component
from pandapipes.idx_branch import IdxBranch
from pandapipes.component_models.component_toolbox import build_pit_entries
from pandapipes.pf.pipeflow_setup import get_net_option, get_table_number, get_lookup
from pandapipes.pf.system_index import PitEntries
from pandapipes.enums import SimMode

try:
    import pandaplan.core.pplog as logging
except ImportError:
    import logging

logger = logging.getLogger(__name__)


def _implements(cls, method_name):
    """Whether *cls* (or a parent below BranchComponent) overrides *method_name*."""
    return getattr(cls, method_name).__func__ is not getattr(BranchComponent, method_name).__func__


class BranchComponent(Component):

    def __init_subclass__(cls, **kwargs):
        """Ensure a component defines its junction columns in exactly one way (incl. parents)."""
        super().__init_subclass__(**kwargs)
        if _implements(cls, "from_to_node_cols") and _implements(cls, "from_to_node_col_tuples"):
            raise TypeError(
                f"{cls.__name__} implements both from_to_node_cols and from_to_node_col_tuples; "
                f"only one of them is allowed, the other one is derived")

    @classmethod
    def table_name(cls):
        raise NotImplementedError

    @classmethod
    def active_identifier(cls):
        raise NotImplementedError()

    @classmethod
    def get_connected_node_type(cls):
        raise NotImplementedError

    @classmethod
    def from_to_node_cols(cls):
        """
        The from and to junction column of a component connecting exactly two junctions.

        Components implement either this method or :meth:`from_to_node_col_tuples`, never both
        (also not via inheritance). If the latter is implemented with a single pair, that pair is
        returned. Components with several pairs raise an error instead of silently returning one
        of them: callers that may handle such components have to use
        :meth:`from_to_node_col_tuples`.

        :return: from junction column and to junction column
        :rtype: tuple[str, str]
        """
        if not _implements(cls, "from_to_node_col_tuples"):
            raise NotImplementedError(
                f"{cls.__name__} must implement from_to_node_cols or from_to_node_col_tuples")
        edges = cls.from_to_node_col_tuples()
        if len(edges) != 1:
            raise ValueError(
                f"{cls.__name__} connects more than two junctions; use from_to_node_col_tuples "
                f"instead of from_to_node_cols")
        return edges[0]

    @classmethod
    def from_to_node_col_tuples(cls):
        """
        All from and to junction columns of the component.

        One (from, to) column pair per edge. Components connecting more than two junctions (e.g. a
        heat transformer between a primary and a secondary loop) list several pairs. Topology and
        toolbox functions (graph creation, reindexing, subnet selection, ...) consider all of these
        columns. Components implement either this method or :meth:`from_to_node_cols`, never both;
        in the latter case its pair is the only entry.

        :return: tuple of (from junction column, to junction column) pairs, one per edge
        :rtype: tuple[tuple[str, str], ...]
        """
        if not _implements(cls, "from_to_node_cols"):
            raise NotImplementedError(
                f"{cls.__name__} must implement from_to_node_cols or from_to_node_col_tuples")
        return (tuple(cls.from_to_node_cols()),)

    @classmethod
    def get_component_input(cls):
        raise NotImplementedError

    @classmethod
    def create_branch_lookups(cls, net, ft_lookups, table_lookup, idx_lookups, current_start,
                              current_table, internals):
        """Function which creates branch lookups.

        :param net: The pandapipes network
        :type net: pandapipesNet
        :param ft_lookups:
        :type ft_lookups:
        :param table_lookup:
        :type table_lookup:
        :param idx_lookups:
        :type idx_lookups:
        :param current_table:
        :type current_table:
        :param current_start:
        :type current_start:
        :param internals:
        :type internals:
        :return:
        :rtype:
        """
        raise NotImplementedError

    @classmethod
    def register_pit_branch_entries(cls, net, branch_pit, node_pit, registry) -> None:
        f, t = get_lookup(net, "branch", "from_to")[cls.table_name()]
        if not len(net[cls.table_name()]):
            return

        rows = np.arange(f, t, dtype=np.int32)

        if not get_net_option(net, "transient") or get_net_option(net, "simulation_time_step") == 0:
            branch_table_nr = get_table_number(get_lookup(net, "branch", "table"), cls.table_name())
            registry.add(PitEntries(*build_pit_entries(
                rows,
                [IdxBranch.TABLE_IDX],
                [float(branch_table_nr)],
            )))

    @classmethod
    def get_result_table(cls, net):
        raise NotImplementedError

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
        raise NotImplementedError
