# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from pandapipes.component_models.component_toolbox import init_results_element
from pandapipes.enums import SimMode, PhysDomain

try:
    import pandaplan.core.pplog as logging
except ImportError:
    import logging

logger = logging.getLogger(__name__)


class ComponentMeta(type):
    """
    Metaclass of all components.

    It carries no behaviour of its own. Its only purpose is to make component classes identifiable
    by their type, so that the JSON serialization can dispatch on them (see
    pandapipes.io.io_utils.json_component) without having to hook into the serialization of every
    class.
    """


class Component(metaclass=ComponentMeta):

    @classmethod
    def table_name(cls):
        raise NotImplementedError()

    @classmethod
    def get_component_input(cls):
        """Get component input.

        :return:
        :rtype:
        """
        raise NotImplementedError

    @classmethod
    def couple_connectivity(cls, net, nodes_connected, branches_connected):  # pylint: disable=unused-argument
        """Hook of the connectivity check for components whose branches depend on each other.

        Called after each connectivity search. A component that finds its branches coupled in a way
        the search can't see (e.g. a branch without a path to a slack that must switch off the
        slack of another branch) returns what has to be taken out; the search is then repeated
        until no component asks for further changes.

        :param net: The pandapipes network
        :type net: pandapipesNet
        :param nodes_connected: nodes reached by the last search, over the node pit
        :type nodes_connected: np.array(bool)
        :param branches_connected: branches reached by the last search, over the branch pit
        :type branches_connected: np.array(bool)
        :return: (branches_off, slack_nodes_off) as boolean masks over the branch and the node pit,
            or None if nothing has to be taken out (default)
        :rtype: tuple(np.array(bool), np.array(bool)) or None
        """
        return None

    @classmethod
    def create_node_lookups(cls, net, ft_lookups, table_lookup, idx_lookups, current_start,
                            current_table, internals):
        """Function which creates node lookups.

        :param net: The pandapipes network
        :type net: pandapipesNet
        :param ft_lookups:
        :type ft_lookups:
        :param table_lookup:
        :type table_lookup:
        :param idx_lookups:
        :type idx_lookups:
        :param current_start:
        :type current_start:
        :param current_table:
        :type current_table:
        :param internals:
        :type internals:
        :return:
        :rtype:
        """
        return current_start, current_table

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
        return current_start, current_table

    @classmethod
    def register_pit_node_entries(cls, net, node_pit, registry) -> None:
        pass

    @classmethod
    def register_pit_branch_entries(cls, net, branch_pit, node_pit, registry) -> None:
        pass

    @classmethod
    def create_component_array(cls, net, component_pits):
        """Create an internal array of the component in analogy to the pit.

        Holds component-specific entries that are not needed in the pit.

        :param net: The pandapipes network
        :type net: pandapipesNet
        :param component_pits: dictionary of component specific arrays
        :type component_pits: dict
        :return:
        :rtype:
        """
        pass

    @classmethod
    def register_equations(cls, net, branch_pit, node_pit, sys_idx, registry, domain: PhysDomain):
        """Register this component's equations for one physical domain.

        Called once per domain being solved, so a component only registers the equation
        blocks that belong to ``domain``.

        :param net: The pandapipes network
        :type net: pandapipesNet
        :param branch_pit: The active branch pit
        :type branch_pit: np.ndarray
        :param node_pit: The active node pit
        :type node_pit: np.ndarray
        :param sys_idx: Index layout of the system currently being assembled
        :type sys_idx: BaseSystemIndex
        :param registry: Registry collecting the assembled equation blocks
        :type registry: ComponentRegistry
        :param domain: The physical domain of the calculation
        :type domain: PhysDomain
        """
        pass

    @classmethod
    def rerun_hydraulics(cls, net, branch_pit, node_pit, idx_lookups, options):  # pylint: disable=unused-argument
        return False

    @classmethod
    def rerun_thermal(cls, net, branch_pit, node_pit, idx_lookups, options):  # pylint: disable=unused-argument
        return False

    @classmethod
    def init_results(cls, net):
        """Function that intializes the result table for the component.

        :param net: The pandapipes network
        :type net: pandapipesNet
        :return: No Output.
        """
        output, all_float = cls.get_result_table(net)
        init_results_element(net, cls.table_name(), output, all_float)
        res_table = net["res_" + cls.table_name()]
        return res_table

    @classmethod
    def get_result_table(cls, net):
        """Get result table.

        :param net: a pandapipes net
        :type net: pandapipes.pandapipesNet
        :return:
        :rtype:
        """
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
