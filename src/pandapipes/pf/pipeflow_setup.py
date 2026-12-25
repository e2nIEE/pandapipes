# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import copy

import numpy as np
from pandapower.auxiliary import ppException
from scipy.sparse import coo_matrix, csgraph

from pandapipes.idx_branch import IdxBranch
from pandapipes.idx_node import IdxNode
from pandapipes.properties.fluids import get_fluid
from pandapipes.enums import SimMode, PhysDomain
import pandapipes.pf.friction_factor_model as fm
from pandapipes.pf.internals_toolbox import get_from_nodes_corrected, get_to_nodes_corrected
from pandapipes.pf.system_index import PitEntries, PitRegistry

try:
    import numba
    from numba import jit

    numba_installed = True
except ImportError:
    from pandapower.pf.no_numba import jit

    numba_installed = False

try:
    import pandaplan.core.pplog as logging
except ImportError:
    import logging

logger = logging.getLogger(__name__)

default_options = {"friction_model": fm.Nikuradse(), "tol_p": 1e-5, "tol_m": 1e-5,
                   "tol_T": 1e-3, "tol_res": 1e-3, "max_iter_hyd": 10, "max_iter_therm": 10,
                   "max_iter_bidirect": 10, "error_flag": False, "alpha": 1,
                   "nonlinear_method": "constant", "sim_mode": SimMode.HYD,
                   "ambient_temperature": 293.15, "check_connectivity": True,
                   "max_iter_colebrook": 10, "use_numba": True,
                   "quit_on_inconsistency_connectivity": False, "calc_compression_power": True,
                   "transient": False, "dt": None, "tolerance_colebrook": 1e-4,
                   "rerun": True}


def get_net_option(net, option_name):
    """Returns the requested option of the given net. Raises a UserWarning if the option was not found.

    :param net: pandapipesNet for which option is requested
    :type net: pandapipesNet
    :param option_name: Name of requested option
    :type option_name: str
    :return: option - The value of the option
    """
    try:
        return net["_options"][option_name]
    except KeyError:
        raise UserWarning("The option %s is not stored in the pandapipes net." % option_name)


def is_transient_warm_start(net):
    """Check whether the current pipeflow continues a converged transient time step.

    In that case the pit still holds the previous time step's solution, which components must
    not overwrite with their initial guesses (TINIT, PINIT, TOUTINIT, MDOTINIT): it serves as
    starting point for the Newton-Raphson solver and lets the hydraulics see the simulated
    temperatures. Boundary conditions (e.g. ext_grid pressure/temperature) are still set.

    :param net: The pandapipes net for which to perform the pipeflow
    :type net: pandapipesNet
    :return: True if this is a transient follow-up time step whose predecessor converged
    :rtype: bool
    """
    return (bool(get_net_option(net, "transient"))
            and get_net_option(net, "simulation_time_step") != 0
            and bool(net.converged))


def get_net_options(net, *option_names):
    """Returns several requested options of the given net. Raises a UserWarning if any of the options was not found.

    :param net: pandapipesNet for which option is requested
    :type net: pandapipesNet
    :param option_names: Names of requested options (as args)
    :type option_names: str
    :return: option - Tuple with values of the options
    """
    return (get_net_option(net, option) for option in list(option_names))


def set_net_option(net, option_name, option_value):
    """Auxiliary function to set the value of a specific option (options are saved in a dict).

    :param net: pandapipesNet for which option shall be set
    :type net: pandapipesNet
    :param option_name: Name under which the option shall be saved
    :type option_name: str
    :param option_value: Value that shall be set for the given option
    :return: No output
    """
    net["_options"][option_name] = option_value


def add_table_lookup(table_lookup, table_name, table_number):
    """Auxiliary function to add a lookup between table name in the pandapipes net and table number in the internal structure (pit).

    :param table_lookup: The lookup dictionary from table names to internal number (n2t) and vice \
                versa (t2n)
    :type table_lookup: dict
    :param table_name: Name of the table that shall be mapped to number
    :type table_name: str
    :param table_number: Number under which the table is saved in the pit
    :type table_number: int
    :return: No output
    """
    table_lookup["n2t"][table_number] = table_name
    table_lookup["t2n"][table_name] = table_number


def get_table_number(table_lookup, table_name):
    """Auxiliary function to retrieve the internal pit number for a given pandapipes net table name \
    from the table lookup.

    :param table_lookup: The lookup dictionary from table names to internal number (n2t) and vice \
                versa (t2n)
    :type table_lookup: dict
    :param table_name: Name of the table for which the internal number shall be retrieved
    :type table_name: str
    :return: table_number - Internal number of the given table name within the pit
    :rtype: int
    """
    if table_name not in table_lookup["t2n"]:
        return None
    return table_lookup["t2n"][table_name]


def get_table_name(table_lookup, table_number):
    """Auxiliary function to retrieve the pandapipes net table name for a given internal pit number \
    from the table lookup.

    :param table_lookup: The lookup dictionary from table names to internal number (n2t) and vice \
                versa (t2n)
    :type table_lookup: dict
    :param table_number: Internal number of the table for which the name shall be retrieved
    :type table_number: int
    :return: table_name - pandapipes net table name for the internal pit number
    :rtype: str

    """
    if table_number not in table_lookup["n2t"]:
        return None
    return table_lookup["n2t"][table_number]


def get_lookup(net, pit_type="node", lookup_type="index"):
    """Returns internal lookups which are mostly defined in the function `create_lookups`.

    :param net: The pandapipes net for which the lookup is requested
    :type net: pandapipesNet
    :param pit_type: Identifier which of the two pits ("branch" or "node") the lookup belongs to
    :type pit_type: str
    :param lookup_type: Name of the lookup type
    :type lookup_type: str
    :return: lookup - A lookup (mostly a dict with mappings from pandapipesNet to internal
            structure)
    :rtype: dict, np.array, ....

    """
    pit_type = pit_type.lower()
    lookup_type = lookup_type.lower()
    all_lookup_types = ["index", "table", "from_to", "active",
                        "active_hydraulics", "active_heat_transfer",
                        "length", "from_to_active_hydraulics", "from_to_active_heat_transfer",
                        "index_active_hydraulics", "index_active_heat_transfer", "old_pit_cols"]
    if lookup_type not in all_lookup_types:
        type_names = "', '".join(all_lookup_types)
        logger.error("No lookup type '%s' exists. Please choose one of '%s'.",
                     lookup_type, type_names)
        return None
    if pit_type not in ["node", "branch"]:
        logger.error("No pit type '%s' exists. Please choose one of 'node' and 'branch'.",
                     pit_type)
        return None
    return net["_lookups"]["%s_%s" % (pit_type, lookup_type)]


def set_user_pf_options(net, reset=False, **kwargs):
    """Set the "user_pf_options" dictionary for net.

    Stored options override the library defaults. Options passed directly to
    ``pipeflow()`` take precedence for that run. Use ``reset=True`` to clear
    previously stored options before applying any new ones.

    :param net: pandapipes network for which to create user options
    :type net: pandapipesNet
    :param reset: Specifies whether the user_pf_options is removed before setting new options
    :type reset: bool, default False
    :param kwargs: pipeflow options that shall be set, e.g. tol_m = 1e-7
    :return: No output
    """
    if reset or 'user_pf_options' not in net.keys():
        net['user_pf_options'] = dict()

    additional_kwargs = set(kwargs.keys()) - set(default_options.keys()) - {"fluid"}
    if len(additional_kwargs) > 0:
        logger.info('parameters %s are not in the list of standard options',
                    list(additional_kwargs))

    net.user_pf_options.update(kwargs)


def init_options(net, **kwargs):
    r"""Initializes physical and mathematical constants included in pandapipes.
    In addition, options for the nonlinear and time-dependent solver are also set.

    Those are the options that can be set and their default values:

    - **max_iter_hyd** (int): 10 - If the hydraulics simulation is terminated after a
      certain amount of iterations, this is the number of iterations.

    - **max_iter_therm** (int): 10 - If the thermal simulation is terminated after a
      certain amount of iterations, this is the number of iterations.

    - **tol_p** (float): 1e-5 - Tolerance for the maximum absolute pressure change
      between iterations, in bar.

    - **tol_m** (float): 1e-5 - Tolerance for the maximum absolute mass flow change
      between iterations, in kg/s.

    - **tol_T** (float): 1e-3 - Tolerance for the maximum absolute temperature change
      between iterations, in K.

    - **tol_res** (float): 1e-3 - Tolerance for the maximum absolute equation residual.

    - **ambient_temperature** (float): 293.15 - Default ambient temperature in K.

    - **friction_model** (FrictionFactorModel): ``pp.Nikuradse()`` - The friction model
      used to compute the Darcy-Weisbach friction factor :math:`\lambda`. See
      :ref:`friction_factor_models` for the full list of built-in and custom options.

    - **alpha** (float): 1 - The step width for the Newton iterations. If the Newton
      steps shall be damped, **alpha** can be reduced. See also the
      **nonlinear_method** parameter.

    - **nonlinear_method** (str): "constant" - The option of how the damping factor
      **alpha** is determined in each iteration. It can be "constant" (i.e. **alpha**
      is always the same in each iteration) or "automatic", in which case **alpha** is
      adapted automatically with respect to the convergence behaviour.

    - **sim_mode** (SimMode): SimMode.HYD - Define the calculation mode: what shall be
      calculated - solely hydraulics (:class:`SimMode.HYD`), solely heat transfer
      (:class:`SimMode.HEAT`) or both combined sequentially (:class:`SimMode.SEQ`) or
      bidirectionally (:class:`SimMode.BIDIR`). The public keyword ``mode`` is still accepted
      and converted to ``sim_mode`` internally.

    - **check_connectivity** (bool): True - If True, a connectivity check is performed
      at the beginning of the pipeflow and parts of the net that are not connected to
      external grids are set inactive.

    - **quit_on_inconsistency_connectivity** (bool): False - If True, inconsistencies in
      the connectivity check raise an error, otherwise they are handled. Inconsistencies
      mean that out of service nodes are connected to in service branches. If that is
      the case and the flag is set to False, the connected nodes are activated.

    - **use_numba** (bool): True - If True, use numba for more efficient internal
      calculations

    - **max_iter_bidirect** (int): 10 - Maximum number of bidirectional solver iterations.

    - **calc_compression_power** (bool): True - Include pump power in the result table.

    - **transient** (bool): False - Enable transient heat transfer calculations.

    - **dt** (float or None): None - Time step in seconds for transient calculations.

    - **rerun** (bool): True - Allow components to request a repeat of the solver run.

    - **max_iter_colebrook** (int): 10 - Maximum number of iterations when using
      ``friction_model="colebrook"``.

    - **tolerance_colebrook** (float): 1e-4 - Convergence tolerance when using
      ``friction_model="colebrook"``.

    :param net: The pandapipesNet for which the options are initialized
    :type net: pandapipesNet
    :return: No output

    :Example:
        >>> init_options(net)

    """
    user_pf_options = net.get("user_pf_options", {})

    # prevent mutations
    default_options_copy = copy.deepcopy(default_options)
    user_pf_options_copy = copy.deepcopy(user_pf_options)
    kwargs_copy = copy.deepcopy(kwargs)

    for options in (user_pf_options_copy, kwargs_copy):
        _iteration_check(options)

    opts = {
        # Base layer: default options (lowest priority)
        **default_options_copy,
        # Middle layer: net options (overrides defaults)
        **user_pf_options_copy,
        # Top layer: call-specific parameters (highest priority)
        **kwargs_copy,
    }

    keys_to_exclude = {"interactive_plotting", "t_start"}
    for k in keys_to_exclude:
        opts.pop(k, None)

    if not numba_installed:
        if opts["use_numba"]:
            logger.info(
                "numba is not installed. Install numba first before you set the 'use_numba'"
                " flag to True. The pipeflow will be performed without numba speedup.",
            )
        opts["use_numba"] = False
    opts["fluid"] = get_fluid(net).name
    _mode_check(opts)
    _get_friction_factor_model(opts)

    net["_options"] = opts


def _iteration_check(opts):
    if not opts:
        return

    modes = "hyd", "therm", "bidirect"
    iter_key = "iter"
    n_iter = opts.get(iter_key, None)
    for mode in modes:
        key = f"max_iter_{mode}"

        if n_iter is not None:
            # if both defined
            if key in opts:
                logger.info(
                    f"{key!r} will overwrite {iter_key!r}",
                )
            else:
                opts[key] = n_iter


def _mode_check(opts):
    sim_mode = opts.get("mode", None)
    # allow "mode" keyword in public api,
    # but convert it to "sim_mode" for internal use
    if sim_mode is not None:
        opts["sim_mode"] = SimMode(opts.pop("mode"))
    if opts["sim_mode"] == SimMode.ALL:
        logger.warning(
            "mode 'all' is deprecated and will be removed in a future release. "
            "Use 'sequential' or 'bidirectional' instead. "
            "For now 'all' is set equal to 'sequential'.",
        )
        opts["sim_mode"] = SimMode.SEQ


def _get_friction_factor_model(opts):
    """Backwards-compatibility utility: if the friction model was given as a string,
    replace it in-place with the corresponding model instance.
    """
    friction_factor_model = opts["friction_model"]
    if isinstance(friction_factor_model, fm.FrictionFactorModel):
        return

    if friction_factor_model == "colebrook":
        friction_factor_model = fm.Colebrook(
            tolerance=opts.get("tolerance_colebrook", 1e-4),
            max_iter=opts.get("max_iter_colebrook", 100),
        )
    elif friction_factor_model == "swamee-jain":
        friction_factor_model = fm.SwameeJain()
    else:
        friction_factor_model = fm.Nikuradse()
    opts["friction_model"] = friction_factor_model


def create_internal_results(net):
    """Initializes a dictionary that shall contain some internal results later.

    :param net: pandapipes net to which internal result dict will be added
    :type net: pandapipesNet
    :return: No output
    """
    net["_internal_results"] = dict()


def write_internal_results(net, **kwargs):
    """Add specified values to the internal result dictionary of the given pandapipes net.

    If internal results are not yet defined for the net, they are created as well.

    :param net: pandapipes net for which to update internal result dict
    :type net: pandapipesNet
    :param kwargs: Additional keyword arguments with the internal result values
    :return: No output

    """
    if "_internal_results" not in net:
        create_internal_results(net)
    net["_internal_results"].update(kwargs)


def _drop_pit_column(registry, col):
    """Remove all (row, col) entries targeting ``col`` from a PitRegistry, preserving any other columns bundled in the same PitEntries.

    Used so a reused pit's already-solved values (e.g. MDOTINIT/PINIT for a standalone
    heat-transfer run) aren't reset to fresh initial guesses by component registration.

    :param registry: the PitRegistry to filter in place
    :type registry: pandapipes.pf.system_index.PitRegistry
    :param col: PIT column index to drop
    :type col: int
    :return: No output
    """
    for bucket in (registry.default, registry.overrides):
        for i, e in enumerate(bucket):
            keep = e.cols != col
            if not np.all(keep):
                bucket[i] = PitEntries(e.rows[keep], e.cols[keep], e.data[keep], e.mode)


def initialize_pit(net):
    """Initializes and fills the internal structure which is called pit (pandapipes internal tables).

    The structure is a dictionary which should contain one array for all nodes and one array for
    all branches of the net (c.f. also `create_empty_pit`).

    :param net: The pandapipes network for which to create and fill the internal structure
    :type net: pandapipesNet
    :return: (node_pit, branch_pit) - The two internal structure arrays
    :rtype: tuple(np.array)

    """
    if (not get_net_option(net, "transient") or
            get_net_option(net, "simulation_time_step") == 0
    ):
        if get_net_option(net, "sim_mode") == SimMode.HEAT:
            if "_pit" not in net:
                raise UserWarning("There are no hydraulic results given!")
            # net.converged reflects the outcome of whichever hydraulics run last populated
            # "_pit" (Calculation.run() sets it at the start and updates it every iteration of
            # that SAME call, so it can't be stale from some unrelated, older run) - a caller that
            # catches PipeflowNotConverged from a hydraulics run and continues (e.g. to keep
            # processing a batch of nets) would otherwise silently get a standalone heat-transfer
            # solve built on top of the unconverged, physically meaningless mdot/p values that
            # non-convergent run still left behind, with a correct-looking net.converged=True
            # from the heat run's OWN convergence masking that the underlying hydraulics never
            # actually converged.
            if not net.converged:
                raise PipeflowNotConverged(
                    "The hydraulic calculation has not converged - a standalone heat-transfer "
                    "run cannot be based on its results. Run a converged hydraulics/sequential "
                    "pipeflow first.")
            pit = net["_pit"]
        else:
            pit = create_empty_pit(net)
    else:
        pit = net["_pit"]

    if get_net_option(net, "transient") and get_net_option(net,"simulation_time_step") != 0 and net.converged:
        create_old_pit(net, [IdxNode.TINIT], [IdxBranch.TOUTINIT])

    node_pit = pit["node"]
    branch_pit = pit["branch"]

    branch_registry = PitRegistry()
    node_registry = PitRegistry()
    for comp in net['component_list']:
        comp.register_pit_branch_entries(net, branch_pit, node_pit, branch_registry)
        comp.register_pit_node_entries(net, node_pit, node_registry)
        comp.create_component_array(net, pit["components"])

    if get_net_option(net, "sim_mode") == SimMode.HEAT:
        # a standalone heat-transfer run reuses the pit from a prior hydraulic solve (see above) -
        # keep its already-solved MDOTINIT/PINIT instead of letting component registration reset
        # them to fresh initial guesses
        _drop_pit_column(branch_registry, IdxBranch.MDOTINIT)
        _drop_pit_column(node_registry, IdxNode.PINIT)

    branch_registry.apply(branch_pit)
    node_registry.apply(node_pit)

    if not get_net_option(net, "transient") or get_net_option(net, "simulation_time_step") == 0:
        # This needs to be done after the pit values are set
        create_old_pit(net, [IdxNode.TINIT], [IdxBranch.TOUTINIT])
    elif not net.converged:
        # the unconverged pit values are no valid thermal state - keep the old pit, which still
        # holds the state the failed time step started from
        set_old_pit_lookups(net, [IdxNode.TINIT], [IdxBranch.TOUTINIT])
        logger.warning("The previous transient time step did not converge. The thermal state of "
                       "the last converged time step is used as starting state instead.")

    if len(pit["node"]) == 0:
        logger.warning("There are no nodes defined. "
                       "You need at least one node! "
                       "Without any nodes, you are not able to conduct a pipeflow!")


def create_empty_pit(net):
    """Creates an empty internal structure which is called pit (pandapipes internal tables).

    The structure is a dictionary which should contain one array for all nodes and one array for\
    all branches of the net. It is very often referred to within the pipeflow. So the structure in\
    general looks like this:

    >>> net["_pit"] = {"node": np.array((no_nodes, col_nodes), dtype=np.float64),
    >>>                "branch": np.array((no_branches, col_branches), dtype=np.float64)}

    :param net: The pandapipes net to which to add the empty structure
    :type net: pandapipesNet
    :return: pit - The dict of arrays with the internal node / branch structure
    :rtype: dict

    """
    node_length = get_lookup(net, "node", "length")
    branch_length = get_lookup(net, "branch", "length")
    # init empty pit
    pit = {"node": np.zeros((node_length, IdxNode.node_cols), dtype=np.float64),
           "branch": np.zeros((branch_length, IdxBranch.branch_cols), dtype=np.float64),
           "components": {}}
    net["_pit"] = pit
    return pit

def create_old_pit(net, required_node_cols=None, required_branch_cols=None):
    """Creates an empty internal partial structure of the given internal structure which is called \
    old_pit (old pandapipes internal tables).

    The structure is a dictionary which should contain \
    one array for all nodes and one array for all branches of the net. \
    In general looks like this:

    >>> net["_old_pit"] = {"node": np.array((no_nodes, required_node_cols), dtype=np.float64),
    >>>                    "branch": np.array((no_branches, required_branch_cols), dtype=np.float64)}

    :param net: The pandapipes net to which to add the empty structure
    :type net: pandapipesNet
    :param required_node_cols: The node cols that should be kept
    :type required_node_cols: list, default None
    :param required_branch_cols: The branch cols that should be kept
    :type required_branch_cols: list, default None
    :return: pit - The dict of arrays with the internal node / branch structure
    :rtype: dict

    """
    pit = dict(keys=['node', 'branch'])
    if required_node_cols is None:
        required_node_cols = []
    if required_branch_cols is None:
        required_branch_cols = []
    pit["node"] = copy.deepcopy(net._pit["node"][:, required_node_cols])
    pit["branch"] = copy.deepcopy(net._pit["branch"][:, required_branch_cols])
    set_old_pit_lookups(net, required_node_cols, required_branch_cols)
    net["_old_pit"] = pit
    return pit


def set_old_pit_lookups(net, required_node_cols, required_branch_cols):
    """Create the lookups from pit columns to the columns of the old pit.

    create_lookups rebuilds all lookups in every pipeflow, so these have to be set again whenever
    an existing old pit is reused.

    :param net: The pandapipes net to which to add the lookups
    :type net: pandapipesNet
    :param required_node_cols: The node cols that are kept in the old pit
    :type required_node_cols: list
    :param required_branch_cols: The branch cols that are kept in the old pit
    :type required_branch_cols: list
    :return: No output
    """
    nc = - np.ones(max(required_node_cols) + 1, dtype=np.int32)
    bc = - np.ones(max(required_branch_cols) + 1, dtype=np.int32)
    nc[required_node_cols] = range(len(required_node_cols))
    bc[required_branch_cols] = range(len(required_branch_cols))
    net._lookups["node_old_pit_cols"] = nc
    net._lookups["branch_old_pit_cols"] = bc

def init_all_result_tables(net):
    """Initialize the result tables of all components in the net.

    :param net: pandapipes net for which to extract results into net.res_xy
    :type net: pandapipesNet
    :return: No output

    """
    for comp in net['component_list']:
        comp.init_results(net)


def create_lookups(net):
    """Create all lookups necessary for the pipeflow of the given net.

    The lookups are usually:

      - node_from_to: The start and end indices of all node component tables within the pit
      - branch_from_to: The start and end indices of all branch component tables within the pit
      - node_table: Dictionary to determine indices for node component tables (e.g. \
                    {"junction": 0}). Can be arbitrary and strongly depends on the component order \
                    given by `get_component_list`.
      - branch_table: Dictionary to determine indices for branch component tables (e.g.\
                      {"pipe": 0, "valve": 1}). Can be arbitrary and strongly depends on the\
                      component order given by `get_component_list`.
      - node_index: Lookup from component index (e.g. junction 2) to pit index (e.g. 0) for nodes.
      - branch_index: Lookup from component index (e.g. pipe 1) to pit index (e.g. 5) for branches.
      - internal_nodes_lookup: Lookup for internal nodes of branch components that makes result\
                               extraction a lot easier.

    :param net: The pandapipes network for which to create the lookups
    :type net: pandapipesNet
    :return: No output

    """
    node_ft_lookups, node_idx_lookups, node_from, node_table_nr = dict(), dict(), 0, 0
    branch_ft_lookups, branch_idx_lookups, branch_from, branch_table_nr = dict(), dict(), 0, 0
    branch_table_lookups = {"t2n": dict(), "n2t": dict()}
    node_table_lookups = {"t2n": dict(), "n2t": dict()}
    internal_nodes = dict()
    internal_branches = dict()

    # Phase 1: node and branch lookups
    for comp in net['component_list']:
        branch_from, branch_table_nr = comp.create_branch_lookups(
            net, branch_ft_lookups, branch_table_lookups, branch_idx_lookups, branch_from, branch_table_nr,
            internal_branches)
        node_from, node_table_nr = comp.create_node_lookups(
            net, node_ft_lookups, node_table_lookups, node_idx_lookups, node_from, node_table_nr,
            internal_nodes)

    net["_lookups"] = {"node_from_to": node_ft_lookups, "branch_from_to": branch_ft_lookups,
                       "node_table": node_table_lookups, "branch_table": branch_table_lookups,
                       "node_index": node_idx_lookups, "branch_index": branch_idx_lookups,
                       "node_length": node_from, "branch_length": branch_from,
                       "internal_nodes": internal_nodes, "internal_branches": internal_branches}


def hydraulic_slack_mask(net):
    """Boolean mask over node_pit marking the hydraulic slacks (P-type nodes)."""
    node_pit = net["_pit"]["node"]
    return node_pit[:, IdxNode.NODE_TYPE] == IdxNode.P


def heat_transfer_slack_mask(net):
    """Boolean mask over node_pit marking the heat-transfer slacks (T-/GE-type nodes)."""
    node_pit = net["_pit"]["node"]
    return (node_pit[:, IdxNode.NODE_TYPE_T] == IdxNode.T) | (node_pit[:, IdxNode.NODE_TYPE_T] == IdxNode.GE)


def identify_active_nodes_branches(net, slack_mask, active_node_lookup=None, active_branch_lookup=None):
    """Create the connectivity lookup for nodes and branches.

    If the option "check_connectivity" is set, a full connectivity check is performed based on a
    sparse matrix graph search starting from the nodes marked by ``slack_mask``. Otherwise, just
    the "ACTIVE" identifier of the respective components is used.

    Hydraulics and heat transfer only differ in which nodes count as slacks (see
    :func:`hydraulic_slack_mask` / :func:`heat_transfer_slack_mask`). Heat transfer additionally
    narrows down a prior (hydraulic) result: pass its (nodes_connected, branches_connected) in via
    ``active_node_lookup``/``active_branch_lookup`` so only branches actually reachable under both
    the hydraulic AND the heat-transfer slack definition end up active.

    :param net: the pandapipes net for which to identify the connectivity
    :type net: pandapipes.pandapipesNet
    :param slack_mask: boolean array over node_pit marking which nodes act as slacks
    :type slack_mask: np.array(bool)
    :param active_node_lookup: starting node connectivity to narrow down further; defaults to the
        raw "ACTIVE" node identifier if not given
    :type active_node_lookup: np.array(bool), optional
    :param active_branch_lookup: starting branch connectivity to narrow down further; defaults to
        the raw "ACTIVE" branch identifier if not given
    :type active_branch_lookup: np.array(bool), optional
    :return: (nodes_connected, branches_connected)
    :rtype: tuple(np.array)
    """
    node_pit = net["_pit"]["node"]
    branch_pit = net["_pit"]["branch"]

    if active_node_lookup is None:
        active_node_lookup = node_pit[:, IdxNode.ACTIVE].astype(np.bool_)
    if active_branch_lookup is None:
        active_branch_lookup = branch_pit[:, IdxBranch.ACTIVE].astype(np.bool_)

    nodes_connected = active_node_lookup
    branches_connected = active_branch_lookup
    if get_net_option(net, "check_connectivity"):
        active_nodes, active_branches = nodes_connected, branches_connected
        slack_mask = slack_mask & active_nodes
        while True:
            nodes_connected, branches_connected = perform_connectivity_search(
                net, node_pit, branch_pit, np.where(slack_mask)[0], active_nodes, active_branches
            )
            # components may couple their branches (see Component.couple_connectivity); every
            # round takes something out, so the loop ends
            changed = False
            for comp in net["component_list"]:
                coupled = comp.couple_connectivity(net, nodes_connected, branches_connected)
                if coupled is None:
                    continue
                branches_off, slack_nodes_off = coupled
                if np.any(branches_off & active_branches) or np.any(slack_nodes_off & slack_mask):
                    active_branches = active_branches & ~branches_off
                    slack_mask = slack_mask & ~slack_nodes_off
                    changed = True
            if not changed:
                break

    if np.all(~nodes_connected):
        raise PipeflowNotConverged(" All nodes are set out of service. Probably they are not supplied."
                                   " Therefore, the pipeflow did not converge. "
                                   " Have you forgotten to define a supply component or is it not properly connected?")
    return nodes_connected, branches_connected


def perform_connectivity_search(net, node_pit, branch_pit, slack_nodes, active_node_lookup,
                                active_branch_lookup):
    connect = branch_pit[:, IdxBranch.FLOW_RETURN_CONNECT].astype(bool)
    nodes_connected, branches_connected = _connectivity(
        net, branch_pit, node_pit, active_branch_lookup & ~connect, active_node_lookup,
        slack_nodes
    )
    from_nodes = branch_pit[:, IdxBranch.FROM_NODE].astype(np.int32)
    to_nodes = branch_pit[:, IdxBranch.TO_NODE].astype(np.int32)
    # active_branch_lookup also excludes branches switched off by components (e.g. a
    # heat exchanger whose primary side is unsupplied), not only the ACTIVE column
    active = nodes_connected[from_nodes] & nodes_connected[to_nodes] & active_branch_lookup
    branches_connected[connect & active] = True
    return nodes_connected, branches_connected


def _connectivity(net, branch_pit, node_pit, active_branch_lookup, active_node_lookup, slack_nodes):
    len_nodes = len(node_pit)
    from_nodes = branch_pit[:, IdxBranch.FROM_NODE].astype(np.int32)
    to_nodes = branch_pit[:, IdxBranch.TO_NODE].astype(np.int32)
    directed = branch_pit[:, IdxBranch.DIRECTED].astype(bool)
    nobranch = np.sum(active_branch_lookup)
    nobranch_ud = np.sum(active_branch_lookup & ~directed)
    active_from_nodes = from_nodes[active_branch_lookup]
    active_to_nodes = to_nodes[active_branch_lookup]
    active_from_nodes_ud = from_nodes[active_branch_lookup & ~directed]
    active_to_nodes_ud = to_nodes[active_branch_lookup & ~directed]

    # we create a "virtual" node that is connected to all slack nodes and start the connectivity
    # search at this node
    fn_matrix = np.concatenate([active_from_nodes, active_to_nodes_ud,
                                np.full(len(slack_nodes), len_nodes, dtype=np.int32)])
    tn_matrix = np.concatenate([active_to_nodes, active_from_nodes_ud,
                                slack_nodes])

    adj_matrix = coo_matrix((np.ones(nobranch + nobranch_ud + len(slack_nodes)), (fn_matrix, tn_matrix)),
                            shape=(len_nodes + 1, len_nodes + 1))

    # check which nodes are reachable from the virtual heat slack node
    reachable_nodes = csgraph.breadth_first_order(adj_matrix, len_nodes, True, False)
    # throw out the virtual heat slack node
    reachable_nodes = reachable_nodes[reachable_nodes != len_nodes]

    nodes_connected = np.zeros(len(active_node_lookup), dtype=bool)
    nodes_connected[reachable_nodes] = True

    if not np.all(nodes_connected[active_from_nodes_ud] == nodes_connected[active_to_nodes_ud]):
        raise ValueError(
            "An error occured in the connectivity check. Please contact the pandapipes "
            "development team!")
    branches_connected = active_branch_lookup & nodes_connected[from_nodes]

    oos_nodes = np.where(~nodes_connected & active_node_lookup)[0]
    is_nodes = np.where(nodes_connected & ~active_node_lookup)[0]

    if len(oos_nodes) > 0:
        msg = "\n".join(f"In table {tbl}: {nds}" for tbl, nds in
                        get_table_index_list(net, node_pit, oos_nodes))
        logger.info("Setting the following nodes out of service in connectivity"
                    " check:\n%s", msg)

    if len(is_nodes) > 0:
        node_type_message = "\n".join(f"In table {tbl}: {nds}" for tbl, nds in
                                      get_table_index_list(net, node_pit, is_nodes))
        if get_net_option(net, "quit_on_inconsistency_connectivity"):
            raise UserWarning(
                "The following nodes are connected to in_service branches "
                "although being out of service, which leads to an inconsistency in the connectivity"
                f" check!\n{node_type_message}")
        logger.info("Setting the following nodes back in service in connectivity"
                    " check as they are connected to in_service branches:\n%s",
                    node_type_message)

    return nodes_connected, branches_connected


def get_table_index_list(net, pit_array, pit_indices, pit_type="node"):
    """Auxiliary function to get a list of tables and the table indices that belong to a number of pit indices.

    :param net: pandapipes net for which the list is requested
    :type net: pandapipesNet
    :param pit_array: Internal structure from which to derive the tables and table indices
    :type pit_array: np.array
    :param pit_indices: Indices for which the table name and index list are requested
    :type pit_indices: list, np.array, ....
    :param pit_type: Type of the pit ("node" or "branch")
    :type pit_type: str, default "node"
    :return: List of table names and table indices belonging to the pit indices
    """
    int_pit = pit_array[pit_indices, :]
    tables = np.unique(int_pit[:, IdxNode.TABLE_IDX])
    table_lookup = get_lookup(net, pit_type, "table")
    return [(get_table_name(table_lookup, tbl), list(int_pit[int_pit[:, IdxNode.TABLE_IDX] == tbl,
    IdxNode.ELEMENT_IDX].astype(np.int32)))
            for tbl in tables]


def copy_lookups(net, comp_type, domain, comp_pit, active_pit, comp_pit_old, active_pit_old):
    net["_lookups"][comp_type + "_from_to_active_" + domain] = copy.deepcopy(
        get_lookup(net, "branch", "from_to")
    )
    active_pit[comp_type] = np.copy(comp_pit)
    active_pit_old[comp_type] = np.copy(comp_pit_old)
    net["_lookups"][comp_type + "_index_active_" + domain] = copy.deepcopy(
        get_lookup(net, comp_type, "index")
    )


def reduce_lookups(net, comp_type, domain, comp_pit, active_pit, comp_pit_old, active_pit_old, connected_elements, elm_idx_col):
    active_pit[comp_type] = np.copy(comp_pit[connected_elements, :])
    active_pit_old[comp_type] = np.copy(comp_pit_old[connected_elements, :])
    comp_idx_lookup = get_lookup(net, comp_type, "index")
    ft_lookup = get_lookup(net, comp_type, "from_to")
    index_lookup_reduced = np.cumsum(connected_elements.astype(np.int32))
    net["_lookups"][comp_type + "_index_active_" + domain] = copy.deepcopy(comp_idx_lookup)
    elm_idx_all = comp_pit[:, elm_idx_col].astype(np.int32)
    for tbl, idx_lookup in comp_idx_lookup.items():
        con_elems = connected_elements[ft_lookup[tbl][0]: ft_lookup[tbl][1]]
        elm_idx = elm_idx_all[ft_lookup[tbl][0]: ft_lookup[tbl][1]]
        lu = np.copy(idx_lookup)
        lu[elm_idx[~con_elems]]= -1
        lu[elm_idx[con_elems]] = (index_lookup_reduced[
            ft_lookup[tbl][0]: ft_lookup[tbl][1]
        ][con_elems] - 1).astype(np.int32)
        net["_lookups"][comp_type + "_index_active_" + domain][tbl] = lu

    ft_active, count = dict(), 0
    for _, tbl in sorted(get_lookup(net, comp_type, "table")["n2t"].items()):
        le = np.sum(connected_elements[ft_lookup[tbl][0]: ft_lookup[tbl][1]])
        ft_active[tbl] = (count, count + le)
        count += le
    net["_lookups"][comp_type + "_from_to_active_" + domain] = ft_active


def reduce_component_pits(net, branches_connected, nodes_connected):
    """Reduce each component's internal array to its currently active elements.

    Mirrors the branch/node reduction below so that ``net["_active_pit"]["components"][name]``
    stays row-aligned with ``net["_active_pit"]["branch"/"node"][f:t]`` by construction. Without
    this, :func:`~pandapipes.component_models.component_toolbox.get_component_array` had to
    independently re-derive the same active mask (via a boolean-index copy) on every single call,
    relying on it happening to match the branch/node reduction rather than being guaranteed by it.

    :param net: The pandapipesNet for which the component pits shall be reduced
    :type net: pandapipesNet
    :param branches_connected: boolean mask over the full (unreduced) branch pit
    :type branches_connected: numpy.ndarray
    :param nodes_connected: boolean mask over the full (unreduced) node pit
    :type nodes_connected: numpy.ndarray
    :return: active_components - reduced component arrays, keyed by table name
    :rtype: dict
    """
    branch_ft = get_lookup(net, "branch", "from_to")
    node_ft = get_lookup(net, "node", "from_to")
    active_components = {}
    for name, comp_pit in net["_pit"]["components"].items():
        if name in branch_ft:
            f, t = branch_ft[name]
            mask = branches_connected[f:t]
        elif name in node_ft:
            f, t = node_ft[name]
            mask = nodes_connected[f:t]
        else:
            active_components[name] = np.copy(comp_pit)
            continue
        active_components[name] = np.copy(comp_pit[mask, :])
    return active_components


def reduce_pit(net, domain: PhysDomain = PhysDomain.HYD):
    """Create an internal ("active") pit with all nodes and branches that are actually in_service.

    This is also done for different lookups (e.g. the from_to indices for this pit and the node
    index lookup). A specialty that needs to be considered is that from_nodes and to_nodes change
    to new indices. Requires that the "node_active"/"branch_active" lookups have already been
    populated by identify_active_nodes_branches.

    :param net: The pandapipesNet for which the pit shall be reduced
    :type net: pandapipesNet
    :param domain: the physical domain of the calculation for storing / retrieving the correct
        lookups
    :type domain: PhysDomain, default PhysDomain.HYD
    :return: No output
    """
    active_pit, active_pit_old = dict(), dict()
    nodes_connected = get_lookup(net, "node", "active_" + domain)
    branches_connected = get_lookup(net, "branch", "active_" + domain)

    for (comp_type, connected_elms, idx_col) in [
        ("branch", branches_connected, IdxBranch.ELEMENT_IDX),
        ("node", nodes_connected, IdxNode.ELEMENT_IDX)
    ]:
        comp_pit = net["_pit"][comp_type]
        comp_pit_old = net["_old_pit"][comp_type]
        if np.all(connected_elms):
            copy_lookups(net, comp_type, domain, comp_pit, active_pit, comp_pit_old, active_pit_old)
        else:
            reduce_lookups(
                net, comp_type, domain, comp_pit, active_pit, comp_pit_old, active_pit_old,
                connected_elms, idx_col
            )

    active_pit["components"] = reduce_component_pits(net, branches_connected, nodes_connected)

    if not np.all(nodes_connected):
        reduced_node_lookup = np.cumsum(nodes_connected) - 1
        active_pit["branch"][:, IdxBranch.FROM_NODE] = reduced_node_lookup[
            net["_pit"]["branch"][branches_connected, IdxBranch.FROM_NODE].astype(np.int32)]
        active_pit["branch"][:, IdxBranch.TO_NODE] = reduced_node_lookup[
            net["_pit"]["branch"][branches_connected, IdxBranch.TO_NODE].astype(np.int32)]

    net["_active_pit"] = active_pit
    net["_active_old_pit"] = active_pit_old


def branches_not_zero_flow(branch_pit):
    """Simple function to identify branches with flow based on the calculated velocity.

    :param branch_pit: The pandapipes internal table of the network (including hydraulics results)
    :type branch_pit: np.array
    :return: branches_connected_flow - lookup array if branch is connected wrt. flow
    :rtype: np.array
    """
    return (~np.isnan(branch_pit[:, IdxBranch.MDOTINIT])
            & ~np.isclose(branch_pit[:, IdxBranch.MDOTINIT], 0, rtol=1e-10, atol=1e-10))


def compute_infeed_nodes(branch_pit, node_pit):
    """Mark nodes that feed into the network (source nodes) in node_pit[:, INFEED].

    A node is considered an infeed if it appears as a from-node of a branch with
    active flow but never as a to-node of any such branch. Must be called with the
    global branch_pit (not a per-component slice) so that cross-component topology
    is taken into account.
    """
    branches_flow = branches_not_zero_flow(branch_pit)
    from_nodes = get_from_nodes_corrected(branch_pit)
    to_nodes = get_to_nodes_corrected(branch_pit)
    infeed = np.setdiff1d(from_nodes[branches_flow], to_nodes[branches_flow])
    node_pit[infeed, IdxNode.INFEED] = True


def check_infeed_number(node_pit):
    slack_nodes = node_pit[:, IdxNode.NODE_TYPE_T] == IdxNode.T
    if len(node_pit) == np.sum(slack_nodes):
        node_pit[slack_nodes, IdxNode.INFEED] = True
    infeed_nodes = node_pit[:, IdxNode.INFEED]
    if np.sum(infeed_nodes) != np.sum(slack_nodes):
        return False
    return True


class PipeflowNotConverged(ppException):
    """Exception being raised in case pipeflow did not converge."""

    pass
