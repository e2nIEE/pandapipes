Change Log
=============
[0.x.x] - 20xx-xx-xx
-------------------------------
- [ADDED] ``SimMode`` and ``PhysDomain`` enums to distinguish simulation modes from physical domains (#738)
- [CHANGED] pipeflow option ``mode`` is stored internally as ``sim_mode`` (a ``SimMode`` member); the public ``mode`` keyword is still accepted and converted for backward compatibility (#738)
- [CHANGED] ``register_equations`` last argument renamed from ``mode`` to ``domain`` (``PhysDomain``), and ``extract_results`` receives ``sim_mode`` (``SimMode``) (#738)
- [ADDED] ``RegimeAwareFrictionModel`` which dispatches each Reynolds number to one of three regimes: laminar (``Laminar``, ``64 / Re``), transitional (``hermite_log`` by default, ``smoothstep`` as alternative) and turbulent (``Colebrook`` by default). All models and the thresholds (``re_lam=2000``, ``re_turb=4000``) are configurable (#877)
- [ADDED] ``Laminar`` friction factor model, the transition strategies ``hermite_log`` and ``smoothstep``, and the public ``TransitionStrategy`` protocol for custom strategies (#877)
- [FIXED] ``fuse_junctions``, ``drop_junctions``, ``drop_elements_at_junctions`` and ``select_subnet`` mistook the pipe index of valves connected to pipes (``et="pi"``) for a junction index, so that these valves were connected to another pipe, dropped or missing in the subnet
- [FIXED] ``drop_pipes`` also drops the valves connected to the pipes (``et="pi"``)

[0.19.0] - 20xx-xx-xx
-------------------------------
- [ADDED] ``WorstPointPressureDropController`` for district heating networks. It keeps the pressure difference at the worst point (heat consumer with the lowest pressure difference) at a target value by adapting the circulation pump pressures, incl. tutorial ``WorstPointPressureDropController.ipynb`` (#711)
- [ADDED] branch components can connect more than two junctions via the new ``BranchComponent.from_to_node_col_tuples`` (one (from, to) column pair per edge). Graph creation, generic geodata, ``element_junction_tuples``, reindexing and subnet selection consider all pairs. Components implement either ``from_to_node_cols`` or ``from_to_node_col_tuples``, the other one is derived (#893)
- [ADDED] hook ``Component.couple_connectivity`` for components whose branches depend on each other: after each connectivity search a component can switch off further branches and slack nodes, the search is repeated until nothing changes (#893)
- [ADDED] warning if the water temperature exceeds the boiling point at a junction, incl. ``water_saturation_temperature_k`` (IAPWS-IF97) in ``properties_toolbox`` (#882)
- [ADDED] ``Fluid.get_normal_compressibility`` and ``FluidPropertyLinear(..., is_k_factor=False)`` to distinguish compressibility factors from K-factors (#880)
- [CHANGED] renamed the branch pit column ``IdxBranch.ALPHA`` to ``IdxBranch.U`` (overall heat transfer coefficient); code accessing ``IdxBranch.ALPHA`` has to be adapted (#720)
- [CHANGED] completed renaming of ``alpha_w_per_m2k`` to ``u_w_per_m2k`` in the stored example and test networks, the STANET converter and the documentation (#720)
- [CHANGED] documented that the gas heat capacities (methane, air, hydrogen) are isobaric values at 1 bar absolute and independent of pressure (#892)
- [CHANGED] clarified the pressure units of the junction parameters and results in the documentation (#879)
- [FIXED] the real gas density ignored the compressibility at normal conditions (Z_n). Densities, pressure drops and norm factors of gas networks change slightly (e.g. approx. 0.2 % in density for H-gas); STANET gas fluids, whose compressibility already is a K-factor, are unaffected (#880)
- [FIXED] flow-return connections were considered active if their ``ACTIVE`` flag was set, even if a component had switched the branch off; the connectivity search now uses the active branch lookup (#893)
- [FIXED] scaling of the flow control symbol in plots (#881)
- [FIXED] in-service tests did not detect a wrongly set convergence flag after failed runs (#884)

[0.18.0] - 2026-11-16
-------------------------------
- [CHANGED] `FrictionFactorModel` now exposes `compute_lambda_and_dlambda_dre(k_over_D, re)` instead of `compute_lambda_and_dlambda_dm(k_over_D, re, m)`
- [CHANGED] ``use_numba`` test parametrization ids are now ``[numba]``/``[numpy]`` instead of ``[True]``/``[False]``
- [ADDED] ``--only=numba|numpy`` CLI option to run only one branch of the ``use_numba`` test parametrization
- [FIXED] velocities close to zero caused singular error. Fixed by introducing correct derivative.

[0.17.0] - 2026-11-13
-------------------------------
- [CHANGED] branches without internals no longer get an implicit dummy diameter of 100 mm. Components that have neither a length nor a loss coefficient (pump, flow control) are frictionless by construction and use the new `calculate_derivatives_hydraulic_frictionless` instead of the full Darcy-Weisbach derivatives; every component for which the diameter does matter now writes `D`/`DO` itself
- [CHANGED] Friction model selection is now object‑based. Passing a string name (e.g. "colebrook") is still supported for backward compatibility.
- [ADDED] FrictionFactorModel protocol. Users can now implement their own friction factor models and pass them to the pipeflow.
- [ADDED] `inner_diameter_mm` for pressure controls as reference area of their `loss_coefficient`, incl. convert_format fallback to 100 mm
- [ADDED] STANET converter imports the controller diameter `DM` next to `ZETA`
- [ADDED] diagnostic framework tests
- [ADDED] diagnostic value checks for `press_control`, covering the controlled junction and pressure as well as the new `inner_diameter_mm` and `loss_coefficient`
- [ADDED] `calc_moody`, returning the Reynolds number, the friction factor and its mass flow derivative in one call - the three values a Moody chart ties together, which are only meaningful at the same operating point. It replaces the removed `calc_lambda`/`calc_der_lambda` pair for callers outside the solver.
- [FIXED] diagnostic `InvalidValuesCheck` now reports infinite values alongside nan. `inf` passes every ">0"/">=0" restriction, so it used to slip through the check for all elements
- [FIXED] validating dt before initializing the time-series calculation and raising a clear ValueError when it is missing
- [FIXED] Check whether ConstControl element indices exist before starting a time series. A missing index now produces a clear ValueError instead of an unrelated error during pipeflow.

[0.16.0] - 2026-10-16
-------------------------------
- [FIXED] considering pump derivatives
- [ADDED] architecture restructuring to enable a flexible creation of the jacobian matrix
- [ADDED] heat-power-coupling controller

[0.15.0] - 2026-09-29
-------------------------------
- [FIXED] `create_nxgraph` no longer adds a "pi" valve's referenced pipe index as a bogus junction node
- [FIXED] unsafe json deserialisation solved
- [FIXED] documentation clean-up due to api changes
- [FIXED] considering "pi" valve correctly when calling reindex_elements
- [ADDED] additional tutorials for diagnostic and transient simulation
- [ADDED] prevent rerun if required

[0.14.0] - 2026-05-26
-------------------------------
- [FIXED] fixed internal active node lookup in pipeflow
- [FIXED] temperature TEXT of all components set to ambient temperature
- [FIXED] incorrect enthalpy calculation
- [FIXED] circ pumps not of type 'pt' or 't' no longer override TOUTINIT
- [FIXED] compatibility fixes for pandas 2.2.*
- [FIXED] fixed incorrect tolerance assignment for pressure and mass flow
- [FIXED] prevented propagation of NaNs within pipeflow
- [FIXED] index error in press controller
- [CHANGED] updated corporate design
- [CHANGED] replaced `diameter_m` with `inner_diameter_mm`
- [CHANGED] switched diameter unit from m to mm
- [CHANGED] moved `k_mm` to standard types
- [ADDED] added `outer_diameter_mm` parameter
- [ADDED] added previous PIT storage for transient simulations
- [ADDED] added rerun logic for single retry if pipeflow did not converge or results are invalid
- [ADDED] standard types now include u-value, configurable per unit length or area
- [ADDED] added function to retrieve absolute friction losses along a pipe
- [ADDED] connectivity check now distinguishes between directed and undirected components
- [ADDED] added support for multiple pressure control modes in STANET converter
- [ADDED] added sector information to pandapipes networks
- [ADDED] standard types can now be differentiated by sector
- [ADDED] added component filtering by sector
- [ADDED] added placeholder if connectivity re-check is required
- [ADDED] added Isoplus standard types for heat networks

[0.13.0] - 2026-01-16
-------------------------------
- [ADDED] enabling connection of valves directly to pipes besides connection between two junctions
- [ADDED] tutorial for combining DHNx package and pandapipes
- [ADDED] tutorial for output writer for timeseries simulations
- [ADDED] new and updated district heating example networks
- [ADDED] thermal numba calculation
- [CHANGED] Improve readability of setting pipeflow options
- [CHANGED] reindex functions to be more general
- [CHANGED] Colebrook-White friction model now uses scipy.optimize.newton for solving the equation
- [CHANGED] Fluid properties compressibility and viscosity can now process pressure and temperature as inputs, if given the "allow_2d" attribute
- [CHANGED] Temperature change along pipes now based on exponential function and does not use qext_w anymore
- [CHANGED] pandapower dependency tag to a strict version
- [FIXED] Default compressibility model in STANET converter now set to "linear" to avoid Exceptions
- [FIXED] pipeflow error
- [FIXED] errors in combination of controller and transient heat calculation
- [REMOVED] branch_wzerolength_models.py
- [REMOVED] python 3.9 support

[0.12.0] - 2025-06-27
-------------------------------
- [ADDED] transient heat transfer timeseries simulation
- [ADDED] pressure_control_trace in simple_plotly
- [ADDED] explicit call of Sphinx-Config file
- [ADDED] possibility for heat consumer to be considered in nxgraph
- [CHANGED] loading of JSON files with unknown objects as simple dicts is possible now
- [CHANGED] GitHub Actions test workflow to speed up execution time
- [CHANGED] removed duplicated code from calculate_darivates_thermal
- [CHANGED] variable names "VLRLCONNECT" to "FLOW_RETURN_CONNECT"
- [CHANGED] heat_consumer improved stability
- [CHANGED] e2n renaming in documentation
- [CHANGED] Correct controller documentation
- [CHANGED] avoid bool(in_service) for bulk create functions
- [CHANGED] buildup igraph
- [CHANGED] default output writer to log only existing components to avoid errors
- [FIXED] docs_check test pipeline
- [FIXED] a bug in bidirectional calculation for timeseries calculations for timesteps with qext_w=0
- [FIXED] imports and dependencies from pandapower
- [FIXED] correction of how to handle input temperature at circ pumps

[0.11.0] - 2024-11-07
-------------------------------
- [ADDED] heat_consumer plotting
- [ADDED] variable "u_w_per_m2k" to std_type pipe
- [ADDED] standard district heating pipe types
- [ADDED] support for Python 3.12
- [ADDED] t_outlet_k to result tables of branch components
- [ADDED] relying tests, to check the ability to work with pandapower develop
- [ADDED] bidirectional calculation mode for heat calculations
- [CHANGED] heat_consumer to enable temperature control
- [CHANGED] switched from setup.py to pyproject.toml
- [CHANGED] variable "alpha_w_per_m2k" to "u_w_per_m2k"
- [CHANGED] option "all" for pipeflow heat calculations to "sequential", the new option is "bidirectional"
- [CHANGED] volume flow in result tables instead of normalized volume flow for non gas fluids
- [CHANGED] introduction of slack mass flow into nodes as solved variable
- [CHANGED] circulation pumps are now branches and thus cannot generate or consume mass
- [FIXED] Pressure plot not working for circ pump
- [FIXED] volume flow rate for incompressible fluids based on real density, thus in this case results are renamed from "vdot_norm_m3_per_s" to "vdot_m3_per_s"
- [FIXED] some imports from pandapower
- [FIXED] NAN to nan because of numpy changes
- [FIXED] if velocity in a branch is negative to get corrected nodes from the branch pit
- [FIXED] plot pressure profile not working for circulation pump sources
- [FIXED] Infeed switches are considered correctly
- [FIXED] Heat consumers with qext_w = 0 and temperature control ignore temperature set points
- [FIXED] alpha also applied to mdot
- [REMOVED] support for Python 3.8 due to EOL



[0.10.0] - 2024-04-09
-------------------------------

- [ADDED] function for plotting pressure profile
- [ADDED] function for calculating distance to junctions
- [ADDED] topology function for returning unsupplied junctions
- [ADDED] topology function for returning elements on path
- [ADDED] function for getting all branch-component table names
- [ADDED] function for getting all branch-component models
- [ADDED] component 'heat_consumer' that combines the two components heat_exchanger and flow_control
- [CHANGED] moving generalizing pit entries up from specific components to the abstract class
- [CHANGED] 'JAC_DERIV_DT1' to 'JAC_DERIV_DTOUT'
- [CHANGED] solving for minit instead of vinit
- [CHANGED] distinct max. iteration settings for hydraulic and thermal calculation
- [CHANGED] default tolerances from 1e-4 to 1e-5
- [FIXED] results of old grid are wrong, pipeflow needs to be conducted again
- [FIXED] taking norm density instead of real density in Darcy-Weisbach equation
- [FIXED] in circulation pumps only junctions in-service are considered

[0.9.0] - 2023-12-22
-------------------------------

- [ADDED] multiple creation of heat exchanger
- [ADDED] support Python 3.11 (now included in test pipeline)
- [ADDED] after the connectivity check, intercept the pipeflow if no more nodes are in-service (heat and hydraulic)
- [ADDED] adding biomethane (pure and treated) as additonal fluid
- [ADDED] result tables can be assembled modularly
- [CHANGED] dropped support for Python 3.7 (no longer included in test pipeline)
- [CHANGED] connectivity check now separated by hydraulics and heat_transfer calculation, so that also results can differ in some rows (NaN or not)
- [CHANGED] dynamic creation of lookups for getting pit as pandas tables
- [CHANGED] components can have their own internal arrays for specific calculations (e.g. for compressor pressure ratio), so that the pit does not need to include such component specific entries
- [CHANGED] .readthedocs.yml due to deprecation
- [CHANGED] changing from setuptools flat-layout into src-layout
- [CHANGED] calculate thermal derivative globally, adaptions before/after can be done component-wise
- [CHANGED] moving 'PipeflowNotConverged' error from pipeflow to pipeflow_setup
- [CHANGED] moving 'result_extraction' under pf folder
- [FIXED] in STANET converter: bug fix for heat exchanger creation and external temperatures of pipes added
- [FIXED] build igraph considers all components
- [FIXED] creating nxgraph and considering pressure circulation pumps correctly
- [FIXED] error in tutorial 'circular flow in a district heating grid'
- [FIXED] caused error during 'pip install pandapipes'
- [REMOVED] broken travis badge removed from readme
- [REMOVED] branch TINIT removed as it is not a solution variable, temperature determined on the fly
- [REMOVED] 'converged' setting from options

[0.8.5] - 2023-06-19
-------------------------------
- [FIXED] consider ambient pressure in calculation of compression power for pumps/compressors
- [FIXED] np.bool error in pipeflow calculation due to deprecation of np.bool
- [FIXED] use igraph package instead of python-igraph (has been renamed)
- [ADDED] gas specific calculation of heat capacity ration kappa = cp/cv (for pumps/compressors)
- [REMOVED] Python 3.7 removed from test pipeline due to inconsistencies with pandapower

[0.8.4] - 2023-02-02
-------------------------------
- [FIXED] added flow control to nxgraph
- [FIXED] in case of multiple pumps, there was a bug when calculating pressure
- [FIXED] if all pumps are out of service, the pipeflow did not converge
- [FIXED] remove unnecessary checkout in release.yml and tutorial tests

[0.8.3] - 2023-01-09
-------------------------------
- [FIXED] inconsistency between testpypi and pypi

[0.8.2] - 2023-01-08
-------------------------------
- [FIXED] failing tutorial tests on pypi

[0.8.1] - 2023-01-08
-------------------------------
- [ADDED] shapely as additional requirement (due to the stanet2pandapipes converter)
- [ADDED] missing components in collection docu were added
- [FIXED] undetected failing tests fixed

[0.8.0] - 2023-01-05
-------------------------------
- [ADDED] new component `flow controller`: a branch component that controls the flow through itself. The flow controller component is able to keep its mass flow fixed. It adapts the pressure drop between two junctions to reflect the desired flow situation.
- [ADDED] new component `mass_storage` and tutorial how to use it
- [ADDED] a stanet converter has been added incl. a stanet converter documentation
- [ADDED] in the course of the stanet converter release a component called valve-pipe was introduced. It is a combination of a valve and a pipe
- [ADDED] automated release process
- [ADDED] documentation added for circulation pumps of any kind, compressors, flow controller, pressure controller and mass storage
- [ADDED] adding property based on the sutherland model as additional FluidProperty
- [ADDED] besides regression models it is also possible to use interpolation models in case of StdTypes
- [ADDED] enable bulk creation of flow controls and ext grids
- [ADDED] toolbox function to extract the _pit (pandapipes internal tables) structure for nodes and branches as pandas tables with meaningful names for the stored columns as given in the node_idx and branch_idx files
- [ADDED] new global variable `__format_version__` that shall only be increased in case of API changes (i.e. if the convert_format function for JSON I/O must be called)
- [ADDED] documentation check which is able to throw errors in case of warnings
- [ADDED] example networks including new component types for the convert_format test
- [CHANGED] circ pump is now a branch component
- [CHANGED] default roughness parameter `k_mm` for pipes is now 0.2 mm instead of 1 mm (all create_pipe... functions)
- [CHANGED] instead of from and to junction, in case of circulation pumps it is called return and flow junction from now on
- [CHANGED] suffix 'flow' added to input variable p, t an mass in case of circulation pumps
- [CHANGED] ctrl/ts_variables dict in multinet gets an intermediate level 'nets', so that the structure is similar to Multinet ADict
- [CHANGED] order of the pump entries was adapted (v, p, degree)
- [CHANGED] by default p and t are set to None in case of ext grids. Based on the type selected, p and t must be adapted accordingly. If set to 'auto', based on the given p and t values, the type is set
- [CHANGED] 'auto' can also be set for type in case of circulation pumps. The behavior is the same as in case of ext grids
- [CHANGED] authors list adapted
- [CHANGED] as of now, not one but two example nets (water and gas) will be created for the convert_format test (ensure backward compatibility when loading nets from jsons)
- [FIXED] the references to pipeflow procedures have changed. Caused problems in the documentation
- [FIXED] removed unused import of 'progress_bar' from pandapower which caused import problems

[0.7.0] - 2022-08-02
-------------------------------
- [ADDED] automated test with Python 3.10 added to GitHub Actions CI (now Python 3.7 - 3.10)
- [ADDED] function to test tutorials / jupyter notebooks for raised errors
- [ADDED] add tests for tutorials to GitHub Actions
- [ADDED] some internal functions of the hydraulic calculation are also implemented with numba's Just-in-time compilation mode for speed-up (switch on/off with the use_numba flag)
- [ADDED] function for subnet selection
- [ADDED] functions for standard type changes
- [ADDED] added \__eq__ method for JSONSerializableClass using deepdiff library in pandapower. Required adjustments in property comparison test.
- [CHANGED] timeseries progress bar now shown with tqdm as in pandapower
- [CHANGED] some restructuring (the pf package now contains different modules for pipeflow internals)
- [CHANGED] for hydraulic calculation, the derivatives and some result extraction functions were made global (previously in component models). Components can influence the calculation beforehand/afterwards (e.g. for pressure lift) in pre-/ post derivative calculation functions.
- [CHANGED] standard types now under net.std_types instead of net.std_type
- [CHANGED] renaming extract_results to init_results in component_models
- [CHANGED] standard types are created, not added anymore
- [FIXED] bugfix to resolve problems with numpy indexing (especially with numpy.repeat) in some component models
- [FIXED] HHV/LHV for H2 corrected
- [FIXED] only considering external grids, which are in service
- [FIXED] preventing unexpected behavior of pressure control component or displaying logger warnings
- [FIXED] usage of tqdm for progress bar print
- [FIXED] individual run function can be passed in run_timeseries now (test added)
- [FIXED] converged flag set equals to False at the beginning of each pipeflow

[0.6.0] - 2022-02-07
-------------------------------
- [ADDED] Adding `pressure controller` as new component
- [ADDED] Adding `compressor` as new component
- [ADDED] Compressing power of a pump component are returned as result
- [ADDED] Adding polynomial fluids
- [CHANGED] Removing irrelevant results in branch models with zero length (mean velocity, lambda, reynolds)
- [FIXED] Only ext grids in service are considered
- [FIXED] Converting format of the nets in a multinet correctly
- [FIXED] Changes in pandas are considered
- [FIXED] Bug with multinet controller in run_control
- [FIXED] Bugfix in pandapower changed function cleanup in run_timeseries

[0.5.0] - 2021-07-29
-------------------------------
- [ADDED] Enabling encryption of pandapipes networks
- [CHANGED] Removing p_scale from default net options
- [FIXED] Input of get_compressibility in fluids.py is pressure, not temperature

[0.4.0] - 2021-03-09
-------------------------------
- [ADDED] Six new tutorials.
- [ADDED] Adding flag in run_control if controller convergence should be checked in each level or just at the end.
- [ADDED] Adding variables to change collection colors more specifically.
- [ADDED] Added flag in fluid for constant fluid properties if warning is displayed or not in case of several input variables.
- [ADDED] Added function in graph_searches.py to determine junction distances.
- [CHANGED] Deleted one tutorial for heating networks. Another one was updated.
- [CHANGED] Deleted tutorial sections from the documentation. These should be available only via the corresponding homepage.
- [CHANGED] compressibility and der_compr for hydrogen is now for 273.15 K (instead of 293.15 K before).
- [CHANGED] Small updates in the pandapipes documentation.
- [CHANGED] Adding a maximum number of iterations when using colebrook friction model.
- [CHANGED] In fluids changed function name get_property into get_at_value.
- [CHANGED] In std_type renaming attribute type into component.
- [FIXED] Bugfix in controller what to do by default in case on net divergence.

[0.3.0] - 2021-01-08
-------------------------------
- [ADDED] added bulk create functions for junctions, sinks, sources, pipes (from std_type and parameters) and valves (clean control)
- [ADDED] automated Testing for Python 3.8
- [ADDED] github action tests added
- [ADDED] LHV and HHV properties for fuel gases
- [ADDED] multinet functionality to couple a pandapower and pandapipes network
- [ADDED] example gas distribution grid with houses and geodata
- [ADDED] compressibility values for hydrogen
- [ADDED] create graph added to topology
- [CHANGED] bypassing for pumps, pressure lift = 0 for negative and very high volume flows
- [CHANGED] pressure lift in pumps now based on p_from (inlet-volume flow)
- [CHANGED] logger level for pipeflow messages is now "debug" instead of "info"
- [CHANGED] usage of generic functions in the create module which are mostly based on pandapower
- [CHANGED] renaming component_models.py into base_component.py
- [CHANGED] removing extract_results from pipe, heat_exchanger and valve up to the abstract file branch_models.py
- [CHANGED] adding initial_run to net.controller and removing initial_run and recycle from all controllers
- [CHANGED] updating run_control and run_timeseries in order to minimize duplicated code between pandapower and pandapipes
- [CHANGED] update of generic geodata creation in plotting
- [CHANGED] addding initial pressure and volume values as well as its chosen regression polynomial degree to each pump
- [FIXED] all tests pass with pandas > 1.x
- [FIXED] bug fix for ext_grid result extraction in case of unordered connected junctions
- [FIXED] problem of not converging pipeflow solved if there are no branches

[0.2.0] - 2020-09-03
-------------------------------
- [ADDED] added the pipeflow option "reuse_internal_data" which allows to reuse the system matrix from one pipeflow to the next in combination with "only_update_hydraulic_matrix" - useful for timeseries calculations
- [ADDED] hydrogen properties
- [ADDED] Swamee-Jain friction model
- [ADDED] test networks (water) for Swamee-Jain friction model
- [ADDED] further explanation in the documentation, e.g. on heating networks and time series / controller
- [ADDED] heating network and time series tutorials
- [ADDED] enable net loading built in different pandapipes versions
- [ADDED] carry over new artificial coordinate functions from pandapower
- [ADDED] functionality to create_networkx graph for pandapipes networks
- [ADDED] tests for connected components searches in pandapipes networks
- [CHANGED] property files for bi-atomic gases
- [CHANGED] make ppipe_hook serializable and inherit from pp_hook by using decorators
- [CHANGED] changed column "controller" in controller table to "object"
- [CHANGED] changes in run_control/run_time_series for better pandapower code reusability like using initial_run variable instead of initial_pipeflow
- [CHANGED] names of parameters for regression function in pump
- [CHANGED] pressure lift for pumps is now always >= 0
- [CHANGED] on reverse flow, the pressure lift for pumps is 0
- [CHANGED] add_fluid_to_net is now a private function (usually the wrapper create_fluid_from_lib should be used)
- [FIXED] direction of pump in the water test network 'versatility' for OpenModelica
- [FIXED] accurate calculation of v in get_internal_results for pipes
- [FIXED] enable loading of nets containing controller

[0.1.2] - 2020-06-05
-------------------------------
- [ADDED] allow pipeflow for empty net (with no results)
- [ADDED] tests for plotting
- [ADDED] new toolbox functions and tests
- [ADDED] get... methods for fluids
- [ADDED] tutorial, documentation and tests for heat networks
- [CHANGED] default column for controllers changed from controller to object
- [CHANGED] deepcopy (now in ADict) and repr of pandapipes net + fluid
- [CHANGED] improved plotting: respect in_service
- [CHANGED] for fluids, comp, molar_mass and der_comp are now read from .txt-files and are no longer hardcoded
- [CHANGED] pandapipes.toolbox renamed to pandapipes.internals_toolbox
- [FIXED] np.isclose comparison instead of 'p_from != p_to' in pipe_component to allow for computational inaccuracy

[0.1.1] - 2020-04-03
-------------------------------
- [ADDED] badges for pypi and versions
- [CHANGED] result table initialization now in most cases only contains one DF creation call #42
- [CHANGED] from pandapower tempdir to pytest tmp_path in test
- [CHANGED] default orientation of sink and source collections to avoid overlapping
- [FIXED] missing images and typos in documentation

[0.1.0] - 2020-03-18
-------------------------------
- first release of pandapipes
