# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import os

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from pandapipes import pp_dir
from pandapower.io_utils import JSONSerializableClass
from pandapipes.constants import NORMAL_PRESSURE, NORMAL_TEMPERATURE

try:
    import pandaplan.core.pplog as logging
except ImportError:
    import logging

logger = logging.getLogger(__name__)

_LIQUIDS = ["water"]
_GASES = ["air", "lgas", "hgas", "hydrogen", "methane", "biomethane_pure", "biomethane_treated"]


class Fluid(JSONSerializableClass):
    """Fluid used within a pandapipes network, storing its properties."""

    def __init__(self, name, fluid_type, **kwargs):
        """Initialize the fluid with a name, type and properties.

        :param name:
        :type name:
        :param fluid_type:
        :type fluid_type:
        :param kwargs:
        :type kwargs:
        """
        super(Fluid, self).__init__()
        self.name = name
        if not isinstance(fluid_type, str) or fluid_type.lower() not in ["gas", "liquid"]:
            logger.warning("The fluid %s has the fluid type %s which might cause problems in the "
                           "pipeflow calculation, as it expects either 'gas' or 'liquid'."
                           % (name, fluid_type))
        self.fluid_type = fluid_type.lower()
        self.is_gas = self.fluid_type == "gas"
        self.all_properties = kwargs
        for prop_name, prop in self.all_properties.items():
            if not isinstance(prop, FluidProperty):
                logger.warning("The property %s was not defined as a fluid property. This might "
                               "cause problems when trying to ask for values." % prop_name)

    def __repr__(self):
        """Definition of fluid representation in the console.

        :return: representation of fluid in the console
        :rtype: str
        """
        r = "Fluid %s (%s) with properties:" % (self.name, self.fluid_type)
        for key in self.all_properties.keys():
            r += "\n   - %s (%s)" % (key, self.all_properties[key].__class__.__name__[13:])
        return r

    def add_property(self, property_name, prop, overwrite=True, warn_on_duplicates=True):
        """Add a new property.

        :param property_name: Name of the new property
        :type property_name: str
        :param prop: Values for the property, for example a curve or just a constant value
        :type prop: pandapipes.FluidProperty
        :param overwrite: True if existing property with the same name shall be overwritten
        :type overwrite: bool
        :param warn_on_duplicates: True, if a warning of properties with the same name should be
                                    returned
        :type warn_on_duplicates: bool

        :Example:
            >>> fluid.add_property('water_density', pandapipes.FluidPropertyConstant(998.2061),\
                                   overwrite=True, warn_on_duplicates=False)
        """
        if property_name in self.all_properties:
            if warn_on_duplicates:
                ow_string = "It will be overwritten." if overwrite else "It will not be replaced."
                logger.warning("The property %s already exists. %s" % (property_name, ow_string))
            if not overwrite:
                return
        self.all_properties[property_name] = prop

    def get_property(self, property_name, *at_values):
        """Return the value of the requested property.

        :param property_name: Name of the searched property
        :type property_name: str
        :param at_values: Value for which the property should be returned
        :type at_values:
        :return: Returns property at the certain value
        :rtype: float, array
        """
        if property_name not in self.all_properties:
            raise UserWarning("The property %s was not defined for the fluid %s"
                              % (property_name, self.name))
        return self.all_properties[property_name].get_at_value(*at_values)

    def get_density(self, temperature):
        """Return the density at a certain temperature.

        :param temperature: Temperature at which the density is queried
        :type temperature: float
        :return: Density at the required temperature
        """
        return self.get_property("density", temperature)

    def get_viscosity(self, temperature, p_bar=None):
        """Return the viscosity at a certain temperature.

        :param temperature: Temperature at which the viscosity is queried
        :type temperature: float or array of floats
        :param p_bar: Pressure at which the viscosity is queried
        :type p_bar: float or array of floats
        :return: Viscosity at the required temperature
        """
        visc_prop = self.all_properties.get("viscosity")
        if visc_prop is None:
            raise UserWarning("The viscosity property was not defined for the fluid %s"
                              % self.name)
        args = [temperature]
        if p_bar is not None and getattr(visc_prop, "allow_2d", False):
            args.append(p_bar)
        return visc_prop.get_at_value(*args)

    def get_heat_capacity(self, temperature):
        """Return the specific heat capacity at the given temperature.

        For gases in the fluid library, the value depends only on temperature,
        independently of the operating pressure. The tables for methane, air
        and hydrogen approximate the isobaric values at 1 bar absolute.

        :param temperature: Temperature in K
        :type temperature: float
        :return: Specific heat capacity in J/(kg K)
        """
        return self.get_property("heat_capacity", temperature)

    def get_molar_mass(self):
        """Return the molar mass.

        :return: molar mass
        """
        return self.get_property("molar_mass")

    def get_compressibility(self, p_bar, t_k=None):
        """Return the compressibility at a certain pressure.

        :param p_bar: pressure at which the compressibility is queried
        :type p_bar: float or array of floats
        :param t_k: temperature at which the compressibility is queried (optional)
        :type t_k: float or array of floats or None
        :return: compressibility at the required pressure
        """
        comp_prop = self.all_properties.get("compressibility")
        if comp_prop is None:
            raise UserWarning("The compressibility property was not defined for the fluid %s"
                              % self.name)
        args = [p_bar]
        if t_k is not None and getattr(comp_prop, "allow_2d", False):
            args.append(t_k)
        return comp_prop.get_at_value(*args)

    def get_normal_compressibility(self):
        """Return the divisor for converting compressibility to a K-factor."""
        compressibility = self.all_properties.get("compressibility")
        if isinstance(compressibility, FluidPropertyLinear):
            # Older imported networks identify the STANET fluid by name.
            legacy_stanet = self.name == "STANET_fluid" and self.is_gas
            if getattr(compressibility, "is_k_factor", legacy_stanet):
                return 1.0
        return self.get_compressibility(NORMAL_PRESSURE, NORMAL_TEMPERATURE)

    def get_der_compressibility(self):
        """Return the derivative of the compressibility with respect to pressure.

        :return: derivative of the compressibility
        """
        return self.get_property("der_compressibility")


class FluidProperty(JSONSerializableClass):
    """Base class for fluid properties."""

    def __init__(self):
        """Initialize the fluid property."""
        super().__init__()

    def get_at_value(self, *args):
        """Return the property value at the given argument(s).

        :param args:
        :type args:
        :return:
        :rtype: float, np.array
        """
        raise NotImplementedError("Please implement a proper fluid property!")

    def get_at_integral_value(self, *args):
        """Return the property's integral value between the given argument(s).

        :param args:
        :type args:
        :return:
        :rtype:
        """
        raise NotImplementedError("Please implement a proper fluid property!")


class FluidPropertyInterExtra(FluidProperty):
    """Creates Property with interpolated or extrapolated values."""

    json_excludes = JSONSerializableClass.json_excludes + ["prop_getter"]
    prop_getter_entries = {"x": "x", "y": "y", "_fill_value_orig": "fill_value"}

    def __init__(self, x_values, y_values, method="interpolate_extrapolate"):
        """Initialize the interpolated or extrapolated fluid property.

        :param x_values:
        :type x_values:
        :param y_values:
        :type y_values:
        :param method:
        :type method:
        """
        super(FluidPropertyInterExtra, self).__init__()
        if method.lower() == "interpolate_extrapolate":
            self.prop_getter = interp1d(x_values, y_values, fill_value="extrapolate")
        else:
            self.prop_getter = interp1d(x_values, y_values)

    def get_at_value(self, arg):
        """Return the interpolated or extrapolated y-value(s) for the given x-value(s).

        :param arg: Name of the property and one or more values (x-values) for which the y-values \
            of the property are to be displayed
        :type arg: str, float or array
        :return: y-value/s
        :rtype: float, array
        """
        return self.prop_getter(arg)

    def get_at_integral_value(self, upper_limit_arg, lower_limit_arg):
        """Return the integral of the property between the given limits.

        :param upper_limit_arg: one or more values of upper limit values for which the function \
            of the property should calculate the integral for
        :type upper_limit_arg: float or list-like objects
        :param lower_limit_arg: one or more values of lower limit values for which the function \
            of the property should calculate the integral for
        :type lower_limit_arg: float or list-like objects
        :return: integral between the limits
        :rtype: float, array

        :Example:
            >>> comp_fact = get_fluid(net).all_properties["heat_capacity"].get_at_integral_value(\
                    t_upper_k, t_lower_k)
        """
        return self._antiderivative(upper_limit_arg) - self._antiderivative(lower_limit_arg)

    def _antiderivative(self, arg):
        """Return the integral of the property from its first tabulated argument to ``arg``.

        The property is piecewise linear between the tabulated points and extrapolated linearly from the
        first and last segments, so the trapezoidal rule on each segment is exact.

        :param arg: one or more values at which the antiderivative is evaluated
        :type arg: float or list-like objects
        :return: integral from the first tabulated argument to ``arg``
        :rtype: float, array
        """
        x = np.asarray(self.prop_getter.x, dtype=float)
        y = np.asarray(self.prop_getter.y, dtype=float)
        cumulative = np.concatenate([[0.], np.cumsum(np.diff(x) * (y[1:] + y[:-1]) / 2)])
        arg = np.asarray(getattr(arg, "values", arg), dtype=float)
        segment = np.clip(np.searchsorted(x, arg) - 1, 0, len(x) - 2)
        return cumulative[segment] + (arg - x[segment]) * (y[segment] + self.prop_getter(arg)) / 2

    @classmethod
    def from_path(cls, path, method="interpolate_extrapolate"):
        """Reads a text file with temperature values in the first column and property values in second column.

        :param path: Target path of the txt file
        :type path: str
        :param method: Method with which the values are to be interpolated
        :type method: str
        :return: interpolated values
        :rtype: pandapipes.FluidProperty
        """
        values = np.loadtxt(path)
        return cls(values[:, 0], values[:, 1], method=method)

    def to_dict(self):
        d = super(FluidPropertyInterExtra, self).to_dict()
        d.update({k: self.prop_getter.__dict__[k] for k in self.prop_getter_entries.keys()})
        # d.update({"x_values": self.prop_getter.x, "y_values": self.prop_getter.y,
        #           "method": "interpolate_extrapolate"
        #           if self.prop_getter.fill_value == "extrapolate" else None})
        return d

    @classmethod
    def from_dict(cls, d):
        obj = JSONSerializableClass.__new__(cls)
        d2 = {cls.prop_getter_entries[k]: v for k, v in d.items()
              if k in cls.prop_getter_entries.keys()}
        d3 = {k: v for k, v in d.items() if k not in cls.prop_getter_entries.keys()}
        d3["prop_getter"] = interp1d(**d2)
        obj.__dict__.update(d3)
        return obj


class FluidPropertyConstant(FluidProperty):
    """Creates Property with a constant value."""

    def __init__(self, value, warn_dependent_variables=False):
        """Initialize the constant fluid property.

        :param value:
        :type value:
        """
        super(FluidPropertyConstant, self).__init__()
        self.value = value
        self.warn_dependent_variables = warn_dependent_variables

    def get_at_value(self, *args):
        """Return the constant value of the property.

        :param args: Name of the property
        :type args: str
        :return: Value of the property
        :rtype: float, array

        :Example:
            >>> heat_capacity = get_fluid(net).all_properties["heat_capacity"].get_at_value(293.15)
        """
        if len(args) > 1:
            raise UserWarning('Please define either none or an array-like argument')
        elif len(args) == 1:
            if self.warn_dependent_variables:
                logger.warning('Constant property received several input variables, although it is'
                               'independent of these')
            # todo: if condition needs to be removed and args[0]
            if not hasattr(args[0], "__len__"):
                output = self.value
            else:
                output = np.array([self.value]) * np.ones(len(args[0]))
        else:
            output = np.array([self.value])
        return output

    def get_at_integral_value(self, upper_limit_arg, lower_limit_arg):
        """Return the integral of the constant property between the given limits.

        :param upper_limit_arg: one or more values of upper limit values for which the function \
            of the property should calculate the integral for
        :type upper_limit_arg: float or list-like objects
        :param lower_limit_arg: one or more values of lower limit values for which the function \
            of the property should calculate the integral for
        :type lower_limit_arg: float or list-like objects
        :return: integral between the limits
        :rtype: float, array

        :Example:
            >>> comp_fact = get_fluid(net).all_properties["heat_capacity"].get_at_integral_value(\
                    t_upper_k, t_lower_k)
        """
        if isinstance(upper_limit_arg, pd.Series):
            ul = self.value * upper_limit_arg.values
        else:
            ul = self.value * np.array(upper_limit_arg)
        if isinstance(lower_limit_arg, pd.Series):
            ll = self.value * lower_limit_arg.values
        else:
            ll = self.value * np.array(lower_limit_arg)
        return ul - ll

    @classmethod
    def from_path(cls, path):
        """Reads a text file with temperature values in the first column and property values in second column.

        :param path:
        :type path:
        :return:
        :rtype:
        """
        value = np.loadtxt(path).item()
        return cls(value)

    @classmethod
    def from_dict(cls, d):
        obj = super().from_dict(d)
        if "warn_dependent_variables" not in obj.__dict__.keys():
            obj.__dict__["warn_dependent_variables"] = False
        return obj


class FluidPropertyLinear(FluidProperty):
    """Creates Property with a linear course."""

    def __init__(self, slope, offset, *, is_k_factor=False):
        """Initialize the linear fluid property.

        :param slope:
        :type slope:
        :param offset:
        :type offset:
        """
        super(FluidPropertyLinear, self).__init__()
        self.slope = slope
        self.offset = offset
        self.is_k_factor = is_k_factor

    def get_at_value(self, arg):
        """Return the linear function value at the given x-value(s).

        :param arg: Name of the property and one or more values (x-values) for which the function \
            of the property should be calculated
        :type arg: str, float or array
        :return: y-value or function values
        :rtype: float, array

        :Example:
            >>> comp_fact = get_fluid(net).all_properties["compressibility"].get_at_value(p_bar)
        """
        if isinstance(arg, pd.Series):
            return self.offset + self.slope * arg.values
        else:
            return self.offset + self.slope * np.array(arg)

    def get_at_integral_value(self, upper_limit_arg, lower_limit_arg):
        """Return the integral of the linear property between the given limits.

        :param upper_limit_arg: one or more values of upper limit values for which the function \
            of the property should calculate the integral for
        :type upper_limit_arg: float or list-like objects
        :param lower_limit_arg: one or more values of lower limit values for which the function \
            of the property should calculate the integral for
        :type lower_limit_arg: float or list-like objects
        :return: integral between the limits
        :rtype: float, array

        :Example:
            >>> comp_fact = get_fluid(net).all_properties["heat_capacity"].get_at_integral_value(\
                    t_upper_k, t_lower_k)
        """
        ul = np.asarray(getattr(upper_limit_arg, "values", upper_limit_arg), dtype=float)
        ll = np.asarray(getattr(lower_limit_arg, "values", lower_limit_arg), dtype=float)
        return self.offset * (ul - ll) + 0.5 * self.slope * (np.power(ul, 2) - np.power(ll, 2))

    @classmethod
    def from_path(cls, path):
        """Reads a text file with temperature values in the first column and property values in second column.

        :param path:
        :type path:
        :return:
        :rtype:
        """
        slope, offset = np.loadtxt(path)
        return cls(slope, offset)


class FluidPropertyPolynominal(FluidProperty):
    """Creates Property with a polynominal course."""

    def __init__(self, x_values, y_values, polynominal_degree):
        """Initialize the polynomial fluid property.

        :param x_values:
        :type x_values:
        :param y_values:
        :type y_values:
        :param polynominal_degree:
        :type polynominal_degree:
        """
        super(FluidPropertyPolynominal, self).__init__()
        const = np.polyfit(x_values, y_values, polynominal_degree)
        self.prop_getter = np.poly1d(const)
        self.prop_int_getter = np.polyint(self.prop_getter)

    def get_at_value(self, arg):
        """Return the polynomial value at the given x-value(s).

        :param arg: Name of the property and one or more values (x-values) for which the function \
            of the property should be calculated
        :type arg: float or list-like objects
        :return: y-value or function values
        :rtype: float, array

        :Example:
            >>> comp_fact = get_fluid(net).all_properties["heat_capacity"].get_at_value(t_k)
        """
        return self.prop_getter(arg)

    def get_at_integral_value(self, upper_limit_arg, lower_limit_arg):
        """Return the integral of the polynomial property between the given limits.

        :param upper_limit_arg: one or more values of upper limit values for which the function \
            of the property should calculate the integral for
        :type upper_limit_arg: float or list-like objects
        :param lower_limit_arg: one or more values of lower limit values for which the function \
            of the property should calculate the integral for
        :type lower_limit_arg: float or list-like objects
        :return: integral between the limits
        :rtype: float, array

        :Example:
            >>> comp_fact = get_fluid(net).all_properties["heat_capacity"].get_at_integral_value(\
                    t_upper_k, t_lower_k)
        """
        return self.prop_int_getter(upper_limit_arg) - self.prop_int_getter(lower_limit_arg)

    @classmethod
    def from_path(cls, path, polynominal_degree):
        """Reads a text file with temperature values in the first column and property values in second column.

        :param path: Target path of the txt file
        :type path: str
        :param polynominal_degree: degree of the polynominal
        :type polynominal_degree: int
        :return: Fluid object
        :rtype: pandapipes.FluidProperty
        """
        values = np.loadtxt(path)
        return cls(values[:, 0], values[:, 1], polynominal_degree)


class FluidPropertySutherland(FluidProperty):
    """Creates Property with a Sutherland model (mainly used for viscosity)."""

    def __init__(self, eta0, t0, t_sutherland):
        """Initialize the Sutherland fluid property model.

        :param value:
        :type value:
        """
        super().__init__()
        self.eta0 = eta0
        self.t0 = t0
        self.t_sutherland = t_sutherland

    def get_at_value(self, *args):
        """Return the Sutherland-model value of the property at the given temperature.

        :param arg: Name of the property
        :type arg: str
        :return: Value of the property
        :rtype: float, array

        :Example:
            >>> viscosity = get_fluid(net).get_property("viscosity")
        """
        return self.eta0 * (self.t0 + self.t_sutherland) / (self.t_sutherland + args[0]) \
               * np.power(args[0] / self.t0, 1.5)

    def get_at_integral_value(self, upper_limit_arg, lower_limit_arg):
        raise UserWarning("The sutherland property integral value function has not been implemented!")
        # if isinstance(upper_limit_arg, pd.Series):
        #     ul = self.offset * upper_limit_arg.values + 0.5 * self.slope * np.power(
        #         upper_limit_arg.values, 2)
        # else:
        #     ul = self.offset * np.array(upper_limit_arg) + 0.5 * self.slope * np.array(
        #         np.power(upper_limit_arg.values, 2))
        # if isinstance(lower_limit_arg, pd.Series):
        #     ll = self.offset * lower_limit_arg.values + 0.5 * self.slope * np.power(
        #         lower_limit_arg.values, 2)
        # else:
        #     ll = self.offset * np.array(lower_limit_arg) + 0.5 * self.slope * np.array(
        #         np.power(lower_limit_arg.values, 2))


def create_constant_property(net, property_name, value, overwrite=True, warn_on_duplicates=True):
    """Creates a property with a constant value.

    :param net: Name of the network to which the property is added
    :type net: pandapipesNet
    :param property_name: Name of the new property
    :type property_name: str
    :param value: Constant value of the property
    :type value: float
    :param overwrite:  True if existing property with the same name shall be overwritten
    :type overwrite: basestring
    :param warn_on_duplicates: True, if a warning of properties with the same name should be
                                returned
    :type warn_on_duplicates: basestring
    """
    prop = FluidPropertyConstant(value)
    get_fluid(net).add_property(property_name, prop, overwrite=overwrite,
                                warn_on_duplicates=warn_on_duplicates)
    return prop


def create_linear_property(net, property_name, slope, offset, overwrite=True,
                           warn_on_duplicates=True):
    """Creates a property with a linear correlation.

    :param net: Name of the network to which the property is added
    :type net: pandapipesNet
    :param property_name: Name of the new property
    :type property_name: str
    :param slope: Slope of the linear correlation
    :type slope: float
    :param offset: Offset of the linear function
    :type offset: float
    :param overwrite:  True if existing property with the same name shall be overwritten
    :type overwrite: basestring
    :param warn_on_duplicates: True, if a warning of properties with the same name should be
                                returned
    :type warn_on_duplicates: basestring
    """
    prop = FluidPropertyLinear(slope, offset)
    get_fluid(net).add_property(property_name, prop, overwrite=overwrite,
                                warn_on_duplicates=warn_on_duplicates)
    return prop


def create_constant_fluid(name=None, fluid_type=None, **kwargs):
    """Creates a constant fluid.

    :param name: Name of the fluid
    :type name: str
    :param fluid_type: Type of the fluid
    :type fluid_type: str
    :param kwargs: Additional information
    :return: Fluid
    :rtype: Fluid
    """
    properties = dict()
    for prop_name, prop in kwargs.items():
        properties[str(prop_name)] = FluidPropertyConstant(prop)

    return Fluid(name=name, fluid_type=fluid_type, **properties)


def call_lib(fluid_name):
    """Creates a fluid with default fluid properties.

    :param fluid_name: Fluid which should be used
    :type fluid_name: str
    :return: Fluid - Chosen fluid with default fluid properties
    :rtype: Fluid
    """
    def interextra_property(prop):
        return FluidPropertyInterExtra.from_path(
            os.path.join(pp_dir, "properties", fluid_name, prop + ".txt"))

    def constant_property(prop):
        return FluidPropertyConstant.from_path(
            os.path.join(pp_dir, "properties", fluid_name, prop + ".txt"))

    def linear_property(prop):
        return FluidPropertyLinear.from_path(
            os.path.join(pp_dir, "properties", fluid_name, prop + ".txt"))

    if fluid_name == "natural_gas":
        logger.error("'natural_gas' is ambigious. Please choose 'hgas' or 'lgas' "
                     "(high- or low calorific natural gas)")
    if fluid_name not in _LIQUIDS and fluid_name not in _GASES:
        raise AttributeError("Fluid '%s' not found in the fluid library. It might not be "
                             "implemented yet." % fluid_name)

    phase = "liquid" if fluid_name in _LIQUIDS else "gas"

    properties = dict()
    properties["density"] = interextra_property("density")
    properties["viscosity"] = interextra_property("viscosity")
    properties["heat_capacity"] = interextra_property("heat_capacity")
    properties["molar_mass"] = constant_property("molar_mass")
    properties["der_compressibility"] = constant_property("der_compressibility")
    properties["compressibility"] = linear_property("compressibility")

    if phase == 'gas':
        for entry, name in [("lhv", "lower_heating_value"), ("hhv", "higher_heating_value")]:
            try:
                properties[entry] = constant_property(name)
            except FileNotFoundError:
                logger.warning(
                    f"Unable to find {' '.join([n.capitalize() for n in name.split('_')])} for "
                    f"{fluid_name}"
                )

    return Fluid(fluid_name, phase, **properties)


def get_fluid(net):
    """Return the fluid used in the net.

    :param net: Current network
    :type net: pandapipesNet
    :return: Fluid - Name of the fluid which is used in the current network
    :rtype: Fluid
    """
    if "fluid" not in net or net["fluid"] is None:
        raise AttributeError("There is no fluid defined for the given net!")
    fluid = net["fluid"]
    if not isinstance(fluid, Fluid):
        logger.warning("The fluid in this net is not of the pandapipes Fluid type. This could lead"
                       " to errors, as some components might depend on this structure")
    return fluid


def _add_fluid_to_net(net, fluid, overwrite=True):
    """Adds a fluid to a net. If overwrite is False, a warning is printed and the fluid is not set.

    :param net: The pandapipes network for which to set fluid
    :type net: pandapipesNet
    :param fluid: fluid which to insert into the network
    :type fluid: Fluid
    :param overwrite: If True, an existing fluid will just be overwritten, otherwise a warning is\
        printed out and the fluid is not reset.
    :type overwrite: bool, default True
    :return: No output.
    :type: None
    """
    if "fluid" in net and net["fluid"] is not None and not overwrite:
        fluid_msg = "an existing fluid" if not hasattr(net["fluid"], "name") \
            else "the fluid %s" % net["fluid"].name
        logger.warning("The fluid %s would replace %s and thus cannot be created. Try to set "
                       "overwrite to True" % (fluid.name, fluid_msg))
        return

    if isinstance(fluid, str):
        logger.warning("Instead of a pandapipes.Fluid, a string ('%s') was passed to the fluid "
                       "argument. Internally, it will be passed to call_lib(fluid) to get the "
                       "respective pandapipes.Fluid." % fluid)
        fluid = call_lib(fluid)
    net["fluid"] = fluid
