# Copyright (c) 2020-2026 by Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel, and University of Kassel. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import numpy as np
import pandas as pd
import pytest

import pandapipes
from pandapipes.properties.fluids import (FluidPropertyConstant, FluidPropertyInterExtra,
                                          FluidPropertyLinear, FluidPropertyPolynominal)


def _numerical_integral(prop, upper, lower, extra_points=()):
    """Trapezoidal rule on a dense grid that contains the table points: exact for a piecewise-linear
    property, accurate to ~1e-9 relative for smooth ones."""
    grid = np.union1d(np.linspace(lower, upper, 20001),
                      [p for p in extra_points if lower < p < upper])
    values = np.asarray(prop.get_at_value(grid), dtype=float) * np.ones_like(grid)
    return float(np.sum(np.diff(grid) * (values[1:] + values[:-1]) / 2))


def _properties():
    x = np.array([273.15, 293.15, 313.15, 353.15])
    return {
        "interextra": (FluidPropertyInterExtra(x, np.array([4.0, 3.0, 5.0, 4.5])), x),
        "constant": (FluidPropertyConstant(4.2), ()),
        "linear": (FluidPropertyLinear(slope=2., offset=4000.), ()),
        "polynomial": (FluidPropertyPolynominal(x, np.array([4.0, 3.0, 5.0, 4.5]), 2), ()),
    }


# inside the table, across several table points, and extrapolated on both sides
LIMITS = [(293.15, 313.15), (280., 340.), (250., 290.), (330., 380.), (250., 380.)]


@pytest.mark.parametrize("name", ["interextra", "constant", "linear", "polynomial"])
@pytest.mark.parametrize("lower, upper", LIMITS)
def test_integral_value_is_the_integral(name, lower, upper):
    prop, table_points = _properties()[name]
    expected = _numerical_integral(prop, upper, lower, table_points)
    assert float(np.squeeze(prop.get_at_integral_value(upper, lower))) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("name", ["interextra", "constant", "linear", "polynomial"])
@pytest.mark.parametrize("container", [np.array, pd.Series, list])
def test_integral_value_accepts_arrays(name, container):
    prop, _ = _properties()[name]
    upper, lower = [313.15, 340.], [293.15, 280.]
    result = np.asarray(prop.get_at_integral_value(container(upper), container(lower)), dtype=float)
    expected = [float(np.squeeze(prop.get_at_integral_value(u, l))) for u, l in zip(upper, lower)]
    assert result.shape == (2,)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name", ["interextra", "constant", "linear", "polynomial"])
def test_integral_value_is_antisymmetric(name):
    prop, _ = _properties()[name]
    forward = float(np.squeeze(prop.get_at_integral_value(340., 280.)))
    assert float(np.squeeze(prop.get_at_integral_value(280., 340.))) == pytest.approx(-forward, rel=1e-12)
    assert float(np.squeeze(prop.get_at_integral_value(300., 300.))) == pytest.approx(0., abs=1e-9)


def test_water_heat_capacity_integral():
    """The enthalpy change of water from 40 to 80 degC, not the heat capacity at 80 degC times 40 K."""
    cp = pandapipes.call_lib("water").all_properties["heat_capacity"]
    lower, upper = 313.15, 353.15
    expected = _numerical_integral(cp, upper, lower, cp.prop_getter.x)
    assert float(cp.get_at_integral_value(upper, lower)) == pytest.approx(expected, rel=1e-10)
    assert float(cp.get_at_integral_value(upper, lower)) != pytest.approx(
        float(cp.get_at_value(upper)) * (upper - lower), rel=1e-3)


def test_interpolate_only_integral():
    """Without extrapolation, the integral is defined inside the table and raises outside, as the property."""
    x = np.array([273.15, 293.15, 313.15, 353.15])
    prop = FluidPropertyInterExtra(x, np.array([4.0, 3.0, 5.0, 4.5]), method="interpolate")
    expected = _numerical_integral(prop, 340., 280., x)
    assert float(prop.get_at_integral_value(340., 280.)) == pytest.approx(expected, rel=1e-8)
    with pytest.raises(ValueError):
        prop.get_at_integral_value(380., 280.)
