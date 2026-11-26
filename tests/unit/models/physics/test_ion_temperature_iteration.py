"""Independent ion temperature: iteration variable 8 and Ti/Te profiles."""

import numpy as np
import pytest

from process.core.data_structure.base import DataStructure
from process.core.exceptions import ProcessValidationError
from process.core.init import check_process
from process.core.solver.iteration_variables import (
    ION_TEMPERATURE_ITERATION_VARIABLE,
    ITERATION_VARIABLES,
)
from process.models.physics.plasma_profiles import ion_electron_temperature_ratio


def test_ion_temperature_is_iteration_variable_8():
    variable = ITERATION_VARIABLES[ION_TEMPERATURE_ITERATION_VARIABLE]
    assert variable.name == "temp_plasma_ion_vol_avg_kev"
    assert variable.lower_bound == 5.0
    assert variable.upper_bound == 600.0


def test_prescribed_ratio_is_used_when_positive():
    physics = DataStructure().physics
    physics.f_temp_plasma_ion_electron = 1.5
    physics.temp_plasma_electron_vol_avg_kev = 10.0
    physics.temp_plasma_ion_vol_avg_kev = 40.0
    assert ion_electron_temperature_ratio(physics) == pytest.approx(1.5)


def test_zero_ratio_uses_the_two_temperatures():
    physics = DataStructure().physics
    physics.f_temp_plasma_ion_electron = 0.0
    physics.temp_plasma_electron_vol_avg_kev = 10.0
    physics.temp_plasma_ion_vol_avg_kev = 25.0
    assert ion_electron_temperature_ratio(physics) == pytest.approx(2.5)


def test_ion_temperature_profile_not_zero_when_ratio_is_zero(process_models):
    profile = process_models.plasma_profile
    physics = profile.data.physics
    profile.teprofile.profile_x = np.array([0.0, 1.0])
    profile.teprofile.profile_y = np.array([10.0, 20.0])
    profile.teprofile.profile_dx = 1.0
    physics.f_temp_plasma_ion_electron = 0.0
    physics.temp_plasma_electron_vol_avg_kev = 10.0
    physics.temp_plasma_ion_vol_avg_kev = 20.0
    physics.temp_plasma_electron_on_axis_kev = 10.0
    physics.temp_plasma_pedestal_electron_kev = 5.0
    physics.temp_plasma_separatrix_electron_kev = 0.1

    profile.tiprofile.run()

    assert np.any(profile.tiprofile.profile_y != 0.0)
    assert profile.tiprofile.profile_y == pytest.approx(
        profile.teprofile.profile_y * 2.0
    )


def test_independent_ion_temperature_keeps_ion_pressure(process_models):
    profile = process_models.plasma_profile
    physics = profile.data.physics
    profile.neprofile.profile_y = np.array([1.0e20, 2.0e20])
    profile.neprofile.profile_x = np.array([0.0, 1.0])
    profile.neprofile.profile_dx = 1.0
    profile.teprofile.profile_x = np.array([0.0, 1.0])
    profile.teprofile.profile_y = np.array([10.0, 20.0])
    profile.teprofile.profile_dx = 1.0
    physics.f_temp_plasma_ion_electron = 0.0
    physics.temp_plasma_electron_vol_avg_kev = 10.0
    physics.temp_plasma_ion_vol_avg_kev = 20.0
    physics.nd_plasma_electrons_vol_avg = 1.0e20
    physics.nd_plasma_ions_total_vol_avg = 1.0e20
    physics.nd_plasma_fuel_ions_vol_avg = 1.0e20
    physics.nd_plasma_electron_on_axis = 1.0e20
    physics.nd_plasma_ions_on_axis = 1.0e20
    physics.temp_plasma_electron_on_axis_kev = 10.0
    physics.temp_plasma_ion_on_axis_kev = 20.0
    physics.temp_plasma_electron_density_weighted_kev = 10.0
    physics.temp_plasma_ion_density_weighted_kev = 20.0
    physics.alphan = 1.0
    physics.alphat = 1.0
    physics.plasma_current = 15.0e6
    physics.a_plasma_poloidal = 2.0

    profile.tiprofile.run()
    profile.calculate_profile_factors()

    assert np.any(physics.pres_plasma_ion_total_profile != 0.0)
    assert physics.pres_plasma_ion_total_profile == pytest.approx(
        2.0 * physics.pres_plasma_electron_profile
    )


def test_solving_ti_rejects_a_positive_prescribed_ratio():
    data = DataStructure()
    data.numerics.n_iteration_variables = 1
    data.numerics.n_equality_constraints = 0
    data.numerics.ixc[0] = ION_TEMPERATURE_ITERATION_VARIABLE
    data.physics.f_temp_plasma_ion_electron = 1.0

    with pytest.raises(ProcessValidationError, match="f_temp_plasma_ion_electron = 0"):
        check_process(data, None)
