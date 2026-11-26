"""Affine Ti-Te relation constraint and input validation."""

from pathlib import Path

import pytest

from process.core.data_structure.base import DataStructure
from process.core.exceptions import ProcessValidationError, ProcessValueError
from process.core.init import check_process
from process.core.input import INPUT_VARIABLES, parse_input_file
from process.core.io.in_dat import InDat
from process.core.solver.constraints import (
    ION_TEMPERATURE_RELATION_CONSTRAINT,
    ConstraintManager,
)

FUEL_ION_EQUILIBRIUM_CONSTRAINT = 93


def _relation_data(
    *,
    te_kev: float = 40.0,
    ti_kev: float = 65.0,
    slope: float = 1.5,
    offset_kev: float = 5.0,
) -> DataStructure:
    data = DataStructure()
    data.physics.temp_plasma_electron_vol_avg_kev = te_kev
    data.physics.temp_plasma_ion_vol_avg_kev = ti_kev
    data.constraints.temp_ion_electron_relation_slope = slope
    data.constraints.temp_ion_electron_relation_offset_kev = offset_kev
    return data


def _activate_relation(data: DataStructure, iteration_variable: int = 4) -> None:
    data.numerics.n_equality_constraints = 1
    data.numerics.n_inequality_constraints = 0
    data.numerics.n_iteration_variables = 1
    data.numerics.icc[0] = ION_TEMPERATURE_RELATION_CONSTRAINT
    data.numerics.ixc[0] = iteration_variable


def test_relation_constraint_is_registered_with_output_label():
    constraint = ConstraintManager.get_constraint(ION_TEMPERATURE_RELATION_CONSTRAINT)

    assert constraint is not None
    assert constraint.units == "keV"
    assert constraint.symbol == "="
    assert (
        "Ti-Te affine relation"
        in DataStructure().numerics.lablcc[ION_TEMPERATURE_RELATION_CONSTRAINT - 1]
    )
    assert ION_TEMPERATURE_RELATION_CONSTRAINT in INPUT_VARIABLES["icc"].choices


def test_fuel_ion_equilibrium_constraint_remains_registered():
    constraint = ConstraintManager.get_constraint(FUEL_ION_EQUILIBRIUM_CONSTRAINT)

    assert constraint is not None
    assert constraint.units == "particles/s"
    assert constraint.symbol == "="
    assert (
        "Fuel ion equilibrium"
        in DataStructure().numerics.lablcc[FUEL_ION_EQUILIBRIUM_CONSTRAINT - 1]
    )
    assert FUEL_ION_EQUILIBRIUM_CONSTRAINT in INPUT_VARIABLES["icc"].choices
    assert ION_TEMPERATURE_RELATION_CONSTRAINT != FUEL_ION_EQUILIBRIUM_CONSTRAINT


def test_affine_relation_is_satisfied_at_the_exact_temperature():
    data = _relation_data()

    result = ConstraintManager.evaluate_constraint(
        ION_TEMPERATURE_RELATION_CONSTRAINT, data
    )

    assert result.constraint_value == pytest.approx(65.0)
    assert result.constraint_bound == pytest.approx(65.0)
    assert result.residual == pytest.approx(0.0)
    assert result.normalised_residual == pytest.approx(0.0)


def test_affine_relation_reports_temperature_residual():
    data = _relation_data(ti_kev=70.0)

    result = ConstraintManager.evaluate_constraint(
        ION_TEMPERATURE_RELATION_CONSTRAINT, data
    )

    assert result.constraint_bound == pytest.approx(65.0)
    assert result.residual == pytest.approx(5.0)
    assert result.normalised_residual == pytest.approx(-5.0 / 70.0)


def test_affine_relation_uses_a_stable_scale_near_zero():
    data = _relation_data(ti_kev=10.0, slope=0.0, offset_kev=1.0e-6)

    result = ConstraintManager.evaluate_constraint(
        ION_TEMPERATURE_RELATION_CONSTRAINT, data
    )

    assert result.residual == pytest.approx(10.0, abs=1.0e-6)
    assert abs(result.normalised_residual) <= 1.0


def test_relation_constraint_rejects_a_non_positive_target():
    data = _relation_data(slope=0.0, offset_kev=0.0)

    with pytest.raises(ProcessValueError, match="finite, positive Ti target"):
        ConstraintManager.evaluate_constraint(
            ION_TEMPERATURE_RELATION_CONSTRAINT, data
        )


def test_relation_inputs_are_parsed(tmp_path):
    data = DataStructure()
    input_file = Path(tmp_path, "IN.DAT")
    input_file.write_text(
        "temp_ion_electron_relation_slope = 1.25\n"
        "temp_ion_electron_relation_offset_kev = 12.5\n"
    )

    parse_input_file(data, InDat(filename=str(input_file)))

    assert data.constraints.temp_ion_electron_relation_slope == pytest.approx(1.25)
    assert data.constraints.temp_ion_electron_relation_offset_kev == pytest.approx(
        12.5
    )


def test_relation_cannot_be_combined_with_a_positive_prescribed_ratio():
    data = _relation_data()
    _activate_relation(data)
    data.physics.f_temp_plasma_ion_electron = 1.0

    with pytest.raises(ProcessValidationError, match="Constraint 94"):
        check_process(data, None)


def test_relation_must_be_an_equality_constraint():
    data = _relation_data()
    data.numerics.n_equality_constraints = 0
    data.numerics.n_inequality_constraints = 1
    data.numerics.n_iteration_variables = 1
    data.numerics.icc[0] = ION_TEMPERATURE_RELATION_CONSTRAINT
    data.numerics.ixc[0] = 4

    with pytest.raises(ProcessValidationError, match="must be placed before"):
        check_process(data, None)


def test_relation_requires_a_temperature_iteration_variable():
    data = _relation_data()
    _activate_relation(data, iteration_variable=1)
    data.physics.f_temp_plasma_ion_electron = 0.0

    with pytest.raises(ProcessValidationError, match="variable 4 .* 8"):
        check_process(data, None)


def test_relation_requires_a_positive_initial_target():
    data = _relation_data(slope=0.0, offset_kev=0.0)
    _activate_relation(data)
    data.physics.f_temp_plasma_ion_electron = 0.0

    with pytest.raises(ProcessValidationError, match="finite, positive initial"):
        check_process(data, None)


def test_relation_is_disabled_by_default():
    data = DataStructure()

    assert data.constraints.temp_ion_electron_relation_slope == pytest.approx(1.0)
    assert data.constraints.temp_ion_electron_relation_offset_kev == pytest.approx(0.0)
    assert ION_TEMPERATURE_RELATION_CONSTRAINT not in data.numerics.icc
