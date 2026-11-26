"""Ion and electron power balances partition the global power balance."""

import pytest

from process.core.data_structure.base import DataStructure
from process.core.solver.constraints import ConstraintManager
from process.data_structure.physics_variables import PlasmaIgnitionModel


def _power_balance_data():
    """A ledger in which every source of constraint 2 is nonzero."""
    data = DataStructure()
    physics = data.physics
    current_drive = data.current_drive

    physics.vol_plasma = 100.0
    physics.i_plasma_ignited = PlasmaIgnitionModel.NON_IGNITED
    physics.i_rad_loss = 0

    # Volume densities used by constraints 3/4 (MW/m³).
    physics.pden_ion_electron_equilibration_mw = 0.25
    physics.pden_alpha_total_vol_avg_mw = 2.0
    physics.f_p_alpha_plasma_deposited = 0.8
    physics.f_alpha_electron = 0.7
    physics.f_alpha_ion = 0.3
    deposited_alpha = 0.8 * 2.0
    physics.f_pden_alpha_electron_mw = deposited_alpha * 0.7
    physics.f_pden_alpha_ions_mw = deposited_alpha * 0.3
    physics.pden_non_alpha_charged_mw = 0.15
    physics.pden_plasma_ohmic_mw = 0.05

    # Absolute powers used by constraint 2 and the species losses (MW).
    physics.p_ion_transport_loss_mw = 120.0
    physics.p_electron_transport_loss_mw = 80.0
    physics.p_plasma_rad_mw = 30.0
    physics.p_plasma_core_rad_reduced_mw = 10.0
    physics.p_non_alpha_charged_mw = 15.0
    physics.p_plasma_ohmic_mw = 5.0
    physics.p_alpha_total_mw = 200.0

    current_drive.p_hcd_icrh_injected_total_mw = 10.0
    current_drive.p_hcd_ecrh_injected_total_mw = 20.0
    current_drive.p_hcd_beam_injected_total_mw = 30.0
    current_drive.f_p_beam_injected_ions = 0.4
    current_drive.p_hcd_lowhyb_injected_total_mw = 4.0
    current_drive.p_hcd_ebw_injected_total_mw = 6.0
    current_drive.p_hcd_injected_total_mw = 70.0
    # Coupled NBI split. The balances must not use these values: they do not
    # add up to the injected power counted by constraint 2.
    current_drive.p_hcd_injected_ions_mw = 1.0
    current_drive.p_hcd_injected_electrons_mw = 2.0

    # Constraint 2 heating ledger in MW: deposited alpha + non-alpha + ohmic + aux.
    physics.p_plasma_heating_total_mw = (
        physics.f_p_alpha_plasma_deposited * physics.p_alpha_total_mw
        + physics.p_non_alpha_charged_mw
        + physics.p_plasma_ohmic_mw
        + current_drive.p_hcd_injected_total_mw
    )
    return data


def _evaluate(data):
    return tuple(
        ConstraintManager.evaluate_constraint(name, data, with_scale=False)
        for name in (2, 3, 4)
    )


def test_species_balances_sum_to_global_balance():
    data = _power_balance_data()
    global_balance, ions, electrons = _evaluate(data)

    assert ions.residual + electrons.residual == pytest.approx(
        global_balance.residual, abs=1e-12
    )
    exchange = data.physics.pden_ion_electron_equilibration_mw * data.physics.vol_plasma
    species_sources = ions.constraint_bound + electrons.constraint_bound - exchange
    assert species_sources == pytest.approx(global_balance.constraint_bound, abs=1e-12)


def test_alpha_deposition_fraction_is_applied_once():
    data = _power_balance_data()
    _global_balance, ions, electrons = _evaluate(data)
    volume = data.physics.vol_plasma

    # ICRF 10 MW plus 40% of 30 MW NBI.
    assert ions.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_ions_mw * volume + 22.0, abs=1e-12
    )
    # Electrons: deposited alpha, exchange, all ohmic, all non-alpha, and the
    # remaining injected power (ECRH + LH + EBW + 60% of NBI).
    assert electrons.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_electron_mw * volume
        + data.physics.pden_ion_electron_equilibration_mw * volume
        + data.physics.pden_plasma_ohmic_mw * volume
        + data.physics.pden_non_alpha_charged_mw * volume
        + 48.0,
        abs=1e-12,
    )


@pytest.mark.parametrize("i_rad_loss", [0, 1, 2])
def test_radiation_switch_is_shared(i_rad_loss):
    data = _power_balance_data()
    data.physics.i_rad_loss = i_rad_loss
    global_balance, ions, electrons = _evaluate(data)

    assert ions.residual + electrons.residual == pytest.approx(
        global_balance.residual, abs=1e-12
    )


def test_ignited_plasma_drops_auxiliary_power_from_all_three_balances():
    data = _power_balance_data()
    data.physics.i_plasma_ignited = PlasmaIgnitionModel.IGNITED
    global_balance, ions, electrons = _evaluate(data)
    volume = data.physics.vol_plasma

    assert ions.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_ions_mw * volume
    )
    assert electrons.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_electron_mw * volume
        + data.physics.pden_ion_electron_equilibration_mw * volume
        + data.physics.pden_plasma_ohmic_mw * volume
        + data.physics.pden_non_alpha_charged_mw * volume
    )
    assert ions.residual + electrons.residual == pytest.approx(
        global_balance.residual, abs=1e-12
    )


def test_heating_systems_go_to_the_requested_species():
    data = _power_balance_data()
    current_drive = data.current_drive
    volume = data.physics.vol_plasma
    current_drive.p_hcd_lowhyb_injected_total_mw = 0.0
    current_drive.p_hcd_ebw_injected_total_mw = 0.0
    current_drive.p_hcd_icrh_injected_total_mw = 0.0
    current_drive.p_hcd_ecrh_injected_total_mw = 0.0
    current_drive.p_hcd_beam_injected_total_mw = 0.0
    current_drive.p_hcd_injected_total_mw = 0.0

    def _refresh_heating():
        data.physics.p_plasma_heating_total_mw = (
            data.physics.f_p_alpha_plasma_deposited * data.physics.p_alpha_total_mw
            + data.physics.p_non_alpha_charged_mw
            + data.physics.p_plasma_ohmic_mw
            + current_drive.p_hcd_injected_total_mw
        )

    current_drive.p_hcd_icrh_injected_total_mw = 12.0
    current_drive.p_hcd_injected_total_mw = 12.0
    _refresh_heating()
    _global_balance, ions, electrons = _evaluate(data)
    assert ions.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_ions_mw * volume + 12.0
    )
    assert electrons.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_electron_mw * volume
        + data.physics.pden_ion_electron_equilibration_mw * volume
        + data.physics.pden_plasma_ohmic_mw * volume
        + data.physics.pden_non_alpha_charged_mw * volume
    )

    current_drive.p_hcd_icrh_injected_total_mw = 0.0
    current_drive.p_hcd_ecrh_injected_total_mw = 15.0
    current_drive.p_hcd_injected_total_mw = 15.0
    _refresh_heating()
    _global_balance, ions, electrons = _evaluate(data)
    assert ions.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_ions_mw * volume
    )
    assert electrons.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_electron_mw * volume
        + data.physics.pden_ion_electron_equilibration_mw * volume
        + data.physics.pden_plasma_ohmic_mw * volume
        + data.physics.pden_non_alpha_charged_mw * volume
        + 15.0
    )

    current_drive.p_hcd_ecrh_injected_total_mw = 0.0
    current_drive.p_hcd_beam_injected_total_mw = 50.0
    current_drive.f_p_beam_injected_ions = 0.25
    current_drive.p_hcd_injected_total_mw = 50.0
    _refresh_heating()
    global_balance, ions, electrons = _evaluate(data)
    assert ions.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_ions_mw * volume + 12.5
    )
    assert electrons.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_electron_mw * volume
        + data.physics.pden_ion_electron_equilibration_mw * volume
        + data.physics.pden_plasma_ohmic_mw * volume
        + data.physics.pden_non_alpha_charged_mw * volume
        + 37.5
    )
    assert ions.residual + electrons.residual == pytest.approx(
        global_balance.residual, abs=1e-12
    )


def test_untagged_injected_power_is_given_to_electrons():
    data = _power_balance_data()
    current_drive = data.current_drive
    volume = data.physics.vol_plasma
    current_drive.p_hcd_icrh_injected_total_mw = 0.0
    current_drive.p_hcd_ecrh_injected_total_mw = 0.0
    current_drive.p_hcd_beam_injected_total_mw = 0.0
    current_drive.p_hcd_lowhyb_injected_total_mw = 0.0
    current_drive.p_hcd_ebw_injected_total_mw = 0.0
    current_drive.p_hcd_injected_total_mw = 8.0
    data.physics.p_plasma_heating_total_mw = (
        data.physics.f_p_alpha_plasma_deposited * data.physics.p_alpha_total_mw
        + data.physics.p_non_alpha_charged_mw
        + data.physics.p_plasma_ohmic_mw
        + current_drive.p_hcd_injected_total_mw
    )

    global_balance, ions, electrons = _evaluate(data)
    assert ions.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_ions_mw * volume
    )
    assert electrons.constraint_bound == pytest.approx(
        data.physics.f_pden_alpha_electron_mw * volume
        + data.physics.pden_ion_electron_equilibration_mw * volume
        + data.physics.pden_plasma_ohmic_mw * volume
        + data.physics.pden_non_alpha_charged_mw * volume
        + 8.0
    )
    assert ions.residual + electrons.residual == pytest.approx(
        global_balance.residual, abs=1e-12
    )
