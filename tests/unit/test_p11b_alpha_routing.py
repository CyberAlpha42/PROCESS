"""Tests for p-11B alpha power routing, Stix e/i split, extraction, and fast-alpha beta."""

import numpy as np
import pytest

from process.core import constants
from process.core.data_structure.base import DataStructure
from process.core.input import INPUT_VARIABLES
from process.core.solver.constraints import ConstraintManager
from process.data_structure.physics_variables import PlasmaIgnitionModel
from process.models.physics import fusion_reactions as reactions
from process.models.physics.exhaust import PlasmaExhaust
from process.models.physics.physics import (
    Physics,
    PlasmaBeta,
    alpha_birth_energy_j,
    calculate_alpha_critical_energy_kev,
    calculate_alpha_heating_fractions_stix,
    is_p11b_fuel,
)


def test_alpha_routing_inputs_registered():
    for name in (
        "i_alpha_split_model",
        "i_pb_alpha_spec",
        "i_alpha_rel_ec",
        "f_alpha_channeled_ions",
        "f_alpha_extracted",
        "eta_alpha_electric",
    ):
        assert name in INPUT_VARIABLES


def test_p11b_fuel_detection_and_birth_energy():
    assert is_p11b_fuel(0.85, 0.15) is True
    assert is_p11b_fuel(0.0, 0.0, nd_plasma_protons_vol_avg=1e20, nd_plasma_boron11_vol_avg=1e19) is True
    # Pure D-T with trace D-D/D-3He proton ash but no boron-11 must not trigger p-11B.
    assert is_p11b_fuel(0.0, 0.0, nd_plasma_protons_vol_avg=1e18, nd_plasma_boron11_vol_avg=0.0) is False

    assert alpha_birth_energy_j(0.85, 0.15, 0.0, 0.0) == pytest.approx(
        constants.P_B11_ALPHA_ENERGY
    )
    assert alpha_birth_energy_j(0.0, 0.0, 0.5, 0.5) == pytest.approx(
        constants.DT_ALPHA_ENERGY
    )


def test_stix_split_benchmark_and_monotonicity():
    # At x = E_alpha / E_c = 1, exact Stix integral gives f_i = -2/3 ln(2) + 2*pi/(3*sqrt(3))
    expected_fi_at_x1 = -2.0 / 3.0 * np.log(2.0) + 2.0 * np.pi / (3.0 * np.sqrt(3.0))
    z_eff_mw = 0.75
    e_alpha_kev = constants.P_B11_ALPHA_ENERGY / constants.KILOELECTRON_VOLT
    # Solve for T_e such that E_c == E_alpha
    te_match = e_alpha_kev / (14.8 * constants.M_ALPHA_AMU * (z_eff_mw ** (2.0 / 3.0)))
    assert calculate_alpha_critical_energy_kev(te_match, z_eff_mw) == pytest.approx(
        e_alpha_kev, rel=1e-12
    )

    fe, fi = calculate_alpha_heating_fractions_stix(te_match, e_alpha_kev, z_eff_mw)
    assert fi == pytest.approx(expected_fi_at_x1, rel=1e-12)
    assert fe + fi == pytest.approx(1.0, abs=1e-15)

    # Higher Te raises Ec and increases ion heating fraction.
    fe_low, fi_low = calculate_alpha_heating_fractions_stix(20.0, e_alpha_kev, z_eff_mw)
    fe_high, fi_high = calculate_alpha_heating_fractions_stix(120.0, e_alpha_kev, z_eff_mw)
    assert fe_low + fi_low == pytest.approx(1.0, abs=1e-15)
    assert fe_high + fi_high == pytest.approx(1.0, abs=1e-15)
    assert fi_high > fi_low


def test_alpha_extraction_conservation_and_constraints():
    vol = 100.0
    pden_alpha = 2.0
    f_dep = 0.9
    f_ext = 0.35
    f_e = 0.25
    f_i = 0.75

    (
        _pden_n,
        _p_pa,
        p_alpha_total_mw,
        _p_pn,
        _p_nt,
        p_non_alpha_charged_mw,
        pden_alpha_total_vol_avg_mw,
        f_pden_alpha_electron_mw,
        f_pden_alpha_ions_mw,
        _p_charged,
        _p_fus,
    ) = reactions.set_fusion_powers(
        f_alpha_electron=f_e,
        f_alpha_ion=f_i,
        p_beam_alpha_mw=0.0,
        pden_non_alpha_charged_mw=0.0,
        pden_plasma_neutron_vol_avg_mw=0.0,
        vol_plasma=vol,
        pden_plasma_alpha_vol_avg_mw=pden_alpha,
        f_p_alpha_plasma_deposited=f_dep,
        f_alpha_extracted=f_ext,
    )

    p_fw_alpha = p_alpha_total_mw * (1.0 - f_dep)
    p_alpha_ext = f_dep * f_ext * p_alpha_total_mw
    p_alpha_plasma = (f_pden_alpha_electron_mw + f_pden_alpha_ions_mw) * vol

    assert p_fw_alpha + p_alpha_ext + p_alpha_plasma == pytest.approx(
        p_alpha_total_mw, abs=1e-12
    )
    assert f_pden_alpha_electron_mw * vol == pytest.approx(p_alpha_plasma * f_e, abs=1e-12)
    assert f_pden_alpha_ions_mw * vol == pytest.approx(p_alpha_plasma * f_i, abs=1e-12)

    # Separatrix and total heating power must both exclude extracted alpha power.
    p_heat = Physics.calculate_total_plasma_heating_power(
        f_p_alpha_plasma_deposited=f_dep,
        p_alpha_total_mw=p_alpha_total_mw,
        p_non_alpha_charged_mw=p_non_alpha_charged_mw,
        p_plasma_ohmic_mw=4.0,
        p_hcd_injected_total_mw=20.0,
        f_alpha_extracted=f_ext,
    )
    p_sep = PlasmaExhaust.calculate_separatrix_power(
        f_p_alpha_plasma_deposited=f_dep,
        p_alpha_total_mw=p_alpha_total_mw,
        p_non_alpha_charged_mw=p_non_alpha_charged_mw,
        p_hcd_injected_total_mw=20.0,
        p_plasma_ohmic_mw=4.0,
        p_plasma_rad_mw=50.0,
        f_alpha_extracted=f_ext,
    )
    assert p_heat == pytest.approx(p_alpha_plasma + 4.0 + 20.0, abs=1e-12)
    assert p_sep == pytest.approx(p_heat - 50.0, abs=1e-12)

    # Constraints 3 + 4 must still reconstruct Constraint 2 with f_alpha_extracted > 0.
    data = DataStructure()
    data.physics.vol_plasma = vol
    data.physics.i_plasma_ignited = PlasmaIgnitionModel.NON_IGNITED
    data.physics.i_rad_loss = 0
    data.physics.pden_ion_electron_equilibration_mw = 0.2
    data.physics.pden_alpha_total_vol_avg_mw = pden_alpha_total_vol_avg_mw
    data.physics.f_p_alpha_plasma_deposited = f_dep
    data.physics.f_alpha_extracted = f_ext
    data.physics.f_pden_alpha_electron_mw = f_pden_alpha_electron_mw
    data.physics.f_pden_alpha_ions_mw = f_pden_alpha_ions_mw
    data.physics.pden_non_alpha_charged_mw = 0.0
    data.physics.pden_plasma_ohmic_mw = 0.04
    data.physics.p_ion_transport_loss_mw = 90.0
    data.physics.p_electron_transport_loss_mw = 60.0
    data.physics.p_plasma_rad_mw = 50.0
    data.physics.p_plasma_heating_total_mw = p_heat
    data.current_drive.p_hcd_icrh_injected_total_mw = 12.0
    data.current_drive.p_hcd_ecrh_injected_total_mw = 8.0
    data.current_drive.p_hcd_injected_total_mw = 20.0

    c2 = ConstraintManager.evaluate_constraint(2, data, with_scale=False)
    c3 = ConstraintManager.evaluate_constraint(3, data, with_scale=False)
    c4 = ConstraintManager.evaluate_constraint(4, data, with_scale=False)
    assert c3.residual + c4.residual == pytest.approx(c2.residual, abs=1e-12)


def test_fast_alpha_beta_slowing_down_and_legacy_zero_guard():
    e_alpha_kev = constants.P_B11_ALPHA_ENERGY / constants.KILOELECTRON_VOLT
    beta_base = PlasmaBeta.calculate_fast_alpha_beta_slowing_down(
        b_plasma_total=10.0,
        nd_plasma_electrons_vol_avg=2.0e20,
        temp_plasma_electron_density_weighted_kev=80.0,
        ion_electron_coulomb_log=18.0,
        n_charge_plasma_effective_mass_weighted_vol_avg=0.72,
        fusden_alpha_total_vol_avg=1.0e18,
        e_alpha_kev=e_alpha_kev,
        f_p_alpha_plasma_deposited=0.95,
        f_alpha_extracted=0.0,
    )
    assert beta_base > 0.0

    # Linear scaling with retained alpha fraction (1 - f_ext).
    beta_half = PlasmaBeta.calculate_fast_alpha_beta_slowing_down(
        b_plasma_total=10.0,
        nd_plasma_electrons_vol_avg=2.0e20,
        temp_plasma_electron_density_weighted_kev=80.0,
        ion_electron_coulomb_log=18.0,
        n_charge_plasma_effective_mass_weighted_vol_avg=0.72,
        fusden_alpha_total_vol_avg=1.0e18,
        e_alpha_kev=e_alpha_kev,
        f_p_alpha_plasma_deposited=0.95,
        f_alpha_extracted=0.5,
    )
    assert beta_half == pytest.approx(0.5 * beta_base, rel=1e-12)

    # Zero when fully extracted or zero alpha source.
    assert (
        PlasmaBeta.calculate_fast_alpha_beta_slowing_down(
            b_plasma_total=10.0,
            nd_plasma_electrons_vol_avg=2.0e20,
            temp_plasma_electron_density_weighted_kev=80.0,
            ion_electron_coulomb_log=18.0,
            n_charge_plasma_effective_mass_weighted_vol_avg=0.72,
            fusden_alpha_total_vol_avg=1.0e18,
            e_alpha_kev=e_alpha_kev,
            f_p_alpha_plasma_deposited=0.95,
            f_alpha_extracted=1.0,
        )
        == 0.0
    )

    # Legacy fast_alpha_beta must not divide by zero when plasma alpha density is 0.
    assert (
        PlasmaBeta.fast_alpha_beta(
            b_plasma_poloidal_average=1.0,
            b_plasma_toroidal_on_axis=5.0,
            nd_plasma_electrons_vol_avg=1.0e20,
            nd_plasma_fuel_ions_vol_avg=0.8e20,
            nd_plasma_ions_total_vol_avg=0.85e20,
            temp_plasma_electron_density_weighted_kev=15.0,
            temp_plasma_ion_density_weighted_kev=15.0,
            pden_alpha_total_vol_avg_mw=0.0,
            pden_plasma_alpha_vol_avg_mw=0.0,
            i_beta_fast_alpha=0,
            f_plasma_fuel_deuterium=0.5,
        )
        == 0.0
    )
