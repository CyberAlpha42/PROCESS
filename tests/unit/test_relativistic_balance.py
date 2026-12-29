"""Regression checks for optional relativistic thermal balance models."""

import numpy as np
import pytest
from scipy.integrate import quad

from process.core.exceptions import ProcessValueError
from process.models.physics import impurity_radiation as rad
from process.models.physics.physics import (
    calculate_ion_electron_equilibration_power_density as exchange,
)
from process.models.physics.relativistic import electron_energy_factor, model_warnings


@pytest.mark.parametrize("te", [0.01, 0.0511, 35, 100, 300, 500])
def test_energy_moment(te):
    # Integrate in units of kinetic energy / temperature.
    def weight(u):
        y = u * te / 511
        return (1 + y) * np.sqrt(u * (2 + y)) * np.exp(-u)

    mean = quad(lambda u: u * weight(u), 0, np.inf)[0] / quad(weight, 0, np.inf)[0]
    assert electron_energy_factor(te) == pytest.approx(mean / 1.5, abs=1e-9)
    assert electron_energy_factor(0) == 1


def test_exchange_sign_and_local_log():
    rho = np.linspace(0, 1, 11)
    te = np.full_like(rho, 100)
    ne = np.full_like(rho, 1e20)
    log = 31.3 - np.log(1e20) / 2 + np.log(1e5)
    base = exchange(rho, ne, te, 1.5 * te, log, 1)
    rel = exchange(rho, ne, te, 1.5 * te, log, 1, i_ie_exchange_model=1)
    assert rel > base > 0
    assert exchange(rho, ne, te, te, log, 1, i_ie_exchange_model=1) == 0
    assert exchange(
        rho, ne, te, 0.5 * te, 0, 1, i_ie_exchange_model=1, i_ie_coulomb_log_model=1
    ) == pytest.approx(-rel)


def test_partial_selection_warns_without_overriding(process_models):
    p = process_models.physics.data.physics
    assert not model_warnings(p)
    p.i_ie_exchange_model = 1
    assert "i_electron_thermal_energy_model=0" in model_warnings(p)[0]
    assert p.i_ie_exchange_model == 1 and p.i_electron_thermal_energy_model == 0
    p.f_plasma_fuel_boron11 = 0.1
    p.i_electron_thermal_energy_model = p.i_relativistic_transport_model = 1
    p.i_brems_model = 1
    assert "i_alpha_rel_ec=0" in model_warnings(p)[0]
    p.i_alpha_rel_ec = 1
    assert not model_warnings(p)
    p.i_relativistic_transport_model = 2
    assert model_warnings(p)


@pytest.mark.parametrize("boron", [0, 0.05])
def test_brems_residual_and_single_ee(process_models, monkeypatch, boron):
    model = process_models.physics
    data = model.data
    p = data.physics
    imp = data.impurity_radiation
    p.i_brems_model = 1
    p.n_plasma_profile_elements = 11
    p.nd_plasma_electrons_vol_avg = 1e20
    p.nd_plasma_boron11_vol_avg = boron * 1e20
    p.vol_plasma = 1
    imp.radius_plasma_core_norm = 0.5
    imp.f_p_plasma_core_rad_reduction = 0.2
    imp.f_nd_impurity_electrons[:] = 0
    imp.f_nd_impurity_electrons[:2] = [0.6, 0.1]
    profile = model.plasma_profile
    ne = profile.neprofile
    ne.profile_x = np.linspace(0, 1, 11)
    ne.profile_dx = 0.1
    ne.profile_y = np.full(11, 1e20)
    profile.teprofile.profile_y = np.full(11, 100.0)
    classical, ei, ee = rad.bremsstrahlung_components(
        ne.profile_y, profile.teprofile.profile_y, 1
    )
    monkeypatch.setattr(rad, "calculate_average_charge_at_temp", lambda i, *_: i + 1)
    monkeypatch.setattr(
        rad, "calculate_impurity_radiation_power_density",
        lambda i, *_: 0.6 * classical + 100 if i == 0 else 0.3 * classical,
    )
    radiation = rad.ImpurityRadiation(profile, data)
    radiation.calculate_imprad()
    expected = ei * (1 + 25 * boron) + ee
    assert p.p_plasma_brems_mw == pytest.approx(expected[0] * 1e-6)
    np.testing.assert_allclose(radiation.pden_impurity_radiation_profile, expected + 100)
    assert radiation.pden_impurity_core_rad_reduced_profile[0] == pytest.approx(
        expected[0] + 20
    )
    radiation.calculate_imprad()
    assert p.p_plasma_brems_mw == pytest.approx(expected[0] * 1e-6)


@pytest.mark.parametrize("transport", [0, 1, 2])
def test_global_conversion_and_shares(process_models, transport):
    model = process_models.physics
    p = model.data.physics
    p.i_rad_loss = 0
    p.tauee_in = 2
    p.p_plasma_ohmic_mw = 0
    p.pden_plasma_rad_vol_avg_mw = 0.04
    p.i_confinement_power_basis = 1
    p.i_relativistic_transport_model = transport
    p.i_electron_thermal_energy_model = 1
    p.e_electron_classical = 100e6
    p.e_electron_mj = 120e6

    def solve():
        return model.confinement.calculate_confinement_time(
            m_fuel_amu=2.5, p_alpha_total_mw=0, aspect=2,
            b_plasma_toroidal_on_axis=5, nd_plasma_electrons_vol_avg=8e19,
            nd_plasma_electron_line=9e19, eps=0.5, hfact=1, i_confinement_time=0,
            i_plasma_ignited=0, kappa=1.8, kappa95=1.6, p_non_alpha_charged_mw=0,
            p_hcd_injected_total_mw=100, plasma_current=15e6,
            pden_plasma_core_rad_reduced_vol_avg_mw=0.02, rmajor=8, rminor=4,
            temp_plasma_electron_density_weighted_kev=12, q95=3.5, qstar=3,
            vol_plasma=1000, zeff=2, eden_plasma_electrons_thermal_vol_avg=120e3,
            eden_plasma_ions_thermal_vol_avg=100e3,
        )

    result = solve()
    assert result.p_plasma_loss_mw == 100
    assert result.hfact_full_radiation == pytest.approx(1)
    assert result.hfact_no_radiation == pytest.approx(100 / 60)
    pe = result.pden_electron_transport_loss_mw * 1000
    pi = result.pden_ion_transport_loss_mw * 1000
    assert pe / pi == pytest.approx(1.2 if transport else 1)
    assert pe + pi == pytest.approx(66 if transport == 1 else 60)
    p.pden_plasma_rad_vol_avg_mw = 0.1
    with pytest.raises(ProcessValueError, match="positive absorbed power"):
        solve()


def test_energy_profiles_independent_ion_temperature(process_models):
    model = process_models.physics
    p = model.data.physics
    profile = model.plasma_profile
    p.vol_plasma = 10
    p.nd_plasma_ions_total_vol_avg = p.nd_plasma_electrons_vol_avg = 1e20
    p.f_temp_plasma_ion_electron = 0
    p.i_electron_thermal_energy_model = 1
    for curve, value in (
        (profile.neprofile, 1e20),
        (profile.teprofile, 100),
        (profile.tiprofile, 150),
    ):
        curve.profile_y = np.full(11, value)
        curve.profile_x = np.linspace(0, 1, 11)
        curve.profile_dx = 0.1
    p.eden_plasma_electrons_thermal_vol_avg, p.e_plasma_electrons_thermal = (
        model.calaculate_stored_thermal_energy(10, 1e20, 100)
    )
    model.apply_electron_energy_model()
    model.calculate_stored_thermal_energy_profiles()
    assert p.e_electron_mj / p.e_electron_classical == pytest.approx(
        electron_energy_factor(100)
    )
    np.testing.assert_allclose(
        p.eden_plasma_electrons_thermal_profile, p.e_electron_mj / 10
    )
    np.testing.assert_allclose(
        p.eden_plasma_ions_thermal_profile, 1.5 * p.e_electron_classical / 10
    )
