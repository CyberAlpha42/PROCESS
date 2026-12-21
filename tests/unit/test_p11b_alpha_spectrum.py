"""Tests for p-11B five-group alpha heating and relativistic Stix E_c."""

import numpy as np
import pytest
from scipy.integrate import quad

from process.core import constants
from process.core.input import INPUT_VARIABLES
from process.models.physics.alpha_slowing_down import (
    ELECTRON_REST_ENERGY_KEV,
    P11B_ALPHA_SPECTRUM_ENERGY_MEV,
    P11B_ALPHA_SPECTRUM_WEIGHT,
    RELATIVISTIC_THETA_MIN,
    STIX_TAYLOR_X_MAX,
    electron_drag_relativistic_factor,
    ion_heating_fraction_stix,
    mass_weighted_charge_factor,
    p11b_spectrum_ion_heating_fraction,
    relativistic_electron_slowing_down_time,
)
from process.models.physics.impurity_radiation import initialise_imprad
from process.models.physics.physics import (
    PlasmaBeta,
    alpha_birth_energy_j,
    calculate_alpha_critical_energy_kev,
    calculate_alpha_heating_fractions_stix,
)


E0_MONO_MEV = 2.894
E0_MONO_KEV = E0_MONO_MEV * 1.0e3


def _fi_stix_quad(birth_energy, critical_energy):
    x = birth_energy / critical_energy
    integral, _ = quad(
        lambda u: 1.0 / (1.0 + u**1.5),
        0.0,
        x,
        epsabs=1.0e-14,
        limit=200,
    )
    return integral / x


def _ehl3b_mass_weighted_charge(*, integer_masses: bool) -> float:
    n_proton = 9.0
    n_boron = 1.0
    n_electron = n_proton + 5.0 * n_boron
    if integer_masses:
        a_proton = 1.0
        a_boron = 11.0
    else:
        a_proton = constants.M_PROTON_AMU
        a_boron = constants.M_BORON11_AMU
    return (n_proton / a_proton + 25.0 * n_boron / a_boron) / n_electron


def _integer_mass_critical_energy_kev(temp_electron_kev: float) -> float:
    z_mw = _ehl3b_mass_weighted_charge(integer_masses=True)
    return 14.802 * 4.0 * temp_electron_kev * (z_mw ** (2.0 / 3.0))


def test_new_alpha_switches_registered():
    assert INPUT_VARIABLES["i_pb_alpha_spec"].choices == [0, 1]
    assert INPUT_VARIABLES["i_alpha_rel_ec"].choices == [0, 1]


def test_spectrum_weights_sum_to_one():
    assert P11B_ALPHA_SPECTRUM_WEIGHT.sum() == pytest.approx(1.0, abs=1.0e-15)
    assert len(P11B_ALPHA_SPECTRUM_ENERGY_MEV) == 5


def test_stix_analytic_matches_quadrature():
    x_values = np.logspace(-7.0, 1.0, 41)
    max_abs_err = 0.0
    for x in x_values:
        fi_analytic = ion_heating_fraction_stix(x, 1.0)
        fi_quad = _fi_stix_quad(x, 1.0)
        max_abs_err = max(max_abs_err, abs(fi_analytic - fi_quad))
    assert max_abs_err < 1.0e-8


def test_spectrum_jensen_below_monoenergetic_mean():
    for e_crit_mev in np.linspace(0.2, 20.0, 50):
        e_crit_kev = e_crit_mev * 1.0e3
        fi_spec = p11b_spectrum_ion_heating_fraction(e_crit_kev)
        fi_mono = ion_heating_fraction_stix(E0_MONO_KEV, e_crit_kev)
        assert fi_spec < fi_mono


def test_ehl3b_integer_mass_baseline():
    cases = (
        (140.0, 7.175, 0.9114, 0.8850),
        (70.0, 3.588, 0.7971, 0.7553),
        (46.7, 2.392, 0.6978, 0.6527),
    )
    for temp_e, e_crit_ref, fi_mono_ref, fi_spec_ref in cases:
        e_crit_kev = _integer_mass_critical_energy_kev(temp_e)
        fi_mono = ion_heating_fraction_stix(E0_MONO_KEV, e_crit_kev)
        fi_spec = p11b_spectrum_ion_heating_fraction(e_crit_kev)
        assert e_crit_kev / 1.0e3 == pytest.approx(e_crit_ref, abs=0.01)
        assert fi_mono == pytest.approx(fi_mono_ref, abs=0.003)
        assert fi_spec == pytest.approx(fi_spec_ref, abs=0.003)


def test_ehl3b_process_nist_mass_baseline():
    z_mw = _ehl3b_mass_weighted_charge(integer_masses=False)
    helper = mass_weighted_charge_factor(
        ion_density=[9.0, 1.0],
        ion_charge=[1.0, 5.0],
        ion_mass_amu=[constants.M_PROTON_AMU, constants.M_BORON11_AMU],
        electron_density=14.0,
    )
    assert helper == pytest.approx(z_mw, rel=1.0e-14)

    for temp_e in (140.0, 70.0, 46.7):
        e_crit_kev = calculate_alpha_critical_energy_kev(temp_e, z_mw)
        expected_ec = (
            14.8 * constants.M_ALPHA_AMU * temp_e * (z_mw ** (2.0 / 3.0))
        )
        assert e_crit_kev == pytest.approx(expected_ec, rel=1.0e-14)

        fe_mono, fi_mono = calculate_alpha_heating_fractions_stix(
            temp_e, constants.P_B11_ALPHA_ENERGY / constants.KILOELECTRON_VOLT, z_mw
        )
        fe_spec, fi_spec = calculate_alpha_heating_fractions_stix(
            temp_e,
            constants.P_B11_ALPHA_ENERGY / constants.KILOELECTRON_VOLT,
            z_mw,
            use_p11b_spectrum=True,
        )
        assert fe_mono + fi_mono == pytest.approx(1.0, abs=1.0e-15)
        assert fe_spec + fi_spec == pytest.approx(1.0, abs=1.0e-15)
        assert fi_spec < fi_mono
        assert e_crit_kev > 0.0


def _mean_inv_beta_mj_over_nr(theta: float) -> float:
    """Independent quadrature of <1/beta>_MJ / <1/beta>_NR."""

    def mj_moment(gamma):
        return gamma**2 * np.exp(-gamma / theta)

    def mj_norm(gamma):
        return gamma * np.sqrt(gamma * gamma - 1.0) * np.exp(-gamma / theta)

    moment, _ = quad(mj_moment, 1.0, np.inf, epsabs=1.0e-12, limit=500)
    norm, _ = quad(mj_norm, 1.0, np.inf, epsabs=1.0e-12, limit=500)
    inv_beta_nr = np.sqrt(2.0 / (np.pi * theta))
    return (moment / norm) / inv_beta_nr


def test_g_rel_matches_maxwell_juettner_quadrature():
    z_mw = _ehl3b_mass_weighted_charge(integer_masses=False)
    e_alpha_kev = constants.P_B11_ALPHA_ENERGY / constants.KILOELECTRON_VOLT
    references = (
        (70.0, 1.0314, 0.9796, -0.005),
        (140.0, 1.0814, 0.9492, None),
    )
    for temp_e, g_ref, ratio_ref, fi_delta in references:
        theta = temp_e / ELECTRON_REST_ENERGY_KEV
        g_quad = _mean_inv_beta_mj_over_nr(theta)
        g_code = electron_drag_relativistic_factor(temp_e)
        assert g_code == pytest.approx(g_quad, rel=1.0e-6)
        assert g_code == pytest.approx(g_ref, abs=5.0e-4)
        assert g_code > 1.0

        e_crit = calculate_alpha_critical_energy_kev(temp_e, z_mw)
        _, fi = calculate_alpha_heating_fractions_stix(temp_e, e_alpha_kev, z_mw)
        _, fi_rel = calculate_alpha_heating_fractions_stix(
            temp_e, e_alpha_kev, z_mw, relativistic=True
        )
        ratio = (e_crit * g_code ** (-2.0 / 3.0)) / e_crit
        assert ratio == pytest.approx(ratio_ref, abs=5.0e-4)
        assert fi_rel < fi
        if fi_delta is not None:
            assert fi_rel - fi == pytest.approx(fi_delta, abs=0.002)


def test_drag_factor_seams_finiteness_and_nan():
    theta = RELATIVISTIC_THETA_MIN
    temp = theta * ELECTRON_REST_ENERGY_KEV
    step = temp * 1.0e-6
    left = electron_drag_relativistic_factor(temp - step)
    right = electron_drag_relativistic_factor(temp + step)
    assert left == pytest.approx(right, rel=1.0e-9)
    slope_left = (
        electron_drag_relativistic_factor(temp - step)
        - electron_drag_relativistic_factor(temp - 2.0 * step)
    ) / step
    slope_right = (
        electron_drag_relativistic_factor(temp + 2.0 * step)
        - electron_drag_relativistic_factor(temp + step)
    ) / step
    assert slope_left == pytest.approx(slope_right, rel=1.0e-4)

    x0 = STIX_TAYLOR_X_MAX
    fi_taylor = 1.0 - 0.4 * x0**1.5
    fi_closed = ion_heating_fraction_stix(x0, 1.0)
    assert fi_closed == pytest.approx(fi_taylor, abs=1.0e-12)
    # df/dx = (1/(1+x^{3/2}) - f)/x. A raw difference across ~1e-8 is
    # smaller than the closed-form roundoff, so compare these slopes.
    d_taylor = -0.6 * np.sqrt(x0)
    d_closed = (1.0 / (1.0 + x0**1.5) - fi_closed) / x0
    assert d_closed == pytest.approx(d_taylor, rel=1.0e-3)

    for temp_e in (0.0, 0.1, 200.0):
        value = electron_drag_relativistic_factor(temp_e)
        assert np.isfinite(value)
        assert value > 0.0
    assert np.isnan(electron_drag_relativistic_factor(np.nan))
    array = electron_drag_relativistic_factor(np.array([70.0, np.nan, 0.0]))
    assert np.isfinite(array[0])
    assert np.isnan(array[1])
    assert array[2] == pytest.approx(1.0)


def test_default_switches_preserve_legacy_stix_split():
    z_mw = 0.75
    e_alpha_kev = constants.P_B11_ALPHA_ENERGY / constants.KILOELECTRON_VOLT
    temp_e = 80.0
    fe, fi = calculate_alpha_heating_fractions_stix(temp_e, e_alpha_kev, z_mw)
    e_crit = 14.8 * constants.M_ALPHA_AMU * temp_e * (z_mw ** (2.0 / 3.0))
    fi_legacy = ion_heating_fraction_stix(e_alpha_kev, e_crit)
    assert fi == pytest.approx(fi_legacy, rel=1.0e-14)
    assert fe + fi == pytest.approx(1.0, abs=1.0e-15)

    fe_dt, fi_dt = calculate_alpha_heating_fractions_stix(
        temp_e,
        constants.DT_ALPHA_ENERGY / constants.KILOELECTRON_VOLT,
        z_mw,
        use_p11b_spectrum=False,
        relativistic=False,
    )
    assert fe_dt + fi_dt == pytest.approx(1.0, abs=1.0e-15)


def test_unequal_coulomb_log_interface():
    equal = mass_weighted_charge_factor(
        ion_density=[9.0, 1.0],
        ion_charge=[1.0, 5.0],
        ion_mass_amu=[1.0, 11.0],
        electron_density=14.0,
    )
    unequal = mass_weighted_charge_factor(
        ion_density=[9.0, 1.0],
        ion_charge=[1.0, 5.0],
        ion_mass_amu=[1.0, 11.0],
        electron_density=14.0,
        coulomb_log_alpha_ion=[17.0, 17.0],
        coulomb_log_alpha_electron=17.0,
    )
    assert unequal == pytest.approx(equal, rel=1.0e-14)


def test_fast_alpha_beta_relativistic_uses_tau_and_ec():
    kwargs = dict(
        b_plasma_total=10.0,
        nd_plasma_electrons_vol_avg=2.0e20,
        temp_plasma_electron_density_weighted_kev=80.0,
        ion_electron_coulomb_log=18.0,
        n_charge_plasma_effective_mass_weighted_vol_avg=0.72,
        fusden_alpha_total_vol_avg=1.0e18,
        e_alpha_kev=constants.P_B11_ALPHA_ENERGY / constants.KILOELECTRON_VOLT,
        f_p_alpha_plasma_deposited=0.95,
        f_alpha_extracted=0.0,
    )
    beta_classical = PlasmaBeta.calculate_fast_alpha_beta_slowing_down(**kwargs)
    beta_rel = PlasmaBeta.calculate_fast_alpha_beta_slowing_down(
        **kwargs, i_alpha_rel_ec=1
    )
    assert beta_rel < beta_classical

    tau = 1.0
    tau_rel = relativistic_electron_slowing_down_time(tau, 80.0)
    g_rel = electron_drag_relativistic_factor(80.0)
    assert g_rel > 1.0
    assert tau_rel < tau
    assert tau_rel == pytest.approx(tau / g_rel, rel=1.0e-14)


@pytest.fixture
def physics(process_models):
    return process_models.physics


def _fast_alpha_beta_dt(physics):
    p = physics.data.physics
    return PlasmaBeta.fast_alpha_beta(
        b_plasma_poloidal_average=p.b_plasma_surface_poloidal_average,
        b_plasma_toroidal_on_axis=p.b_plasma_toroidal_on_axis,
        nd_plasma_electrons_vol_avg=p.nd_plasma_electrons_vol_avg,
        nd_plasma_fuel_ions_vol_avg=p.nd_plasma_fuel_ions_vol_avg,
        nd_plasma_ions_total_vol_avg=p.nd_plasma_ions_total_vol_avg,
        temp_plasma_electron_density_weighted_kev=(
            p.temp_plasma_electron_density_weighted_kev
        ),
        temp_plasma_ion_density_weighted_kev=(
            p.temp_plasma_ion_density_weighted_kev
        ),
        pden_alpha_total_vol_avg_mw=p.pden_alpha_total_vol_avg_mw,
        pden_plasma_alpha_vol_avg_mw=p.pden_plasma_alpha_vol_avg_mw,
        i_beta_fast_alpha=p.i_beta_fast_alpha,
        f_plasma_fuel_deuterium=p.f_plasma_fuel_deuterium,
    )


def _run_alpha_split(physics):
    physics.data.physics.first_call = 1
    physics.plasma_composition()
    return (
        physics.data.physics.f_alpha_electron,
        physics.data.physics.f_alpha_ion,
    )


def test_dt_switches_do_not_change_fenstermacher_or_fast_alpha_beta(physics):
    initialise_imprad(physics.data)
    physics.data.physics.f_plasma_fuel_deuterium = 0.5
    physics.data.physics.f_plasma_fuel_tritium = 0.5
    physics.data.physics.f_plasma_fuel_protium = 0.0
    physics.data.physics.f_plasma_fuel_boron11 = 0.0
    physics.data.physics.temp_plasma_electron_vol_avg_kev = 15.0
    physics.data.physics.b_plasma_toroidal_on_axis = 5.0
    physics.data.physics.b_plasma_surface_poloidal_average = 0.8
    physics.data.physics.i_alpha_split_model = 0
    physics.data.physics.i_pb_alpha_spec = 0
    physics.data.physics.i_alpha_rel_ec = 0

    fe_off, fi_off = _run_alpha_split(physics)
    physics.data.physics.temp_plasma_electron_density_weighted_kev = 12.0
    physics.data.physics.temp_plasma_ion_density_weighted_kev = 12.0
    physics.data.physics.pden_alpha_total_vol_avg_mw = 0.4
    physics.data.physics.pden_plasma_alpha_vol_avg_mw = 0.4
    beta_off = _fast_alpha_beta_dt(physics)
    assert beta_off != 0.0

    physics.data.physics.i_pb_alpha_spec = 1
    physics.data.physics.i_alpha_rel_ec = 1
    fe_on, fi_on = _run_alpha_split(physics)
    beta_on = _fast_alpha_beta_dt(physics)
    assert fe_on == pytest.approx(fe_off, abs=1.0e-15)
    assert fi_on == pytest.approx(fi_off, abs=1.0e-15)
    assert beta_on == pytest.approx(beta_off, rel=1.0e-15)


def test_dt_stix_does_not_use_p11b_spectrum(physics):
    initialise_imprad(physics.data)
    physics.data.physics.f_plasma_fuel_deuterium = 0.5
    physics.data.physics.f_plasma_fuel_tritium = 0.5
    physics.data.physics.f_plasma_fuel_protium = 0.0
    physics.data.physics.f_plasma_fuel_boron11 = 0.0
    physics.data.physics.i_alpha_split_model = 1
    physics.data.physics.i_pb_alpha_spec = 1
    physics.data.physics.i_alpha_rel_ec = 0
    fe, fi = _run_alpha_split(physics)

    z_mw = physics.data.physics.n_charge_plasma_effective_mass_weighted_vol_avg
    temp_e = physics.data.physics.temp_plasma_electron_vol_avg_kev
    pc = (1.0 + physics.data.physics.alphan) * (1.0 + physics.data.physics.alphat) / (
        1.0 + physics.data.physics.alphan + physics.data.physics.alphat
    )
    e_dt = alpha_birth_energy_j(0.0, 0.0, 0.5, 0.5) / constants.KILOELECTRON_VOLT
    _, fi_mono = calculate_alpha_heating_fractions_stix(
        temp_e * pc, e_dt, z_mw, use_p11b_spectrum=False
    )
    _, fi_spec = calculate_alpha_heating_fractions_stix(
        temp_e * pc, e_dt, z_mw, use_p11b_spectrum=True
    )
    assert fe + fi == pytest.approx(1.0, abs=1.0e-15)
    assert fi == pytest.approx(fi_mono, rel=1.0e-12)
    assert fi != pytest.approx(fi_spec, rel=1.0e-4)


def test_channeling_preserves_split_with_new_switches(physics):
    initialise_imprad(physics.data)
    physics.data.physics.f_plasma_fuel_deuterium = 0.0
    physics.data.physics.f_plasma_fuel_tritium = 0.0
    physics.data.physics.f_plasma_fuel_helium3 = 0.0
    physics.data.physics.f_plasma_fuel_protium = 0.9
    physics.data.physics.f_plasma_fuel_boron11 = 0.1
    physics.data.physics.i_alpha_split_model = 0
    physics.data.physics.i_pb_alpha_spec = 1
    physics.data.physics.i_alpha_rel_ec = 1
    physics.data.physics.f_alpha_channeled_ions = 0.05
    fe, fi = _run_alpha_split(physics)
    assert fe + fi == pytest.approx(1.0, abs=1.0e-15)
    assert 0.0 <= fi <= 1.0
    assert 0.0 <= fe <= 1.0
