"""Unit tests for profile-averaged ion-electron equilibration power density."""

import numpy as np
import pytest

from process.models.physics.physics import (
    ION_ELECTRON_EQUILIBRATION_COEFF,
    calculate_ion_electron_equilibration_power_density,
    rether,
)
from process.models.physics.profiles import (
    DensityProfilePedestalType,
    PlasmaProfileShapeType,
)


def _configure_common_plasma(physics, *, ne_avg=7.5e19, te_avg=12.0, ti_avg=13.0):
    physics.n_plasma_profile_elements = 501
    physics.nd_plasma_electrons_vol_avg = ne_avg
    physics.nd_plasma_ions_total_vol_avg = ne_avg
    physics.nd_plasma_fuel_ions_vol_avg = ne_avg
    physics.temp_plasma_electron_vol_avg_kev = te_avg
    physics.temp_plasma_ion_vol_avg_kev = ti_avg
    physics.f_temp_plasma_ion_electron = 0.0
    physics.i_nd_plasma_pedestal_separatrix = DensityProfilePedestalType.USER_INPUT
    physics.plasma_current = 15.0e6
    physics.a_plasma_poloidal = 2.0
    physics.dlamie = 17.81065204
    physics.n_charge_plasma_effective_mass_weighted_vol_avg = 0.43258985


def test_uniform_profile_matches_local_spitzer_and_sign():
    rho = np.linspace(0.0, 1.0, 201)
    ne = np.full_like(rho, 1.5e20)
    te = np.full_like(rho, 60.0)
    ti = np.full_like(rho, 150.0)
    dlamie = 20.0
    zeffm = 1.8

    p_pos = calculate_ion_electron_equilibration_power_density(
        rho=rho,
        nd_electron_profile=ne,
        temp_electron_profile_kev=te,
        temp_ion_profile_kev=ti,
        dlamie=dlamie,
        n_charge_plasma_effective_mass_weighted_vol_avg=zeffm,
    )
    expected = (
        ION_ELECTRON_EQUILIBRATION_COEFF
        * dlamie
        * (1.5e20**2)
        * zeffm
        * (150.0 - 60.0)
        / (60.0**1.5)
    )
    assert p_pos == pytest.approx(expected, rel=1e-12)

    p_zero = calculate_ion_electron_equilibration_power_density(
        rho=rho,
        nd_electron_profile=ne,
        temp_electron_profile_kev=te,
        temp_ion_profile_kev=te,
        dlamie=dlamie,
        n_charge_plasma_effective_mass_weighted_vol_avg=zeffm,
    )
    assert p_zero == 0.0

    p_neg = calculate_ion_electron_equilibration_power_density(
        rho=rho,
        nd_electron_profile=ne,
        temp_electron_profile_kev=ti,
        temp_ion_profile_kev=te,
        dlamie=dlamie,
        n_charge_plasma_effective_mass_weighted_vol_avg=zeffm,
    )
    assert p_neg < 0.0


def test_parabolic_profile_matches_legacy_rether(process_models):
    profile = process_models.plasma_profile
    physics = profile.data.physics
    _configure_common_plasma(physics)

    physics.i_plasma_pedestal = PlasmaProfileShapeType.PARABOLIC_PROFILE
    physics.alphan = 1.0
    physics.alphat = 1.45
    physics.tbeta = 2.0
    physics.radius_plasma_pedestal_density_norm = 1.0
    physics.radius_plasma_pedestal_temp_norm = 1.0
    physics.nd_plasma_pedestal_electron = 0.0
    physics.nd_plasma_separatrix_electron = 0.0
    physics.temp_plasma_pedestal_electron_kev = 0.0
    physics.temp_plasma_separatrix_electron_kev = 0.0
    physics.temp_plasma_pedestal_ion_kev = 0.0
    physics.temp_plasma_separatrix_ion_kev = 0.0

    profile.run()

    p_profile = calculate_ion_electron_equilibration_power_density(
        rho=profile.neprofile.profile_x,
        nd_electron_profile=profile.neprofile.profile_y,
        temp_electron_profile_kev=profile.teprofile.profile_y,
        temp_ion_profile_kev=profile.tiprofile.profile_y,
        dlamie=physics.dlamie,
        n_charge_plasma_effective_mass_weighted_vol_avg=physics.n_charge_plasma_effective_mass_weighted_vol_avg,
        profile_dx=profile.neprofile.profile_dx,
    )
    p_analytic = rether(
        physics.alphan,
        physics.alphat,
        physics.nd_plasma_electrons_vol_avg,
        physics.dlamie,
        physics.temp_plasma_electron_vol_avg_kev,
        physics.temp_plasma_ion_vol_avg_kev,
        physics.n_charge_plasma_effective_mass_weighted_vol_avg,
    )
    assert p_profile == pytest.approx(p_analytic, rel=1e-4)


def test_pedestal_profile_follows_shape_and_tbeta(process_models):
    profile = process_models.plasma_profile
    physics = profile.data.physics
    _configure_common_plasma(physics, ne_avg=1.0e20, te_avg=60.0, ti_avg=150.0)

    physics.i_plasma_pedestal = PlasmaProfileShapeType.PEDESTAL_PROFILE
    physics.alphan = 1.0
    physics.alphat = 1.45
    physics.radius_plasma_pedestal_density_norm = 0.94
    physics.radius_plasma_pedestal_temp_norm = 0.94
    physics.nd_plasma_pedestal_electron = 0.6e20
    physics.nd_plasma_separatrix_electron = 0.2e20
    physics.temp_plasma_pedestal_electron_kev = 25.0
    physics.temp_plasma_separatrix_electron_kev = 1.0

    p_legacy = rether(
        physics.alphan,
        physics.alphat,
        physics.nd_plasma_electrons_vol_avg,
        physics.dlamie,
        physics.temp_plasma_electron_vol_avg_kev,
        physics.temp_plasma_ion_vol_avg_kev,
        physics.n_charge_plasma_effective_mass_weighted_vol_avg,
    )

    physics.tbeta = 2.0
    profile.run()
    p_ped_tbeta2 = calculate_ion_electron_equilibration_power_density(
        rho=profile.neprofile.profile_x,
        nd_electron_profile=profile.neprofile.profile_y,
        temp_electron_profile_kev=profile.teprofile.profile_y,
        temp_ion_profile_kev=profile.tiprofile.profile_y,
        dlamie=physics.dlamie,
        n_charge_plasma_effective_mass_weighted_vol_avg=physics.n_charge_plasma_effective_mass_weighted_vol_avg,
        profile_dx=profile.neprofile.profile_dx,
    )

    # Pedestal profile with same vol-avg ne/Te/Ti and alphan/alphat differs from parabolic rether
    assert p_ped_tbeta2 > 0.0
    assert not np.isclose(p_ped_tbeta2, p_legacy, rtol=1e-2)

    # Changing tbeta changes the temperature profile and therefore equilibration power
    physics.tbeta = 1.2
    profile.run()
    p_ped_tbeta12 = calculate_ion_electron_equilibration_power_density(
        rho=profile.neprofile.profile_x,
        nd_electron_profile=profile.neprofile.profile_y,
        temp_electron_profile_kev=profile.teprofile.profile_y,
        temp_ion_profile_kev=profile.tiprofile.profile_y,
        dlamie=physics.dlamie,
        n_charge_plasma_effective_mass_weighted_vol_avg=physics.n_charge_plasma_effective_mass_weighted_vol_avg,
        profile_dx=profile.neprofile.profile_dx,
    )
    assert p_ped_tbeta12 > 0.0
    assert not np.isclose(p_ped_tbeta12, p_ped_tbeta2, rtol=1e-3)

    # Changing pedestal height also updates equilibration power
    physics.temp_plasma_pedestal_electron_kev = 10.0
    profile.run()
    p_ped_low = calculate_ion_electron_equilibration_power_density(
        rho=profile.neprofile.profile_x,
        nd_electron_profile=profile.neprofile.profile_y,
        temp_electron_profile_kev=profile.teprofile.profile_y,
        temp_ion_profile_kev=profile.tiprofile.profile_y,
        dlamie=physics.dlamie,
        n_charge_plasma_effective_mass_weighted_vol_avg=physics.n_charge_plasma_effective_mass_weighted_vol_avg,
        profile_dx=profile.neprofile.profile_dx,
    )
    assert p_ped_low > 0.0
    assert not np.isclose(p_ped_low, p_ped_tbeta12, rtol=1e-3)


def test_pedestal_profile_avoids_parabolic_pole(process_models):
    """At 2*alphan - 0.5*alphat + 1 == 0, legacy rether divides by zero, whereas
    a finite-separatrix pedestal profile integrates smoothly to a finite value."""
    profile = process_models.plasma_profile
    physics = profile.data.physics
    _configure_common_plasma(physics, ne_avg=1.0e20, te_avg=40.0, ti_avg=80.0)

    physics.i_plasma_pedestal = PlasmaProfileShapeType.PEDESTAL_PROFILE
    physics.alphan = 0.5
    physics.alphat = 4.0  # 2*0.5 - 0.5*4.0 + 1 == 0
    physics.tbeta = 2.0
    physics.radius_plasma_pedestal_density_norm = 0.94
    physics.radius_plasma_pedestal_temp_norm = 0.94
    physics.nd_plasma_pedestal_electron = 0.6e20
    physics.nd_plasma_separatrix_electron = 0.2e20
    physics.temp_plasma_pedestal_electron_kev = 15.0
    physics.temp_plasma_separatrix_electron_kev = 0.5

    profile.run()
    p_ped = calculate_ion_electron_equilibration_power_density(
        rho=profile.neprofile.profile_x,
        nd_electron_profile=profile.neprofile.profile_y,
        temp_electron_profile_kev=profile.teprofile.profile_y,
        temp_ion_profile_kev=profile.tiprofile.profile_y,
        dlamie=physics.dlamie,
        n_charge_plasma_effective_mass_weighted_vol_avg=physics.n_charge_plasma_effective_mass_weighted_vol_avg,
        profile_dx=profile.neprofile.profile_dx,
    )
    assert np.isfinite(p_ped)
    assert p_ped > 0.0


def test_parabolic_floor_and_zero_boundary_guards():
    rho = np.linspace(0.0, 1.0, 501)
    dx = rho[1] - rho[0]

    # Flat density (alphan=0) + parabolic Te with 1e-8 keV floor at rho=1
    ne_flat = np.full_like(rho, 7.5e19)
    te_parab = np.maximum(12.0 * 2.0 * (1.0 - rho**2), 1.0e-8)
    ti_parab = te_parab * (13.0 / 12.0)

    p_flat = calculate_ion_electron_equilibration_power_density(
        rho=rho,
        nd_electron_profile=ne_flat,
        temp_electron_profile_kev=te_parab,
        temp_ion_profile_kev=ti_parab,
        dlamie=17.81065204,
        n_charge_plasma_effective_mass_weighted_vol_avg=0.43258985,
        profile_dx=dx,
    )
    p_ana = rether(0.0, 1.0, 7.5e19, 17.81065204, 12.0, 13.0, 0.43258985)
    assert np.isfinite(p_flat)
    assert p_flat == pytest.approx(p_ana, rel=0.05)

    # Explicit zero temperature and zero density at boundary must stay finite
    te_zero_edge = te_parab.copy()
    te_zero_edge[-1] = 0.0
    ne_zero_edge = ne_flat.copy()
    ne_zero_edge[-1] = 0.0
    p_zero = calculate_ion_electron_equilibration_power_density(
        rho=rho,
        nd_electron_profile=ne_zero_edge,
        temp_electron_profile_kev=te_zero_edge,
        temp_ion_profile_kev=ti_parab,
        dlamie=17.81065204,
        n_charge_plasma_effective_mass_weighted_vol_avg=0.43258985,
        profile_dx=dx,
    )
    assert np.isfinite(p_zero)
    assert p_zero == pytest.approx(p_flat, rel=1e-12)
