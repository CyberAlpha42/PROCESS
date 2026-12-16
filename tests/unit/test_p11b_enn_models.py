"""Tests for Kurskiev 2022 ST scaling, p-11B reactivity multiplier, and Trubnikov synchrotron."""

from types import SimpleNamespace

import numpy as np
import pytest

from process.core.data_structure.base import DataStructure
from process.core.input import INPUT_VARIABLES
from process.data_structure.physics_variables import ConfinementTimeModel
from process.models.physics.confinement_time import PlasmaConfinementTime
from process.models.physics.fusion_reactions import PlasmaReactions
from process.models.physics.radiation_power import PlasmaRadiation


def test_enn_p11b_inputs_registered():
    assert ConfinementTimeModel.KURSKIEV_ST == 53
    assert 53 in INPUT_VARIABLES["i_confinement_time"].choices
    assert "f_p11b_reactivity_mult" in INPUT_VARIABLES
    assert "i_sync_rad_model" in INPUT_VARIABLES


def test_kurskiev_st_confinement_time_formula():
    ip_ma = 25.0
    bt_t = 4.0
    nbar19 = 15.0
    p_loss_mw = 200.0
    rmajor = 3.2
    kappa = 2.5

    expected = (
        0.066
        * (ip_ma**0.53)
        * (bt_t**1.05)
        * (nbar19**0.65)
        * (rmajor**2.66)
        * (kappa**0.78)
        * (p_loss_mw ** (-0.58))
    )
    actual = PlasmaConfinementTime.kurskiev_st_confinement_time(
        cur_plasma_ma=ip_ma,
        b_plasma_toroidal_on_axis=bt_t,
        nd_plasma_electron_line_19=nbar19,
        p_plasma_loss_mw=p_loss_mw,
        rmajor=rmajor,
        kappa_ipb=kappa,
    )
    assert actual == pytest.approx(expected, rel=1e-12)


def test_psync_trubnikov_formula_and_guards():
    ne_vol = 2.0e20
    te_vol = 55.0
    bt = 11.5
    rminor = 2.5
    kappa = 2.8
    rw = 0.95

    a_eff = rminor * np.sqrt(kappa)
    expected = (
        4.14e-7
        * (2.0**0.5)
        * (te_vol**2.5)
        * (bt**2.5)
        * ((1.0 - rw) ** 0.5)
        * (a_eff**-0.5)
        * (1.0 + 2.5 * te_vol / 511.0)
    )
    actual = PlasmaRadiation.psync_trubnikov(
        nd_plasma_electrons_vol_avg=ne_vol,
        temp_plasma_electron_vol_avg_kev=te_vol,
        b_plasma_toroidal_on_axis=bt,
        rminor=rminor,
        kappa=kappa,
        f_sync_reflect=rw,
    )
    assert actual == pytest.approx(expected, rel=1e-12)

    # Edge guards: Rw = 1.0 or non-positive inputs return 0.0
    assert PlasmaRadiation.psync_trubnikov(ne_vol, te_vol, bt, rminor, kappa, 1.0) == 0.0
    assert PlasmaRadiation.psync_trubnikov(0.0, te_vol, bt, rminor, kappa, rw) == 0.0
    assert PlasmaRadiation.psync_trubnikov(ne_vol, 0.0, bt, rminor, kappa, rw) == 0.0


def test_psync_trubnikov_profile_uniform_parabolic_and_guards():
    rho = np.linspace(0.0, 1.0, 401)
    dx = float(rho[1] - rho[0])
    ne_vol = 1.1666666666666667e20
    te_vol = 35.0
    bt = 4.0
    rminor = 3.2 / 1.7
    kappa = 2.5
    rw = 0.95

    # 1. Uniform profile reduces exactly to the 0D formula
    p_uniform = PlasmaRadiation.psync_trubnikov_profile(
        rho=rho,
        nd_electron_profile=np.full_like(rho, ne_vol),
        temp_electron_profile_kev=np.full_like(rho, te_vol),
        b_plasma_toroidal_on_axis=bt,
        rminor=rminor,
        kappa=kappa,
        f_sync_reflect=rw,
        profile_dx=dx,
    )
    p_0d = PlasmaRadiation.psync_trubnikov(ne_vol, te_vol, bt, rminor, kappa, rw)
    assert p_uniform == pytest.approx(p_0d, rel=1e-12)

    # 2. Parabolic profile matches closed-form radial integral (EHL-3B alpha=2,2)
    alphan = 2.0
    alphat = 2.0
    ne_prof = ne_vol * (1.0 + alphan) * ((1.0 - rho**2) ** alphan)
    te_prof = np.maximum(te_vol * (1.0 + alphat) * ((1.0 - rho**2) ** alphat), 1.0e-8)

    p_parab = PlasmaRadiation.psync_trubnikov_profile(
        rho=rho,
        nd_electron_profile=ne_prof,
        temp_electron_profile_kev=te_prof,
        b_plasma_toroidal_on_axis=bt,
        rminor=rminor,
        kappa=kappa,
        f_sync_reflect=rw,
        profile_dx=dx,
    )

    a_eff = rminor * np.sqrt(kappa)
    f_nonrel = ((1.0 + alphan) ** 0.5) * ((1.0 + alphat) ** 2.5) / (
        1.0 + 0.5 * alphan + 2.5 * alphat
    )
    f_rel = ((1.0 + alphan) ** 0.5) * ((1.0 + alphat) ** 3.5) / (
        1.0 + 0.5 * alphan + 3.5 * alphat
    )
    base = (
        4.14e-7
        * ((1.0e-20 * ne_vol) ** 0.5)
        * (te_vol**2.5)
        * (bt**2.5)
        * ((1.0 - rw) ** 0.5)
        * (a_eff**-0.5)
    )
    expected_parab = base * (f_nonrel + (2.5 * te_vol / 511.0) * f_rel)
    assert p_parab == pytest.approx(expected_parab, rel=1e-4)
    assert p_parab > 4.0 * p_0d

    # 3. Guards: Rw >= 1.0, non-positive geometry/field, or zero profiles -> 0.0
    assert (
        PlasmaRadiation.psync_trubnikov_profile(
            rho, ne_prof, te_prof, bt, rminor, kappa, 1.0, dx
        )
        == 0.0
    )
    assert (
        PlasmaRadiation.psync_trubnikov_profile(
            rho, ne_prof, te_prof, 0.0, rminor, kappa, rw, dx
        )
        == 0.0
    )
    assert (
        PlasmaRadiation.psync_trubnikov_profile(
            rho, np.zeros_like(rho), te_prof, bt, rminor, kappa, rw, dx
        )
        == 0.0
    )


def test_plasma_radiation_uses_trubnikov_profile_integration():
    data = DataStructure()
    data.physics.n_plasma_profile_elements = 201
    data.physics.nd_plasma_electrons_vol_avg = 1.5e20
    data.physics.nd_plasma_boron11_vol_avg = 0.0
    data.physics.temp_plasma_electron_vol_avg_kev = 40.0
    data.impurity_radiation.f_nd_impurity_electrons[:] = 0.0

    rho = np.linspace(0.0, 1.0, 201)
    dx = float(rho[1] - rho[0])

    flat_profile = SimpleNamespace(
        neprofile=SimpleNamespace(
            profile_x=rho, profile_dx=dx, profile_y=np.full_like(rho, 1.5e20)
        ),
        teprofile=SimpleNamespace(
            profile_x=rho, profile_dx=dx, profile_y=np.full_like(rho, 40.0)
        ),
    )
    peaked_profile = SimpleNamespace(
        neprofile=SimpleNamespace(
            profile_x=rho,
            profile_dx=dx,
            profile_y=1.5e20 * 3.0 * ((1.0 - rho**2) ** 2),
        ),
        teprofile=SimpleNamespace(
            profile_x=rho,
            profile_dx=dx,
            profile_y=np.maximum(40.0 * 3.0 * ((1.0 - rho**2) ** 2), 1.0e-8),
        ),
    )

    rad_flat = PlasmaRadiation(plasma_profile=flat_profile, data_structure=data)
    rad_peaked = PlasmaRadiation(plasma_profile=peaked_profile, data_structure=data)

    common = dict(
        nd_plasma_electron_on_axis=1.5e20,
        rminor=1.88,
        b_plasma_toroidal_on_axis=4.0,
        aspect=1.7,
        alphan=2.0,
        alphat=2.0,
        tbeta=2.0,
        temp_plasma_electron_on_axis_kev=120.0,
        f_sync_reflect=0.95,
        rmajor=3.2,
        kappa=2.5,
        vol_plasma=476.5,
        i_sync_rad_model=1,
        nd_plasma_electrons_vol_avg=1.5e20,
        temp_plasma_electron_vol_avg_kev=40.0,
    )
    out_flat = rad_flat.calculate_radiation_powers(**common)
    out_peaked = rad_peaked.calculate_radiation_powers(**common)

    expected_flat = PlasmaRadiation.psync_trubnikov(1.5e20, 40.0, 4.0, 1.88, 2.5, 0.95)
    assert out_flat.pden_plasma_sync_vol_avg_mw == pytest.approx(expected_flat, rel=1e-12)
    assert out_peaked.pden_plasma_sync_vol_avg_mw > 4.0 * out_flat.pden_plasma_sync_vol_avg_mw


def test_p11b_reactivity_multiplier_scales_linearly():
    data = DataStructure()
    data.physics.nd_plasma_electrons_vol_avg = 2.0e20
    data.physics.nd_plasma_protons_vol_avg = 1.0e20
    data.physics.nd_plasma_boron11_vol_avg = 0.2e20
    data.physics.temp_plasma_electron_vol_avg_kev = 80.0
    data.physics.temp_plasma_ion_vol_avg_kev = 200.0
    data.physics.f_temp_plasma_ion_electron = 0.0

    rho = np.linspace(0.0, 1.0, 51)
    profile = SimpleNamespace(
        neprofile=SimpleNamespace(
            profile_x=rho,
            profile_dx=float(rho[1] - rho[0]),
            profile_y=np.full_like(rho, 2.0e20),
        ),
        tiprofile=SimpleNamespace(
            profile_y=np.full_like(rho, 200.0),
        ),
    )

    reactions = PlasmaReactions(profile)
    reactions.data = data

    data.physics.f_p11b_reactivity_mult = 1.0
    reactions.p11b_reaction()
    p1 = reactions.p11b_power_density
    r1 = reactions.p11b_alpha_rate_density
    assert p1 > 0.0

    data.physics.f_p11b_reactivity_mult = 2.5
    reactions.p11b_reaction()
    assert reactions.p11b_power_density == pytest.approx(2.5 * p1, rel=1e-12)
    assert reactions.p11b_alpha_rate_density == pytest.approx(2.5 * r1, rel=1e-12)


def test_zero_pedestal_separatrix_density_guards():
    from process.models.physics.bootstrap_current import PlasmaBootstrapCurrent
    from process.models.physics.scrape_off_layer import ScrapeOffLayer

    assert (
        ScrapeOffLayer.calculate_scarabosio2015_power_spreading_factor(
            p_plasma_separatrix_mw=50.0,
            b_plasma_surface_poloidal_average=1.0,
            nd_plasma_separatrix_electron_19=0.0,
            rmajor=3.2,
        )
        == 0.0
    )
    assert (
        PlasmaBootstrapCurrent.bootstrap_fraction_sugiyama_h_mode(
            eps=0.5,
            beta_poloidal=1.0,
            alphan=2.0,
            alphat=2.0,
            tbeta=2.0,
            zeff=2.4,
            q95=5.0,
            q0=2.0,
            radius_plasma_pedestal_density_norm=1.0,
            nd_plasma_pedestal_electron=0.0,
            n_greenwald=1.0e20,
            temp_plasma_pedestal_electron_kev=0.0,
        )
        == 0.0
    )
