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
