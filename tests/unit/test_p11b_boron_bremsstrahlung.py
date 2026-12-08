"""Tests for Boron-11 and relativistic e-e bremsstrahlung radiation in p-11B plasmas."""

import numpy as np
import pytest

from process.models.physics.impurity_radiation import (
    BREMSSTRAHLUNG_COEFF_W_M3_KEV05,
    ELECTRON_REST_ENERGY_KEV,
    calculate_boron11_bremsstrahlung_power_density,
)


def test_zero_boron_returns_zero_for_dt_regression():
    ne = np.array([1.0e20, 2.0e20])
    te = np.array([15.0, 80.0])
    p_b11, p_ee = calculate_boron11_bremsstrahlung_power_density(ne, te, 0.0)
    assert np.all(p_b11 == 0.0)
    assert np.all(p_ee == 0.0)


def test_boron11_and_ee_bremsstrahlung_analytic_values():
    ne = np.array([2.0e20])
    te = np.array([55.0])
    f_b11 = 0.1  # n_B / n_e = 0.1 -> B5+ contributes Z^2 * f_B = 2.5 to Z_eff

    p_b11, p_ee = calculate_boron11_bremsstrahlung_power_density(ne, te, f_b11)

    t = 55.0 / ELECTRON_REST_ENERGY_KEV
    base = BREMSSTRAHLUNG_COEFF_W_M3_KEV05 * (2.0e20**2) * np.sqrt(55.0)
    expected_b11 = base * 2.5 * (1.0 + 0.7936 * t + 1.874 * t**2)
    expected_ee = base * (3.0 / np.sqrt(2.0)) * t * (1.0 + 1.1 * t + t**2 - 1.25 * t**2.5)

    assert p_b11[0] == pytest.approx(expected_b11, rel=1e-12)
    assert p_ee[0] == pytest.approx(expected_ee, rel=1e-12)
    # At Te=55 keV, ne=2e20, B5+ e-i brem should be ~0.43 MW/m^3 and e-e ~0.04 MW/m^3.
    assert 0.35e6 < p_b11[0] < 0.55e6
    assert 0.03e6 < p_ee[0] < 0.06e6


def test_boron11_bremsstrahlung_scales_linearly_with_fb_and_quadratically_with_ne():
    ne = np.array([1.0e20])
    te = np.array([100.0])
    p1, ee1 = calculate_boron11_bremsstrahlung_power_density(ne, te, 0.05)
    p2, ee2 = calculate_boron11_bremsstrahlung_power_density(ne, te, 0.10)
    p3, ee3 = calculate_boron11_bremsstrahlung_power_density(2.0 * ne, te, 0.10)

    assert p2[0] == pytest.approx(2.0 * p1[0], rel=1e-12)
    assert ee2[0] == pytest.approx(ee1[0], rel=1e-12)
    assert p3[0] == pytest.approx(4.0 * p2[0], rel=1e-12)
    assert ee3[0] == pytest.approx(4.0 * ee2[0], rel=1e-12)
