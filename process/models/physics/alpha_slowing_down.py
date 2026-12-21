"""Classical Stix alpha slowing-down split and p-11B spectrum weighting.

The ion heating fraction follows the analytic Stix integral for a
monoenergetic fast ion. p-11B alphas are represented either by the
legacy mean birth energy or by a precomputed five-group spectrum.
Relativistic electron drag uses the Maxwell-Juettner factor of
Stepney & Guilbert (1983) and Gould (1982). It is C1-matched to a
low-temperature expansion. The factor is greater than one: relativity
caps the electron speed at c and therefore strengthens the drag.

Units
-----
Energies passed to a single function must share units (keV or MeV).
Electron temperature is in keV. Densities are in m^-3.

References
----------
T. H. Stix, Plasma Physics 14, 367 (1972).
S. Stave et al., Physics Letters B 696, 26 (2011).
M. H. Sikora and H. R. Weller, Journal of Fusion Energy 35, 538 (2016).
S. Stepney and P. W. Guilbert, Monthly Notices of the RAS 204, 1269 (1983).
R. J. Gould, Astrophysical Journal 254, 755 (1982).
"""

from __future__ import annotations

import numpy as np
from scipy.special import kve

ELECTRON_REST_ENERGY_KEV = 511.0
"""Electron rest energy m_e c^2 [keV]."""

P11B_ALPHA_SPECTRUM_ENERGY_MEV = np.array(
    [0.560, 1.505, 2.527, 3.547, 4.551], dtype=float
)
"""Five-group p-11B alpha birth energies [MeV]."""

P11B_ALPHA_SPECTRUM_WEIGHT = np.array(
    [0.0235, 0.0865, 0.1502, 0.3880, 0.3518], dtype=float
)
"""Power weights for ``P11B_ALPHA_SPECTRUM_ENERGY_MEV``; sum to 1."""

STIX_TAYLOR_X_MAX = 1.0e-6
"""Use the low-x Taylor expansion of f_i below this E_0 / E_c."""

RELATIVISTIC_THETA_MIN = 1.0e-4
"""Below this T_e / 511 keV, use the smooth non-relativistic expansion."""


def _as_float_or_array(value: np.ndarray, scalar: bool):
    if scalar:
        return float(np.asarray(value).reshape(-1)[0])
    return value


def ion_heating_fraction_stix(birth_energy, critical_energy):
    """Return the Stix ion heating fraction f_i(E_0; E_c).

    Parameters
    ----------
    birth_energy :
        Fast-ion birth energy E_0. Same units as ``critical_energy``.
    critical_energy :
        Stix critical energy E_c. Same units as ``birth_energy``.

    Returns
    -------
    :
        Ion heating fraction. Electron fraction is ``1 - f_i``.

    Notes
    -----
    With x = E_0 / E_c and u = sqrt(x),

        f_i = (1/x) * [ (1/3) ln((u^2 - u + 1)/(u + 1)^2)
                        + (2/sqrt(3)) (arctan((2u - 1)/sqrt(3)) + pi/6) ]

    The two closed-form terms are evaluated as
    ``(log1p(-u + u^2) - 2 log1p(u)) / 3`` and
    ``arctan2(sqrt(3) u, 2 - u)``. Both are identities for u >= 0 and
    avoid cancelling O(u) contributions before dividing by x.
    For x < 1e-6 the Taylor expansion f_i ≈ 1 - (2/5) x^{3/2} is used
    so that f_i and its first derivative remain finite and C1.

    References
    ----------
    T. H. Stix, Plasma Physics 14, 367 (1972).
    """
    birth = np.asarray(birth_energy, dtype=float)
    crit = np.asarray(critical_energy, dtype=float)
    scalar = birth.ndim == 0 and crit.ndim == 0
    birth, crit = np.broadcast_arrays(birth, crit)

    fi = np.ones_like(birth, dtype=float)
    valid_birth = birth > 0.0
    valid_crit = crit > 0.0
    slowing = valid_birth & valid_crit

    x = np.zeros_like(birth, dtype=float)
    np.divide(birth, crit, out=x, where=slowing)

    taylor = 1.0 - 0.4 * np.power(np.maximum(x, 0.0), 1.5)
    u = np.sqrt(np.maximum(x, 0.0))
    analytic = np.zeros_like(birth, dtype=float)
    use_analytic = slowing & (x >= STIX_TAYLOR_X_MAX)
    if np.any(use_analytic):
        u_a = u[use_analytic]
        x_a = x[use_analytic]
        analytic[use_analytic] = (
            (np.log1p(-u_a + u_a * u_a) - 2.0 * np.log1p(u_a)) / 3.0
            + (2.0 / np.sqrt(3.0))
            * np.arctan2(np.sqrt(3.0) * u_a, 2.0 - u_a)
        ) / x_a

    fi = np.where(~valid_birth, 1.0, fi)
    fi = np.where(valid_birth & ~valid_crit, 0.0, fi)
    fi = np.where(slowing & (x < STIX_TAYLOR_X_MAX), taylor, fi)
    fi = np.where(use_analytic, analytic, fi)
    return _as_float_or_array(fi, scalar)


def electron_drag_relativistic_factor(temp_electron_kev):
    """Return the Maxwell-Juettner electron-drag factor g_rel(theta_e).

    Parameters
    ----------
    temp_electron_kev :
        Electron temperature T_e [keV].

    Returns
    -------
    :
        Dimensionless factor g_rel. Classical drag is recovered as
        g_rel -> 1 when T_e -> 0.

    Notes
    -----
    theta_e = T_e [keV] / 511. ``g_rel`` is the ratio of Maxwell-Juettner
    to non-relativistic electron drag, ``<1/beta>_MJ / <1/beta>_NR``:

        g_rel = sqrt(pi theta_e / 2) * (1 + 2 theta_e + 2 theta_e^2)
                / [exp(1/theta_e) K_2(1/theta_e)]

    Relativity keeps electron speeds below c, so ``g_rel > 1``, the drag
    is stronger, ``E_c`` falls and the electron slowing-down time shortens.
    The denominator uses ``scipy.special.kve``. For theta_e < 1e-4 the
    K_2 asymptotic series through order theta_e^3 is used so the switch
    is C1. NaN temperatures are returned as NaN.

    References
    ----------
    S. Stepney and P. W. Guilbert, MNRAS 204, 1269 (1983).
    R. J. Gould, Astrophysical Journal 254, 755 (1982).
    """
    original = np.asarray(temp_electron_kev, dtype=float)
    scalar = original.ndim == 0
    temp = np.atleast_1d(original)
    theta = temp / ELECTRON_REST_ENERGY_KEV
    numerator = 1.0 + 2.0 * theta + 2.0 * theta**2
    cold_denominator = (
        1.0
        + 1.875 * theta
        + (105.0 / 128.0) * theta**2
        - (315.0 / 1024.0) * theta**3
    )
    cold = theta < RELATIVISTIC_THETA_MIN
    g_rel = np.empty_like(temp, dtype=float)
    g_rel = np.where(cold, numerator / cold_denominator, g_rel)
    warm = ~cold
    if np.any(warm):
        theta_w = theta[warm]
        g_rel[warm] = (
            np.sqrt(0.5 * np.pi * theta_w)
            * (1.0 + 2.0 * theta_w + 2.0 * theta_w**2)
            / kve(2, 1.0 / theta_w)
        )
    g_rel = np.where(np.isnan(temp), np.nan, g_rel)
    return _as_float_or_array(g_rel, scalar)


def apply_relativistic_critical_energy(critical_energy, temp_electron_kev):
    """Return E_{c,rel} = E_c * [g_rel(theta_e)]^{-2/3}.

    Stronger relativistic electron drag lowers the critical energy.

    Parameters
    ----------
    critical_energy :
        Non-relativistic critical energy. Units are preserved.
    temp_electron_kev :
        Electron temperature T_e [keV].
    """
    g_rel = electron_drag_relativistic_factor(temp_electron_kev)
    return critical_energy * np.power(g_rel, -2.0 / 3.0)


def relativistic_electron_slowing_down_time(
    slowing_down_time, temp_electron_kev
):
    """Return tau_{se,rel} = tau_se / g_rel(theta_e).

    Stronger relativistic electron drag shortens the electron
    slowing-down time. Pair this with ``apply_relativistic_critical_energy``
    whenever a slowing-down pressure or energy uses both tau_se and E_c.
    """
    g_rel = electron_drag_relativistic_factor(temp_electron_kev)
    return slowing_down_time / g_rel


def p11b_spectrum_ion_heating_fraction(critical_energy_kev):
    """Return the five-group p-11B spectrum-averaged ion fraction <f_i>.

    Parameters
    ----------
    critical_energy_kev :
        Critical energy E_c [keV].

    Returns
    -------
    :
        Power-weighted ion heating fraction. Electron fraction is
        ``1 - <f_i>``.

    Notes
    -----
    The groups are a fixed energy-weight quadrature of the sequential
    p-11B alpha spectrum. No numerical spectrum integral is performed
    inside the PROCESS solver.

    References
    ----------
    S. Stave et al., Physics Letters B 696, 26 (2011).
    M. H. Sikora and H. R. Weller, Journal of Fusion Energy 35, 538 (2016).
    """
    e_crit = np.asarray(critical_energy_kev, dtype=float)
    scalar = e_crit.ndim == 0
    energies_kev = P11B_ALPHA_SPECTRUM_ENERGY_MEV * 1.0e3
    fi = np.zeros_like(e_crit, dtype=float)
    for energy_kev, weight in zip(
        energies_kev, P11B_ALPHA_SPECTRUM_WEIGHT, strict=True
    ):
        fi = fi + weight * np.asarray(
            ion_heating_fraction_stix(energy_kev, e_crit), dtype=float
        )
    return _as_float_or_array(fi, scalar)


def mass_weighted_charge_factor(
    ion_density,
    ion_charge,
    ion_mass_amu,
    electron_density: float,
    coulomb_log_alpha_ion=None,
    coulomb_log_alpha_electron: float | None = None,
) -> float:
    """Return sum_j n_j Z_j^2 lnLambda_{alpha j} / (A_j n_e lnLambda_{alpha e}).

    Parameters
    ----------
    ion_density, ion_charge, ion_mass_amu :
        Background ion density [m^-3], charge number, and mass [amu].
    electron_density :
        Electron density n_e [m^-3].
    coulomb_log_alpha_ion :
        Optional lnLambda_{alpha j} for each ion species. ``None`` uses
        equal Coulomb logarithms.
    coulomb_log_alpha_electron :
        Optional lnLambda_{alpha e}. Required only when ion logarithms
        are supplied.

    Notes
    -----
    PROCESS currently evaluates the equal-logarithm form through
    ``n_charge_plasma_effective_mass_weighted_vol_avg``. This helper
    keeps the unequal-logarithm interface available for later use.
    """
    density = np.asarray(ion_density, dtype=float)
    charge = np.asarray(ion_charge, dtype=float)
    mass = np.asarray(ion_mass_amu, dtype=float)
    if electron_density <= 0.0:
        return 0.0

    weight = density * charge * charge / mass
    if coulomb_log_alpha_ion is None:
        return float(np.sum(weight) / electron_density)

    if coulomb_log_alpha_electron is None or coulomb_log_alpha_electron <= 0.0:
        raise ValueError(
            "coulomb_log_alpha_electron must be positive when ion "
            "Coulomb logarithms are supplied"
        )
    log_ion = np.asarray(coulomb_log_alpha_ion, dtype=float)
    return float(
        np.sum(weight * log_ion) / (electron_density * coulomb_log_alpha_electron)
    )
