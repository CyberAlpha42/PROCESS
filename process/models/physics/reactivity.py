"""Thermal fusion reactivity backends.

PROCESS historically evaluates ⟨σv⟩(T) with closed-form Bosch–Hale fits for
D–T / D–³He / D–D. Reactions with resonant or otherwise structured
cross-sections (notably p–¹¹B) need an explicit Maxwellian average of σ(E)
against the relative-speed distribution at a given ion temperature.

This module provides:

    * :class:`ReactivityModel` — common callable shape ``T [keV] → ⟨σv⟩ [m³/s]``
    * :func:`maxwellian_reactivity` — Gauss–Laguerre ∫ σ(E) f_Maxw(E; T) dE
    * :class:`EnergyDistribution` / :func:`reactivity_from_distribution` —
      centre-of-mass relative-energy distributions (Maxwellian, mixtures, …)
    * :func:`tabulated_reactivity` — log–log table + interpolation wrapper
    * :func:`profile_reactivity_integrand` — shared ``2 ρ ⟨σv⟩ (n/⟨n⟩)²`` profile weight

Bosch–Hale itself stays in :mod:`fusion_reactions` (regression-critical); wrap
it with :func:`as_reactivity_model` when a uniform interface is needed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from process.core import constants

# Centre-of-mass energy [MeV] → cross-section [m²]
CrossSectionFn = Callable[[np.ndarray], np.ndarray]


class ReactivityModel(Protocol):
    """Maps ion temperature [keV] to volumetric reactivity ⟨σv⟩ [m³/s]."""

    def __call__(self, t_kev: float | np.ndarray) -> np.ndarray: ...


def as_reactivity_model(
    reactivity_fn: Callable[[np.ndarray], np.ndarray],
) -> ReactivityModel:
    """Adapt an array-valued ⟨σv⟩(T) function to the :class:`ReactivityModel` shape."""

    def _model(t_kev: float | np.ndarray) -> np.ndarray:
        return np.asarray(reactivity_fn(np.asarray(t_kev, dtype=float)), dtype=float)

    return _model


def _validate_n_quad(n_quad: int) -> int:
    """Require a positive integer quadrature order (values below 16 are allowed)."""
    if isinstance(n_quad, bool) or not isinstance(n_quad, (int, np.integer)):
        raise ValueError("n_quad must be a positive integer")
    order = int(n_quad)
    if order < 1:
        raise ValueError("n_quad must be a positive integer")
    return order


def _relative_speed_m_per_s(
    energy_mev: np.ndarray, reduced_mass_mev: float
) -> np.ndarray:
    """Centre-of-mass relative speed [m/s] from E and μc² in MeV."""
    return constants.SPEED_LIGHT * np.sqrt(2.0 * energy_mev / reduced_mass_mev)


@dataclass(frozen=True)
class DistributionQuadrature:
    """Discrete relative-energy distribution: nodes [MeV] and probability weights."""

    energy_mev: np.ndarray
    probability_weights: np.ndarray

    def __post_init__(self) -> None:
        energies = np.asarray(self.energy_mev, dtype=float)
        weights = np.asarray(self.probability_weights, dtype=float)
        object.__setattr__(self, "energy_mev", energies)
        object.__setattr__(self, "probability_weights", weights)
        if energies.ndim != 1 or weights.ndim != 1:
            raise ValueError("quadrature energies and weights must be 1-D arrays")
        if energies.shape != weights.shape:
            raise ValueError("quadrature energies and weights must have the same shape")
        if energies.size == 0:
            raise ValueError("quadrature must contain at least one node")
        if not np.all(np.isfinite(energies)):
            raise ValueError("quadrature energies must be finite")
        if np.any(energies < 0.0):
            raise ValueError("quadrature energies must be non-negative")
        if not np.all(np.isfinite(weights)):
            raise ValueError("quadrature weights must be finite")
        if np.any(weights < 0.0):
            raise ValueError("quadrature weights must be non-negative")
        weight_sum = float(np.sum(weights))
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError("quadrature weights must sum to a positive finite value")
        if not np.isclose(weight_sum, 1.0, rtol=0.0, atol=1.0e-9):
            raise ValueError("quadrature weights must be normalised to sum to 1")


class EnergyDistribution(Protocol):
    """Centre-of-mass relative-energy distribution with discrete quadrature."""

    def quadrature(
        self,
        *,
        n_quad: int = 160,
    ) -> DistributionQuadrature: ...


@dataclass(frozen=True)
class MaxwellianEnergyDistribution:
    """Maxwellian relative-energy distribution at a single ion temperature [keV]."""

    temperature_kev: float

    def __post_init__(self) -> None:
        temperature = self.temperature_kev
        if isinstance(temperature, (np.ndarray, list, tuple)):
            raise ValueError("temperature_kev must be a finite positive scalar")
        value = float(temperature)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("temperature_kev must be a finite positive scalar")
        object.__setattr__(self, "temperature_kev", value)

    def quadrature(
        self,
        *,
        n_quad: int = 160,
    ) -> DistributionQuadrature:
        order = _validate_n_quad(n_quad)
        x_nodes, x_weights = np.polynomial.laguerre.laggauss(order)
        # x = E / kT; Maxwellian f(E)dE = (2/√π) √x e^{-x} dx
        energy_mev = (self.temperature_kev * x_nodes) / 1.0e3
        raw_weights = (2.0 / np.sqrt(np.pi)) * np.sqrt(x_nodes) * x_weights
        # Gauss–Laguerre truncation leaves ~5e-5 residual; normalise explicitly.
        probability_weights = raw_weights / np.sum(raw_weights)
        return DistributionQuadrature(energy_mev, probability_weights)


@dataclass(frozen=True)
class MixtureEnergyDistribution:
    """Weighted mixture of centre-of-mass relative-energy distributions."""

    components: tuple[EnergyDistribution, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        components = tuple(self.components)
        weights = tuple(float(weight) for weight in self.weights)
        if len(components) == 0 or len(weights) == 0:
            raise ValueError("mixture must contain at least one component")
        if len(components) != len(weights):
            raise ValueError("mixture components and weights must have the same length")
        if not all(np.isfinite(weight) for weight in weights):
            raise ValueError("mixture weights must be finite")
        if any(weight < 0.0 for weight in weights):
            raise ValueError("mixture weights must be non-negative")
        weight_sum = float(sum(weights))
        if weight_sum <= 0.0:
            raise ValueError("mixture weights must not be all zero")
        normalised = tuple(weight / weight_sum for weight in weights)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "weights", normalised)

    def quadrature(
        self,
        *,
        n_quad: int = 160,
    ) -> DistributionQuadrature:
        order = _validate_n_quad(n_quad)
        energies: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        for component, mix_weight in zip(
            self.components, self.weights, strict=True
        ):
            quad = component.quadrature(n_quad=order)
            energies.append(np.asarray(quad.energy_mev, dtype=float))
            weights.append(
                float(mix_weight) * np.asarray(quad.probability_weights, dtype=float)
            )
        return DistributionQuadrature(
            np.concatenate(energies),
            np.concatenate(weights),
        )


def reactivity_from_distribution(
    distribution: EnergyDistribution,
    cross_section: CrossSectionFn,
    reduced_mass_mev: float,
    *,
    n_quad: int = 160,
) -> float:
    """⟨σv⟩ [m³/s] from a centre-of-mass relative-energy distribution.

    Evaluates

    .. math::

        \\langle\\sigma v\\rangle
        = \\sum_i p_i\\,\\sigma(E_i)\\,
          \\sqrt{\\frac{2 E_i}{\\mu}}

    where ``E_i`` and ``μc²`` are in MeV and ``p_i`` sum to one.
    """
    if not np.isfinite(reduced_mass_mev) or reduced_mass_mev <= 0.0:
        raise ValueError("reduced_mass_mev must be a finite positive value")
    order = _validate_n_quad(n_quad)
    quadrature = distribution.quadrature(n_quad=order)
    energies = np.asarray(quadrature.energy_mev, dtype=float)
    weights = np.asarray(quadrature.probability_weights, dtype=float)

    sigma = np.asarray(cross_section(energies), dtype=float)
    if sigma.shape != energies.shape:
        raise ValueError("cross_section must return an array matching the energy nodes")
    if not np.all(np.isfinite(sigma)):
        raise ValueError("cross_section returned non-finite values")
    if np.any(sigma < 0.0):
        raise ValueError("cross_section returned negative values")

    speed = _relative_speed_m_per_s(energies, float(reduced_mass_mev))
    if not np.all(np.isfinite(speed)):
        raise ValueError("relative speed is non-finite for the given quadrature")

    return float(np.sum(weights * sigma * speed))


def _build_composite_gl_nodes(
    breakpoints_mev: Sequence[float],
    n_per_interval: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct composite Gauss-Legendre energy nodes and weights [MeV]."""
    bp = np.asarray(breakpoints_mev, dtype=float)
    if bp.ndim != 1 or bp.size < 2:
        raise ValueError("energy_breakpoints_mev must be a 1-D sequence with >= 2 points")
    if not np.all(np.isfinite(bp)) or np.any(bp < 0.0) or np.any(np.diff(bp) <= 0.0):
        raise ValueError(
            "energy_breakpoints_mev must be finite, non-negative, and strictly increasing"
        )
    order = _validate_n_quad(n_per_interval)
    gl_x, gl_w = np.polynomial.legendre.leggauss(order)
    half = 0.5 * np.diff(bp)
    mid = 0.5 * (bp[:-1] + bp[1:])
    nodes = (mid[:, None] + half[:, None] * gl_x[None, :]).ravel()
    weights = (half[:, None] * gl_w[None, :]).ravel()
    return nodes, weights


def maxwellian_reactivity(
    t_kev: float | np.ndarray,
    cross_section: CrossSectionFn,
    reduced_mass_mev: float,
    *,
    n_quad: int = 160,
    energy_breakpoints_mev: Sequence[float] | None = None,
    n_quad_per_interval: int = 32,
) -> np.ndarray:
    """Maxwellian reactivity ⟨σv⟩ [m³/s] from σ(E) at ion temperature(s) T.

    Evaluates

    .. math::

        \\langle\\sigma v\\rangle
        = \\sqrt{\\frac{8 kT}{\\pi \\mu}}
          \\int_0^\\infty \\sigma(x kT)\\, x\\, e^{-x}\\,\\mathrm{d}x

    with :math:`x = E / kT`. When ``energy_breakpoints_mev`` is supplied, uses
    composite Gauss–Legendre quadrature over the specified sub-intervals in
    centre-of-mass energy :math:`E` [MeV] so narrow resonances (such as the
    148 keV p–¹¹B resonance) and piecewise cross-section seams are resolved
    without temperature-dependent quadrature aliasing. Otherwise falls back to
    ``n_quad``-point Gauss–Laguerre quadrature.

    Parameters
    ----------
    t_kev :
        Ion temperature [keV], scalar or array.
    cross_section :
        σ(E_cm [MeV]) → [m²].
    reduced_mass_mev :
        Reduced mass energy μc² [MeV].
    n_quad :
        Gauss–Laguerre order when ``energy_breakpoints_mev`` is None (default 160).
    energy_breakpoints_mev :
        Optional strictly increasing energy breakpoints [MeV] for composite
        Gauss–Legendre integration.
    n_quad_per_interval :
        Gauss–Legendre points per sub-interval when ``energy_breakpoints_mev``
        is supplied (default 32).

    Returns
    -------
    :
        ⟨σv⟩ [m³/s], same shape as ``t_kev`` (0-d array if scalar input).
    """
    temperatures = np.atleast_1d(np.asarray(t_kev, dtype=float))
    mu_kg = (
        reduced_mass_mev
        * 1.0e6
        * constants.ELECTRON_VOLT
        / constants.SPEED_LIGHT**2
    )
    kt_j = temperatures * 1.0e3 * constants.ELECTRON_VOLT

    if energy_breakpoints_mev is not None:
        energy_mev, weights_mev = _build_composite_gl_nodes(
            energy_breakpoints_mev, n_quad_per_interval
        )
        sigma = np.asarray(cross_section(energy_mev), dtype=float)
        t_mev = temperatures * 1.0e-3
        x_ratio = energy_mev[None, :] / t_mev[:, None]
        exp_neg_x = np.exp(-np.minimum(x_ratio, 700.0))
        # x dx = (E / T^2) dE
        integral = (
            np.sum((weights_mev * sigma * energy_mev)[None, :] * exp_neg_x, axis=1)
            / (t_mev**2)
        )
    else:
        x_nodes, x_weights = np.polynomial.laguerre.laggauss(n_quad)
        # Centre-of-mass energies [MeV] for each temperature × Laguerre node
        energy_mev = (temperatures[:, None] * x_nodes[None, :]) / 1.0e3
        sigma = cross_section(energy_mev)
        integral = np.sum(x_weights[None, :] * sigma * x_nodes[None, :], axis=1)

    result = np.sqrt(8.0 * kt_j / (np.pi * mu_kg)) * integral
    if np.ndim(t_kev) == 0:
        return result.reshape(())
    return result


def tabulate_reactivity(
    cross_section: CrossSectionFn,
    reduced_mass_mev: float,
    t_min_kev: float,
    t_max_kev: float,
    n_points: int = 400,
    *,
    n_quad: int = 160,
    energy_breakpoints_mev: Sequence[float] | None = None,
    n_quad_per_interval: int = 32,
    floor: float = 1.0e-60,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a geometric (T, ⟨σv⟩) table for log–log interpolation.

    Returns
    -------
    temperatures, reactivities :
        Length-``n_points`` arrays; reactivities floored at ``floor`` so
        ``log`` interpolation remains defined at low T.
    """
    temperatures = np.geomspace(t_min_kev, t_max_kev, n_points)
    reactivities = maxwellian_reactivity(
        temperatures,
        cross_section,
        reduced_mass_mev,
        n_quad=n_quad,
        energy_breakpoints_mev=energy_breakpoints_mev,
        n_quad_per_interval=n_quad_per_interval,
    )
    reactivities = np.maximum(np.asarray(reactivities, dtype=float), floor)
    return temperatures, reactivities


def interpolate_reactivity_loglog(
    t_kev: float | np.ndarray,
    temperatures: np.ndarray,
    reactivities: np.ndarray,
) -> np.ndarray:
    """Log–log interpolate a reactivity table; clip queries to the table domain."""
    scalar = np.ndim(t_kev) == 0
    query = np.clip(
        np.atleast_1d(np.asarray(t_kev, dtype=float)),
        temperatures[0],
        temperatures[-1],
    )
    result = np.exp(
        np.interp(np.log(query), np.log(temperatures), np.log(reactivities))
    )
    if scalar:
        return result.reshape(())
    return result


def make_tabulated_cross_section_reactivity(
    cross_section: CrossSectionFn,
    reduced_mass_mev: float,
    t_min_kev: float,
    t_max_kev: float,
    n_points: int = 400,
    *,
    n_quad: int = 160,
) -> ReactivityModel:
    """Return a :class:`ReactivityModel` backed by a cached Maxwellian σ×f table."""
    temperatures, reactivities = tabulate_reactivity(
        cross_section,
        reduced_mass_mev,
        t_min_kev,
        t_max_kev,
        n_points,
        n_quad=n_quad,
    )

    def _model(t_kev: float | np.ndarray) -> np.ndarray:
        return interpolate_reactivity_loglog(t_kev, temperatures, reactivities)

    return _model


def profile_reactivity_integrand(
    rho: np.ndarray,
    ion_temperature_profile: np.ndarray,
    density_profile_normalised: np.ndarray,
    reactivity: ReactivityModel,
) -> np.ndarray:
    """Volume-average weight ``2 ρ ⟨σv⟩(T_i) (n/⟨n⟩)²`` used by thermal channels.

    Integrating this with Simpson's rule over ``rho ∈ [0, 1]`` yields a
    density-normalised ⟨σv⟩ that can be scaled by reactant densities later.
    """
    sigv = np.asarray(reactivity(ion_temperature_profile), dtype=float)
    return 2.0 * rho * sigv * density_profile_normalised**2
