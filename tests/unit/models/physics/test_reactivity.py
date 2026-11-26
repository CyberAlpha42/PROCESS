"""Unit tests for the thermal reactivity interface (Bosch–Hale + σ×Maxwellian)."""

import numpy as np
import pytest

from process.models.physics import fusion_reactions as fr
from process.models.physics import reactivity as reac


class TestDistributionReactivity:
    def test_maxwellian_quadrature_weights_sum_to_one(self):
        """Discrete Maxwellian probability weights must be normalised to 1."""
        for t_kev in (80.0, 250.0):
            quad = reac.MaxwellianEnergyDistribution(t_kev).quadrature()
            assert float(np.sum(quad.probability_weights)) == pytest.approx(
                1.0, rel=0.0, abs=1.0e-9
            )

    def test_maxwellian_distribution_matches_maxwellian_reactivity(self):
        """New distribution path must match the legacy Maxwellian integrator."""
        for t_kev in (80.0, 250.0):
            distribution = reac.MaxwellianEnergyDistribution(t_kev)
            from_distribution = reac.reactivity_from_distribution(
                distribution, fr.p11b_cross_section, fr.P11B_REDUCED_MASS_MEV
            )
            from_legacy = float(
                reac.maxwellian_reactivity(
                    t_kev, fr.p11b_cross_section, fr.P11B_REDUCED_MASS_MEV
                )
            )
            assert from_distribution == pytest.approx(from_legacy, rel=1e-3)

    def test_two_temperature_mixture_is_weighted_sum(self):
        """Mixture ⟨σv⟩ equals the weighted sum of component reactivities."""
        t1_kev = 100.0
        t2_kev = 400.0
        mix = reac.MixtureEnergyDistribution(
            (
                reac.MaxwellianEnergyDistribution(t1_kev),
                reac.MaxwellianEnergyDistribution(t2_kev),
            ),
            (0.7, 0.3),
        )
        mixed = reac.reactivity_from_distribution(
            mix, fr.p11b_cross_section, fr.P11B_REDUCED_MASS_MEV
        )
        r1 = reac.reactivity_from_distribution(
            reac.MaxwellianEnergyDistribution(t1_kev),
            fr.p11b_cross_section,
            fr.P11B_REDUCED_MASS_MEV,
        )
        r2 = reac.reactivity_from_distribution(
            reac.MaxwellianEnergyDistribution(t2_kev),
            fr.p11b_cross_section,
            fr.P11B_REDUCED_MASS_MEV,
        )
        assert mixed == pytest.approx(0.7 * r1 + 0.3 * r2, rel=1e-12)

    def test_unnormalised_mixture_weights_match_normalised(self):
        """Unnormalised weights are scaled to the same mixture as normalised ones."""
        components = (
            reac.MaxwellianEnergyDistribution(120.0),
            reac.MaxwellianEnergyDistribution(350.0),
        )
        unnormalised = reac.MixtureEnergyDistribution(components, (2.0, 1.0))
        normalised = reac.MixtureEnergyDistribution(components, (2.0 / 3.0, 1.0 / 3.0))
        assert reac.reactivity_from_distribution(
            unnormalised, fr.p11b_cross_section, fr.P11B_REDUCED_MASS_MEV
        ) == pytest.approx(
            reac.reactivity_from_distribution(
                normalised, fr.p11b_cross_section, fr.P11B_REDUCED_MASS_MEV
            ),
            rel=1e-12,
        )

    def test_zero_cross_section_gives_zero(self):
        def sigma_zero(energy_mev):
            return np.zeros_like(np.asarray(energy_mev, dtype=float))

        rate = reac.reactivity_from_distribution(
            reac.MaxwellianEnergyDistribution(150.0),
            sigma_zero,
            fr.P11B_REDUCED_MASS_MEV,
        )
        assert rate == pytest.approx(0.0)

    def test_invalid_inputs_raise_value_error(self):
        with pytest.raises(ValueError):
            reac.MaxwellianEnergyDistribution(0.0)
        with pytest.raises(ValueError):
            reac.MaxwellianEnergyDistribution(-10.0)
        with pytest.raises(ValueError):
            reac.MixtureEnergyDistribution((), ())
        with pytest.raises(ValueError):
            reac.MixtureEnergyDistribution(
                (reac.MaxwellianEnergyDistribution(100.0),),
                (0.5, 0.5),
            )
        with pytest.raises(ValueError):
            reac.MixtureEnergyDistribution(
                (
                    reac.MaxwellianEnergyDistribution(100.0),
                    reac.MaxwellianEnergyDistribution(200.0),
                ),
                (0.5, -0.1),
            )
        with pytest.raises(ValueError):
            reac.MixtureEnergyDistribution(
                (
                    reac.MaxwellianEnergyDistribution(100.0),
                    reac.MaxwellianEnergyDistribution(200.0),
                ),
                (0.0, 0.0),
            )


class TestMaxwellianReactivity:
    def test_matches_legacy_p11b_direct(self):
        """General integrator must reproduce the former p–¹¹B quadrature."""
        for t_kev in (50.0, 100.0, 300.0, 600.0):
            general = reac.maxwellian_reactivity(
                t_kev, fr.p11b_cross_section, fr.P11B_REDUCED_MASS_MEV
            )
            legacy = fr._p11b_reactivity_direct(t_kev)
            assert float(general) == pytest.approx(float(legacy), rel=1e-12)

    def test_vectorised(self):
        temps = np.array([20.0, 100.0, 400.0])
        values = reac.maxwellian_reactivity(
            temps, fr.p11b_cross_section, fr.P11B_REDUCED_MASS_MEV
        )
        assert values.shape == temps.shape
        assert np.all(np.diff(values) > 0.0)

    def test_zero_cross_section_gives_zero(self):
        def sigma_zero(energy_mev):
            return np.zeros_like(np.asarray(energy_mev, dtype=float))

        assert float(
            reac.maxwellian_reactivity(100.0, sigma_zero, fr.P11B_REDUCED_MASS_MEV)
        ) == pytest.approx(0.0)


class TestTabulatedReactivity:
    def test_p11b_table_matches_direct(self):
        """Tabulated log–log path agrees with direct quadrature (~2%)."""
        model = reac.make_tabulated_cross_section_reactivity(
            fr.p11b_cross_section,
            fr.P11B_REDUCED_MASS_MEV,
            0.5,
            3000.0,
            n_points=400,
        )
        for t_kev in (50.0, 100.0, 300.0):
            assert float(model(t_kev)) == pytest.approx(
                float(fr._p11b_reactivity_direct(t_kev)), rel=0.02
            )

    def test_public_p11b_reactivity_uses_interface(self):
        """fusion_reactions.p11b_reactivity stays consistent with the table API."""
        temps, rates = reac.tabulate_reactivity(
            fr.p11b_cross_section,
            fr.P11B_REDUCED_MASS_MEV,
            0.5,
            3000.0,
            n_points=400,
        )
        for t_kev in (80.0, 200.0):
            assert float(fr.p11b_reactivity(t_kev)) == pytest.approx(
                float(reac.interpolate_reactivity_loglog(t_kev, temps, rates)),
                rel=1e-10,
            )


class TestBoschHaleViaInterface:
    def test_as_reactivity_model_preserves_bosch_hale(self):
        """Wrapping Bosch–Hale must be bit-identical to the bare call."""
        constants = fr.BoschHaleConstants(**fr.REACTION_CONSTANTS_DT)
        model = reac.as_reactivity_model(
            lambda t: fr.bosch_hale_reactivity(t, constants)
        )
        t = np.array([10.0, 20.0, 55.73])
        assert np.allclose(
            model(t), fr.bosch_hale_reactivity(t, constants), rtol=0.0, atol=0.0
        )


class TestProfileIntegrand:
    def test_uniform_profile_recovers_reactivity(self):
        """Flat n and T → integrand integrates to ⟨σv⟩ itself."""
        n_points = 21
        rho = np.linspace(0.0, 1.0, n_points)
        ti = np.full(n_points, 100.0)
        dens_norm = np.ones(n_points)
        model = reac.as_reactivity_model(fr.p11b_reactivity)
        integrand = reac.profile_reactivity_integrand(rho, ti, dens_norm, model)
        # ∫_0^1 2ρ ⟨σv⟩ dρ = ⟨σv⟩ for constant ⟨σv⟩
        from scipy import integrate

        averaged = integrate.simpson(integrand, x=rho)
        assert averaged == pytest.approx(float(fr.p11b_reactivity(100.0)), rel=1e-6)
