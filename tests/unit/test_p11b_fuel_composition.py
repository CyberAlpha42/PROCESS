"""Unit tests for 5-species fuel fraction accounting (p-11B fuel composition)."""

from __future__ import annotations

import numpy as np
import pytest

from process.core import constants
from process.core.data_structure.base import DataStructure
from process.core.exceptions import ProcessValidationError
from process.core.init import check_process
from process.data_structure.impurity_radiation_variables import N_ION_SPECIES, IonSpecies
from process.data_structure.physics_variables import PlasmaIgnitionModel
from process.models.physics.impurity_radiation import initialise_imprad


@pytest.fixture
def physics(process_models):
    """Local Physics fixture; process_models comes from tests/conftest.py."""
    return process_models.physics


def _fuel_z_bar(f_d, f_t, f_he3, f_p, f_b):
    return f_d + f_t + 2.0 * f_he3 + f_p + 5.0 * f_b


def _m_fuel(f_d, f_t, f_he3, f_p, f_b):
    return (
        constants.M_DEUTERON_AMU * f_d
        + constants.M_TRITON_AMU * f_t
        + constants.M_HELION_AMU * f_he3
        + constants.M_PROTON_AMU * f_p
        + constants.M_BORON11_AMU * f_b
    )


def _data_ready_for_fuel_checks() -> DataStructure:
    """Minimal DataStructure that reaches the fuel-fraction checks in check_process."""
    data = DataStructure()
    data.numerics.n_iteration_variables = 0
    data.numerics.n_equality_constraints = 0
    data.numerics.n_inequality_constraints = 0
    # Avoid the inboard-TF thickness guard before fuel checks.
    data.build.dr_tf_inboard = 0.5
    # He impurity slot must stay at the required default
    data.impurity_radiation.f_nd_impurity_electrons[IonSpecies.HELIUM.index] = 0.1
    for i in range(N_ION_SPECIES):
        if i != IonSpecies.HELIUM.index:
            data.impurity_radiation.f_nd_impurity_electrons[i] = 0.0
    data.physics.f_nd_alpha_thermal_electron = 0.01
    data.physics.f_nd_beam_electron = 0.0
    data.physics.f_nd_protium_electrons = 0.0
    data.physics.f_nd_boron11_electrons = 0.0
    return data


def _validation_error_message(data: DataStructure) -> str:
    try:
        check_process(data, None)
    except ProcessValidationError as exc:
        return str(exc)
    return ""


class TestFuelAccountingFormulas:
    """Pure-function checks of the n_fuel / m_fuel formulas (no solver)."""

    def test_dt_degeneracy_matches_legacy_znfuel(self):
        """f_p=f_B=0 → n_fuel = znfuel/(1+f_He3) bit-for-bit with legacy."""
        n_e = 1.0e20
        f_alpha = 0.1
        f_beam = 0.0
        f_d, f_t, f_he3 = 0.5, 0.5, 0.0
        f_p = f_b = 0.0
        n_p_ash = 0.0
        n_b_legacy = 0.0
        znimp = 0.0

        q_avail = (
            n_e
            - 2.0 * f_alpha * n_e
            - n_p_ash
            - f_beam * n_e
            - 5.0 * n_b_legacy
            - znimp
        )
        z_bar = _fuel_z_bar(f_d, f_t, f_he3, f_p, f_b)
        n_fuel = q_avail / z_bar

        znfuel_legacy = q_avail
        n_fuel_legacy = znfuel_legacy / (1.0 + f_he3)

        assert z_bar == pytest.approx(1.0 + f_he3)
        assert n_fuel == n_fuel_legacy

    def test_pure_pb_analytic(self):
        """Pure pB f_p=5/6, f_B=1/6 with ash/imp≈0 → analytic n_p, n_B, m_fuel."""
        n_e = 1.0e20
        f_alpha = 0.01
        f_p, f_b = 5.0 / 6.0, 1.0 / 6.0
        f_d = f_t = f_he3 = 0.0

        q_avail = n_e - 2.0 * f_alpha * n_e
        z_bar = _fuel_z_bar(f_d, f_t, f_he3, f_p, f_b)
        n_fuel = q_avail / z_bar
        n_p = f_p * n_fuel
        n_b = f_b * n_fuel
        m_fuel = _m_fuel(f_d, f_t, f_he3, f_p, f_b)

        assert z_bar == pytest.approx(1.0 * f_p + 5.0 * f_b)
        assert n_p + 5.0 * n_b + 2.0 * f_alpha * n_e == pytest.approx(n_e, rel=1e-12)
        assert n_p / n_b == pytest.approx(5.0, rel=1e-12)
        assert m_fuel == pytest.approx(
            constants.M_PROTON_AMU * f_p + constants.M_BORON11_AMU * f_b,
            rel=1e-12,
        )
        assert n_fuel > 0.0
        assert m_fuel > 0.0


class TestFuelValidation:
    def test_five_species_sum_required(self):
        data = _data_ready_for_fuel_checks()
        data.physics.f_plasma_fuel_deuterium = 0.0
        data.physics.f_plasma_fuel_tritium = 0.0
        data.physics.f_plasma_fuel_helium3 = 0.0
        data.physics.f_plasma_fuel_protium = 0.0
        data.physics.f_plasma_fuel_boron11 = 0.0
        with pytest.raises(ProcessValidationError, match="Fuel ion fractions"):
            check_process(data, None)

    def test_mutual_exclusion_fuel_vs_legacy(self):
        data = _data_ready_for_fuel_checks()
        data.physics.f_plasma_fuel_deuterium = 0.0
        data.physics.f_plasma_fuel_tritium = 0.0
        data.physics.f_plasma_fuel_helium3 = 0.0
        data.physics.f_plasma_fuel_protium = 5.0 / 6.0
        data.physics.f_plasma_fuel_boron11 = 1.0 / 6.0
        data.physics.f_nd_protium_electrons = 0.1
        with pytest.raises(ProcessValidationError, match="choose one path"):
            check_process(data, None)

    def test_q_avail_precheck_readable(self):
        data = _data_ready_for_fuel_checks()
        data.physics.f_plasma_fuel_deuterium = 0.5
        data.physics.f_plasma_fuel_tritium = 0.5
        data.physics.f_plasma_fuel_helium3 = 0.0
        data.physics.f_plasma_fuel_protium = 0.0
        data.physics.f_plasma_fuel_boron11 = 0.0
        data.physics.f_nd_alpha_thermal_electron = 0.6  # 2*0.6 > 1
        with pytest.raises(ProcessValidationError, match="q_avail"):
            check_process(data, None)

    def test_pure_pb_fuel_section_accepted(self):
        data = _data_ready_for_fuel_checks()
        data.physics.f_plasma_fuel_deuterium = 0.0
        data.physics.f_plasma_fuel_tritium = 0.0
        data.physics.f_plasma_fuel_helium3 = 0.0
        data.physics.f_plasma_fuel_protium = 5.0 / 6.0
        data.physics.f_plasma_fuel_boron11 = 1.0 / 6.0
        msg = _validation_error_message(data)
        assert "Fuel ion fractions" not in msg
        assert "choose one path" not in msg
        assert "q_avail" not in msg


class TestPlasmaCompositionFiveSpecies:
    """Composition-level checks for pure pB and D-T degeneracy."""

    def test_pure_pb_composition_no_double_count(self, physics):
        initialise_imprad(physics.data)
        physics.data.current_drive.f_beam_tritium = 0.0
        physics.data.physics.i_plasma_ignited = PlasmaIgnitionModel.NON_IGNITED
        physics.data.physics.f_nd_alpha_thermal_electron = 0.01
        physics.data.physics.f_nd_beam_electron = 0.0
        physics.data.physics.f_nd_protium_electrons = 0.0
        physics.data.physics.f_nd_boron11_electrons = 0.0
        physics.data.physics.f_plasma_fuel_deuterium = 0.0
        physics.data.physics.f_plasma_fuel_tritium = 0.0
        physics.data.physics.f_plasma_fuel_helium3 = 0.0
        physics.data.physics.f_plasma_fuel_protium = 5.0 / 6.0
        physics.data.physics.f_plasma_fuel_boron11 = 1.0 / 6.0
        physics.data.physics.nd_plasma_electrons_vol_avg = 1.0e20
        physics.data.physics.fusden_alpha_total_vol_avg = 0.0
        physics.data.physics.fusden_plasma_protons_vol_avg = 0.0
        physics.data.physics.temp_plasma_electron_vol_avg_kev = 100.0
        physics.data.physics.alphan = 1.0
        physics.data.physics.alphat = 1.0
        physics.data.physics.first_call = 1
        physics.data.impurity_radiation.f_nd_impurity_electrons[:] = 0.0
        physics.data.impurity_radiation.f_nd_impurity_electrons[
            IonSpecies.HELIUM.index
        ] = 0.1

        physics.plasma_composition()

        n_e = physics.data.physics.nd_plasma_electrons_vol_avg
        n_p = physics.data.physics.nd_plasma_protons_vol_avg
        n_b = physics.data.physics.nd_plasma_boron11_vol_avg
        n_fuel = physics.data.physics.nd_plasma_fuel_ions_vol_avg
        n_alpha = physics.data.physics.nd_plasma_alphas_thermal_vol_avg
        n_ions = physics.data.physics.nd_plasma_ions_total_vol_avg
        n_imp = physics.data.physics.nd_plasma_impurities_vol_avg

        assert n_p / n_b == pytest.approx(5.0, rel=1e-12)
        assert n_p + n_b == pytest.approx(n_fuel, rel=1e-12)
        # Fuel-route must not double-count p/B outside n_fuel.
        assert n_ions == pytest.approx(n_fuel + n_alpha + n_imp, rel=1e-12)
        assert n_p + 5.0 * n_b + 2.0 * n_alpha == pytest.approx(n_e, rel=1e-10)
        # B11 (Z=5) is outside IonSpecies radiation tables; Zeff must include it.
        boron_zeff = 25.0 * n_b / n_e
        assert boron_zeff > 1.0
        assert physics.data.physics.n_charge_plasma_effective_vol_avg > boron_zeff
        assert physics.data.physics.m_fuel_amu == pytest.approx(
            _m_fuel(0.0, 0.0, 0.0, 5.0 / 6.0, 1.0 / 6.0),
            rel=1e-12,
        )

    def test_dt_defaults_match_legacy_path(self, physics):
        """fp=fB=0 must keep the legacy D-T ion total (protons outside fuel)."""
        initialise_imprad(physics.data)
        physics.data.current_drive.f_beam_tritium = 0.0
        physics.data.physics.i_plasma_ignited = PlasmaIgnitionModel.NON_IGNITED
        physics.data.physics.f_nd_alpha_thermal_electron = 0.1
        physics.data.physics.f_nd_beam_electron = 0.0
        physics.data.physics.f_nd_protium_electrons = 0.0
        physics.data.physics.f_nd_boron11_electrons = 0.0
        physics.data.physics.f_plasma_fuel_deuterium = 0.5
        physics.data.physics.f_plasma_fuel_tritium = 0.5
        physics.data.physics.f_plasma_fuel_helium3 = 0.0
        physics.data.physics.f_plasma_fuel_protium = 0.0
        physics.data.physics.f_plasma_fuel_boron11 = 0.0
        physics.data.physics.nd_plasma_electrons_vol_avg = 7.5e19
        physics.data.physics.fusden_alpha_total_vol_avg = 0.0
        physics.data.physics.fusden_plasma_protons_vol_avg = 0.0
        physics.data.physics.temp_plasma_electron_vol_avg_kev = 12.0
        physics.data.physics.alphan = 1.0
        physics.data.physics.alphat = 1.45
        physics.data.physics.first_call = 1
        physics.data.impurity_radiation.f_nd_impurity_electrons[:] = 0.0
        physics.data.impurity_radiation.f_nd_impurity_electrons[
            IonSpecies.HYDROGEN.index
        ] = 0.9
        physics.data.impurity_radiation.f_nd_impurity_electrons[
            IonSpecies.HELIUM.index
        ] = 0.1
        physics.data.impurity_radiation.f_nd_impurity_electrons[
            IonSpecies.XENON.index
        ] = 0.00038
        physics.data.impurity_radiation.f_nd_impurity_electrons[
            IonSpecies.TUNGSTEN.index
        ] = 5.0e-6

        physics.plasma_composition()

        n_fuel = physics.data.physics.nd_plasma_fuel_ions_vol_avg
        n_p = physics.data.physics.nd_plasma_protons_vol_avg
        n_b = physics.data.physics.nd_plasma_boron11_vol_avg
        n_alpha = physics.data.physics.nd_plasma_alphas_thermal_vol_avg
        n_imp = physics.data.physics.nd_plasma_impurities_vol_avg
        n_ions = physics.data.physics.nd_plasma_ions_total_vol_avg

        assert n_b == pytest.approx(0.0)
        assert n_ions == pytest.approx(
            n_fuel + n_alpha + n_p + n_b + n_imp, rel=1e-12
        )
        assert physics.data.physics.m_fuel_amu == pytest.approx(
            constants.M_DEUTERON_AMU * 0.5 + constants.M_TRITON_AMU * 0.5,
            rel=1e-12,
        )
        # Sanity: impurity H slot includes D+T+protons.
        assert physics.data.impurity_radiation.f_nd_impurity_electrons[
            IonSpecies.HYDROGEN.index
        ] == pytest.approx(
            (n_p + n_fuel) / physics.data.physics.nd_plasma_electrons_vol_avg,
            rel=1e-12,
        )
        assert np.isfinite(physics.data.physics.n_charge_plasma_effective_vol_avg)
