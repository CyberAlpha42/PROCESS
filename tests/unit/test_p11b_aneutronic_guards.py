"""Guards for aneutronic / zero-power edge cases (p-11B migration)."""

from types import SimpleNamespace

import numpy as np
import pytest

from process.core.exceptions import ProcessValueError
from process.models.costs.costs import Costs
from process.models.divertor import Divertor
from process.models.physics.exhaust import calculate_brunner_divertor_power_splits
from process.models.physics.scrape_off_layer import ScrapeOffLayer
from process.models.power import Power

# Fields that ScrapeOffLayer.run must clear when P_sep is non-finite or <= 0.
_SOL_ZERO_FIELDS = (
    "len_plasma_sol_eich13_power_decay",
    "len_plasma_sol_mast14_power_decay_1",
    "len_plasma_sol_mast14_power_decay_2",
    "len_plasma_sol_eich11_jet_power_decay",
    "len_plasma_sol_eich11_jet_asdex_power_decay",
    "len_sol_outboard_power_decay",
    "len_sol_inboard_power_decay",
    "a_plasma_outboard_sol_parallel",
    "a_plasma_outboard_sol_eich13_parallel",
    "pflux_plasma_outboard_sol_parallel_mw",
    "pflux_plasma_outboard_sol_eich13_parallel_mw",
    "len_div_outboard_lower_scarabosio15_power_spreading",
    "len_div_outboard_lower_power_spreading",
)


def _sol_with_p_sep(p_sep: float) -> ScrapeOffLayer:
    sol = ScrapeOffLayer.__new__(ScrapeOffLayer)
    physics = SimpleNamespace(
        p_plasma_separatrix_mw=p_sep,
        **{name: 1.0 for name in _SOL_ZERO_FIELDS},
    )
    sol.data = SimpleNamespace(physics=physics)
    return sol


def test_scrape_off_layer_run_zeros_metrics_when_p_sep_is_zero():
    sol = _sol_with_p_sep(0.0)
    sol.run()
    for name in _SOL_ZERO_FIELDS:
        assert getattr(sol.data.physics, name) == 0.0


@pytest.mark.parametrize("p_sep", [float("nan"), float("-inf"), -1.0])
def test_scrape_off_layer_run_zeros_metrics_when_p_sep_invalid(p_sep):
    sol = _sol_with_p_sep(p_sep)
    sol.run()
    for name in _SOL_ZERO_FIELDS:
        assert getattr(sol.data.physics, name) == 0.0


def _divertor_stub() -> Divertor:
    divertor = Divertor.__new__(Divertor)
    divertor.outfile = 6
    divertor.data = SimpleNamespace(
        divertor=SimpleNamespace(pflux_div_heat_load_mw=1.0, n_divertors=1)
    )
    return divertor


@pytest.mark.parametrize(
    ("p_sep", "n_sep"),
    [
        (0.0, 1.0e19),
        (100.0, 0.0),
        (float("nan"), 1.0e19),
        (100.0, float("nan")),
        (-1.0, 1.0e19),
        (100.0, -1.0),
    ],
)
def test_divwade_returns_zero_when_p_sep_or_n_sep_invalid(p_sep, n_sep):
    divertor = _divertor_stub()
    result = divertor.divwade(
        rmajor=2.0,
        rminor=1.0,
        aspect=2.0,
        b_plasma_toroidal_on_axis=0.5,
        b_plasma_poloidal_average=0.1,
        p_plasma_separatrix_mw=p_sep,
        f_div_flux_expansion=2.0,
        nd_plasma_separatrix_electron=n_sep,
        deg_div_field_plate=5.0,
        rad_fraction_sol=0.8,
        f_p_div_lower_separatrix=1.0,
        output=False,
    )
    assert result == 0.0
    assert divertor.data.divertor.pflux_div_heat_load_mw == 0.0


def _power_stub(
    p_primary: float, p_div_heat: float = 10.0
) -> Power:
    power = Power.__new__(Power)
    power.data = SimpleNamespace(
        heat_transport=SimpleNamespace(
            p_plant_primary_heat_mw=p_primary,
            n_primary_heat_exchangers=-1,
        ),
        power=SimpleNamespace(
            p_div_heat_deposited_mw=p_div_heat,
            f_p_div_primary_heat=-1.0,
            delta_eta=-1.0,
        ),
    )
    return power


@pytest.mark.parametrize("p_primary", [float("nan"), float("-inf"), -5.0])
def test_power_raises_on_invalid_primary_heat(p_primary):
    power = _power_stub(p_primary)
    with pytest.raises(ProcessValueError, match="p_plant_primary_heat_mw"):
        power.apply_primary_heat_divertor_fraction()


def test_power_zero_primary_heat_skips_division():
    power = _power_stub(0.0, p_div_heat=25.0)
    power.apply_primary_heat_divertor_fraction()
    assert power.data.power.f_p_div_primary_heat == 0.0
    assert power.data.power.delta_eta == 0.0
    assert power.data.heat_transport.n_primary_heat_exchangers == 0


def test_power_positive_primary_heat_keeps_fraction():
    power = _power_stub(1000.0, p_div_heat=250.0)
    power.apply_primary_heat_divertor_fraction()
    assert power.data.power.f_p_div_primary_heat == pytest.approx(0.25)
    assert power.data.power.delta_eta == pytest.approx(0.339 * 0.25)
    assert power.data.heat_transport.n_primary_heat_exchangers == 1


@pytest.mark.parametrize("cdrlife_cal", [0.0, -1.0])
def test_costs_cdrlife_nonpositive_avoids_inf_nan(cdrlife_cal):
    fefcdr, crfcdr = Costs.current_drive_renewal_factors(
        cdrlife_cal=cdrlife_cal, discount_rate=0.05
    )
    assert fefcdr == 1.0
    assert crfcdr == 0.0
    assert np.isfinite(fefcdr)
    assert np.isfinite(crfcdr)


def test_costs_cdrlife_positive_matches_compound_interest():
    discount_rate = 0.05
    cdrlife_cal = 10.0
    fefcdr, crfcdr = Costs.current_drive_renewal_factors(
        cdrlife_cal=cdrlife_cal, discount_rate=discount_rate
    )
    expected_fef = (1.0 + discount_rate) ** cdrlife_cal
    expected_crf = (expected_fef * discount_rate) / (expected_fef - 1.0)
    assert fefcdr == pytest.approx(expected_fef)
    assert crfcdr == pytest.approx(expected_crf)


def _assert_brunner_fractions_valid(result, *, f_inboard: float):
    fractions = (
        result.f_p_div_inboard_lower_separatrix,
        result.f_p_div_inboard_upper_separatrix,
        result.f_p_div_outboard_lower_separatrix,
        result.f_p_div_outboard_upper_separatrix,
    )
    assert all(np.isfinite(f) and f >= 0.0 for f in fractions)
    assert sum(fractions) == pytest.approx(1.0)
    assert result.f_p_div_inboard_separatrix == pytest.approx(f_inboard)
    assert result.f_p_div_outboard_separatrix == pytest.approx(1.0 - f_inboard)
    assert (
        result.f_p_div_inboard_lower_separatrix + result.f_p_div_inboard_upper_separatrix
    ) == pytest.approx(result.f_p_div_inboard_separatrix)
    assert (
        result.f_p_div_outboard_lower_separatrix
        + result.f_p_div_outboard_upper_separatrix
    ) == pytest.approx(result.f_p_div_outboard_separatrix)


@pytest.mark.parametrize(
    ("dr", "f_inboard", "f_outboard_lower_raw"),
    [
        (0.01, 0.41, 0.0),
        (-0.01, 0.41, 1.0),
        (0.0, 0.16, 0.5),
    ],
)
def test_brunner_power_splits_zero_decay_lengths_use_asymptotes(
    dr, f_inboard, f_outboard_lower_raw
):
    result = calculate_brunner_divertor_power_splits(
        dr_outboard_midplane_sep=dr,
        len_plasma_sol_outboard_power_decay=0.0,
        len_plasma_sol_inboard_power_decay=0.0,
    )
    _assert_brunner_fractions_valid(result, f_inboard=f_inboard)
    assert result.f_p_div_outboard_lower_separatrix == pytest.approx(
        (1.0 - f_inboard) * f_outboard_lower_raw
    )
    assert result.f_p_div_inboard_lower_separatrix == pytest.approx(
        f_inboard * f_outboard_lower_raw
    )


def _expected_brunner_inboard_fraction(dr: float, lambda_out: float) -> float:
    if np.isfinite(lambda_out) and lambda_out > 0.0:
        zeta = dr / lambda_out
    elif dr > 0.0:
        zeta = np.inf
    elif dr < 0.0:
        zeta = -np.inf
    else:
        zeta = 0.0
    return 0.16 + (0.16 - 0.41) * (1.0 - 2.0 / (1.0 + np.exp(-(zeta**2))))


@pytest.mark.parametrize(
    ("lambda_out", "lambda_in"),
    [
        (0.0, 0.01),
        (0.01, 0.0),
        (-1.0, 0.01),
        (0.01, -1.0),
        (float("nan"), 0.01),
        (0.01, float("nan")),
        (float("inf"), 0.01),
        (0.01, float("-inf")),
        (0.0, 0.0),
        (-0.5, float("nan")),
    ],
)
@pytest.mark.parametrize("dr", [0.01, -0.01, 0.0])
def test_brunner_power_splits_invalid_decay_lengths_remain_finite(
    lambda_out, lambda_in, dr
):
    result = calculate_brunner_divertor_power_splits(
        dr_outboard_midplane_sep=dr,
        len_plasma_sol_outboard_power_decay=lambda_out,
        len_plasma_sol_inboard_power_decay=lambda_in,
    )
    _assert_brunner_fractions_valid(
        result, f_inboard=_expected_brunner_inboard_fraction(dr, lambda_out)
    )
