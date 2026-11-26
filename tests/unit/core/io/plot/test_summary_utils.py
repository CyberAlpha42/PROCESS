"""Unit tests for PROCESS summary plot helpers."""

from __future__ import annotations

import pytest

from process.core.io.plot.summary.common import (
    ion_electron_temperature_ratio_from_mfile,
)


class _StubMFile:
    """Minimal MFile stand-in keyed by variable name."""

    def __init__(self, values: dict[str, float]):
        self._values = values

    def get(self, name: str, scan: int | None = None):
        del scan
        return self._values[name]


def test_prescribed_ratio_is_preferred_when_positive():
    mfile = _StubMFile({
        "f_temp_plasma_ion_electron": 1.5,
        "temp_plasma_electron_vol_avg_kev": 10.0,
        "temp_plasma_ion_vol_avg_kev": 40.0,
    })
    assert ion_electron_temperature_ratio_from_mfile(mfile, scan=-1) == pytest.approx(
        1.5
    )


def test_zero_f_temp_uses_volume_average_ti_over_te():
    mfile = _StubMFile({
        "f_temp_plasma_ion_electron": 0.0,
        "temp_plasma_electron_vol_avg_kev": 10.0,
        "temp_plasma_ion_vol_avg_kev": 25.0,
    })
    assert ion_electron_temperature_ratio_from_mfile(mfile, scan=-1) == pytest.approx(
        2.5
    )


def test_zero_electron_temperature_returns_zero():
    mfile = _StubMFile({
        "f_temp_plasma_ion_electron": 0.0,
        "temp_plasma_electron_vol_avg_kev": 0.0,
        "temp_plasma_ion_vol_avg_kev": 25.0,
    })
    assert ion_electron_temperature_ratio_from_mfile(mfile, scan=-1) == 0.0
