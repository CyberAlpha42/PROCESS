"""Relativistic electron thermodynamics and consistency diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.special import kve

from process.models.physics.alpha_slowing_down import ELECTRON_REST_ENERGY_KEV

if TYPE_CHECKING:
    from process.data_structure.physics_variables import PhysicsData


def electron_energy_factor(te_kev):
    """Maxwell-Juettner kinetic energy / (3 kT/2), excluding rest mass.

    Marushchenko & Azarenkov (2024), equations 2.9-2.12. Scaled Bessel
    functions remove the common exponential. Expand at the cold boundary
    to avoid cancellation and division by zero.
    """
    x = np.maximum(te_kev, 0.0) / ELECTRON_REST_ENERGY_KEV
    safe = np.maximum(x, 1e-4)
    return np.where(
        x < 1e-4,
        1 + x * (1.25 + x * (-1.25 + x * 45 / 64)),
        2 + (kve(1, 1 / safe) / kve(2, 1 / safe) - 1) / (1.5 * safe),
    )


def model_warnings(p: PhysicsData) -> list[str]:
    """Describe mixed assumptions without changing input or stopping a scan."""
    boron = p.f_plasma_fuel_boron11 > 0 or p.f_nd_boron11_electrons > 0
    switches = {
        "i_ie_exchange_model": p.i_ie_exchange_model,
        "i_electron_thermal_energy_model": p.i_electron_thermal_energy_model,
        "i_relativistic_transport_model": p.i_relativistic_transport_model,
        "i_brems_model": p.i_brems_model,
    }
    if boron or p.i_alpha_split_model == 1 or p.i_alpha_rel_ec:
        switches["i_alpha_rel_ec"] = p.i_alpha_rel_ec
    messages = []
    if (any(switches.values()) and not all(switches.values())) or (
        boron and not p.i_brems_model
    ):
        messages.append(
            "Partial relativistic corrections: "
            + ", ".join(f"{key}={value}" for key, value in switches.items())
            + (". Legacy B-11 e-i and e-e terms are relativistic."
               if boron and not p.i_brems_model else "")
        )
    if p.i_alpha_rel_ec and not (
        p.i_alpha_split_model == 1 or (boron and p.i_alpha_split_model == 0)
    ):
        messages.append("i_alpha_rel_ec does not correct the Fenstermacher heating split.")
    if p.i_relativistic_transport_model == 2:
        messages.append("MJ transport shares retain classical total transport power.")
    if p.i_confinement_power_basis and p.i_rad_loss != 0:
        messages.append("Global scaling uses only the radiation selected by i_rad_loss.")
    return messages
