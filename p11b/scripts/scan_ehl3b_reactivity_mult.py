"""EHL-3B (n_i0, T_i0) POPCON study for reactivity enhancement factor f_sigma = 1.0 vs 1.6.

Compares two p-11B reactivity multiplier cases based on EHL-3B parameters
(R0=3.2 m, A=1.7, kappa=2.5, delta=0.6, B0=4 T, Sn=ST=2, f_p=0.9, f_B=0.1,
tauE=25 s, Tentori-Belloni 2023 cross section, Trubnikov synchrotron, B11+ee brem):
  - f_sigma = 1.0 : No reactivity gain (thermal Maxwellian baseline)
  - f_sigma = 1.6 : Possible spin-polarized fuel gain

Each case is evaluated and plotted separately under TWO thermal models:
  1. Forced 4x hot-ion mode (fixed T_i / T_e = 4, f_T = 0.25, global power balance, no P_ie)
  2. Dual-T self-consistent mode (T_e* solved from electron balance P_aux,e = 0 with P_ie;
     P_heat = P_aux,i from ion channel balance)

Outputs (saved under ``p11b/outputs/popcon_reactivity/`` by default):
  - Per-mode 1x2 comparison figures (f_sigma = 1.0 vs 1.6):
      popcon_ehl3b_forced4x_fsig1p0_vs_1p6[_wide].png
      popcon_ehl3b_dualT_fsig1p0_vs_1p6[_wide].png
  - Combined 2x2 overview figure:
      popcon_ehl3b_fsig1p0_vs_1p6_overview[_wide].png
  - 4 standalone single-panel PNGs (for the standard EHL-3B window):
      popcon_ehl3b_forced4x_fsig1p0.png
      popcon_ehl3b_forced4x_fsig1p6.png
      popcon_ehl3b_dualT_fsig1p0.png
      popcon_ehl3b_dualT_fsig1p6.png
  - Cached NPZ grids and JSON numerical summary.
"""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
P11B_DIR = SCRIPT_DIR.parent
REPO_ROOT = P11B_DIR.parent
DEFAULT_INPUT_DIR = P11B_DIR / "inputs"
DEFAULT_OUT_DIR = P11B_DIR / "outputs" / "popcon_reactivity"
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import brentq

from process.main import SingleRun


EHL3B = {
    "R0": 3.2,
    "A": 1.7,
    "kappa": 2.5,
    "delta": 0.6,
    "B0": 4.0,
    "Sn": 2.0,
    "ST": 2.0,
    "f1": 0.90,
    "fT_forced": 0.25,  # Ti / Te = 4.0
    "Ti0_nom": 140.0,
    "Te0_nom_forced": 35.0,
    "ni0_nom": 2.5e20,
    "tauE": 25.0,
}

CASES = (
    {
        "key": "fsig1p0",
        "fsig": 1.0,
        "infile": "ehl3b_fsig1p0.IN.DAT",
        "short_title": r"$f_\sigma = 1.0$ (No Gain)",
        "long_label": r"$f_\sigma = 1.0$ (No reactivity gain)",
    },
    {
        "key": "fsig1p6",
        "fsig": 1.6,
        "infile": "ehl3b_fsig1p6.IN.DAT",
        "short_title": r"$f_\sigma = 1.6$ (Spin-Polarized Gain)",
        "long_label": r"$f_\sigma = 1.6$ (Possible spin-polarized fuel gain)",
    },
)


def _init_runner(infile: str, expected_fsig: float, tmp_root: str) -> SingleRun:
    # Copy IN.DAT to a private temp directory so SingleRun does not write
    # temporary .OUT.DAT / .MFILE.DAT artifacts alongside the template input.
    Path(tmp_root).mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="proc_popcon_", dir=tmp_root))
    atexit.register(shutil.rmtree, tmp_dir, True)
    tmp_in = tmp_dir / Path(infile).name
    shutil.copy2(infile, tmp_in)
    run = SingleRun(str(tmp_in))
    phys = run.data.physics
    actual = float(phys.f_p11b_reactivity_mult)
    if abs(actual - expected_fsig) > 1e-9:
        raise ValueError(f"Expected f_p11b_reactivity_mult={expected_fsig} in {infile}, got {actual}")
    run.models.plasma_geom.run()
    return run


def _extract_state(run: SingleRun) -> dict[str, float]:
    phys = run.data.physics
    vol = float(phys.vol_plasma)
    p_fus = float(phys.p_fusion_total_mw)
    p_alpha_dep = float(
        phys.f_p_alpha_plasma_deposited * (1.0 - phys.f_alpha_extracted) * phys.p_alpha_total_mw
    )
    p_alpha_e = float(phys.f_pden_alpha_electron_mw * vol)
    p_alpha_i = float(phys.f_pden_alpha_ions_mw * vol)
    p_rad = float(phys.p_plasma_rad_mw)
    p_sync = float(phys.p_plasma_sync_mw)
    p_brem = p_rad - p_sync
    p_trans_i = float(phys.p_ion_transport_loss_mw)
    p_trans_e = float(phys.p_electron_transport_loss_mw)
    p_th = p_trans_i + p_trans_e
    p_ohm = float(phys.p_plasma_ohmic_mw)
    p_ie = float(phys.pden_ion_electron_equilibration_mw * vol)

    p_heat_global = p_rad + p_th - p_alpha_dep
    p_aux_i = p_trans_i + p_ie - p_alpha_i
    p_aux_e = (p_trans_e + p_rad) - (p_alpha_e + p_ie + p_ohm)

    q_global = p_fus / p_heat_global if p_heat_global > 0.0 else 1000.0
    if q_global <= 0.0 or q_global > 1000.0:
        q_global = 1000.0

    q_dual = p_fus / p_aux_i if p_aux_i > 0.0 else 1000.0
    if q_dual <= 0.0 or q_dual > 1000.0:
        q_dual = 1000.0

    ti_vol = float(phys.temp_plasma_ion_vol_avg_kev)
    te_vol = float(phys.temp_plasma_electron_vol_avg_kev)
    return {
        "Vp": vol,
        "ne0": float(phys.nd_plasma_electron_on_axis),
        "Te_vol": te_vol,
        "Ti_vol": ti_vol,
        "Te0": float(phys.temp_plasma_electron_on_axis_kev),
        "Ti0": float(phys.temp_plasma_ion_on_axis_kev),
        "Ti_over_Te": ti_vol / te_vol if te_vol > 0.0 else float("nan"),
        "Zeff": float(phys.n_charge_plasma_effective_vol_avg),
        "Pfus": p_fus,
        "Pbrem": p_brem,
        "Pbrem_B11": float(phys.p_plasma_rad_boron11_mw),
        "Pbrem_ee": float(phys.p_plasma_rad_ee_brem_mw),
        "Pcycl": p_sync,
        "Prad": p_rad,
        "Pth": p_th,
        "Ptrans_i": p_trans_i,
        "Ptrans_e": p_trans_e,
        "Pohm": p_ohm,
        "P_ie": p_ie,
        "P_alpha_dep": p_alpha_dep,
        "P_alpha_i": p_alpha_i,
        "P_alpha_e": p_alpha_e,
        "Pheat_global": p_heat_global,
        "Pheat_dual": p_aux_i,
        "Paux_e": p_aux_e,
        "Qfus_global": q_global,
        "Qfus_dual": q_dual,
        "betaT": float(phys.beta_thermal_vol_avg),
        "beta_fast_alpha": float(phys.beta_fast_alpha),
        "f_alpha_ion": float(phys.f_alpha_ion),
        "tauE": float(phys.t_energy_confinement),
        "Ip_MA": float(phys.plasma_current * 1.0e-6),
        "balance_err": abs((p_aux_i + p_aux_e) - (p_heat_global - p_ohm)),
    }


def eval_forced_4x(run: SingleRun, ti0_kev: float, ni0_m3: float) -> dict[str, float]:
    """Evaluate PROCESS with forced T_i / T_e = 4 (f_T = 0.25), global balance."""
    phys = run.data.physics
    te0_kev = EHL3B["fT_forced"] * ti0_kev
    te_vol_kev = te0_kev / (1.0 + EHL3B["ST"])
    ne0_m3 = ni0_m3 * (EHL3B["f1"] * 1.0 + (1.0 - EHL3B["f1"]) * 5.0)
    ne_vol_m3 = ne0_m3 / (1.0 + EHL3B["Sn"])

    phys.f_temp_plasma_ion_electron = 1.0 / EHL3B["fT_forced"]
    phys.temp_plasma_electron_vol_avg_kev = te_vol_kev
    phys.nd_plasma_electrons_vol_avg = ne_vol_m3

    run.models.physics.run()
    return _extract_state(run)


def eval_dual_t(
    run: SingleRun,
    ti0_kev: float,
    ni0_m3: float,
    te_vol_guess: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Evaluate PROCESS with self-consistent T_e* solving electron balance P_aux,e = 0."""
    phys = run.data.physics
    ti_vol_kev = ti0_kev / (1.0 + EHL3B["ST"])
    ne0_m3 = ni0_m3 * (EHL3B["f1"] * 1.0 + (1.0 - EHL3B["f1"]) * 5.0)
    ne_vol_m3 = ne0_m3 / (1.0 + EHL3B["Sn"])

    phys.f_temp_plasma_ion_electron = 0.0
    phys.temp_plasma_ion_vol_avg_kev = ti_vol_kev
    phys.nd_plasma_electrons_vol_avg = ne_vol_m3

    def electron_residual(te_vol: float) -> float:
        phys.temp_plasma_electron_vol_avg_kev = te_vol
        run.models.physics.run()
        vol = float(phys.vol_plasma)
        p_trans_e = float(phys.p_electron_transport_loss_mw)
        p_rad = float(phys.p_plasma_rad_mw)
        p_alpha_e = float(phys.f_pden_alpha_electron_mw * vol)
        p_ie = float(phys.pden_ion_electron_equilibration_mw * vol)
        p_ohm = float(phys.p_plasma_ohmic_mw)
        return (p_trans_e + p_rad) - (p_alpha_e + p_ie + p_ohm)

    bracket = None
    if te_vol_guess is not None and np.isfinite(te_vol_guess) and te_vol_guess > 2.0:
        lo = max(1.0, te_vol_guess * 0.80)
        hi = te_vol_guess * 1.25
        r_lo = electron_residual(lo)
        r_hi = electron_residual(hi)
        if r_lo < 0.0 and r_hi > 0.0:
            bracket = (lo, hi)

    if bracket is None:
        lo = max(1.0, min(20.0, 0.1 * ti_vol_kev))
        hi = max(ti_vol_kev * 1.05, 25.0)
        r_lo = electron_residual(lo)
        while r_lo >= 0.0 and lo > 0.4:
            lo *= 0.5
            r_lo = electron_residual(lo)
        r_hi = electron_residual(hi)
        while r_hi <= 0.0 and hi < 400.0:
            hi *= 1.4
            r_hi = electron_residual(hi)
        if r_lo < 0.0 and r_hi > 0.0:
            bracket = (lo, hi)

    if bracket is not None:
        te_star = float(brentq(electron_residual, bracket[0], bracket[1], xtol=1e-4, rtol=1e-5, maxiter=50))
    else:
        te_star = float(lo if r_lo >= 0.0 else hi)

    phys.temp_plasma_electron_vol_avg_kev = te_star
    run.models.physics.run()
    return te_star, _extract_state(run)


def _ignition_stats(
    ti0_grid: np.ndarray,
    ni0_grid: np.ndarray,
    maps: dict[str, np.ndarray],
) -> dict:
    pheat = maps["Pheat"]
    pfus = maps["Pfus"]
    beta_t = maps["betaT"]
    ign = pheat <= 0.0
    p_loss_eff = np.maximum(pfus + pheat, 1e-9)
    m_ign = pfus / p_loss_eff

    TT, NN = np.meshgrid(ti0_grid, ni0_grid / 1e20, indexing="ij")

    q_raw = np.where(pheat > 0.0, pfus / np.maximum(pheat, 1e-12), np.inf)
    max_q_finite = float(np.nanmax(q_raw[np.isfinite(q_raw)])) if np.any(np.isfinite(q_raw)) else float("inf")
    max_m = float(np.nanmax(m_ign))
    max_m_idx = int(np.nanargmax(m_ign))

    base = {
        "ignited_fraction": float(np.mean(ign)),
        "high_margin_M2_fraction": float(np.mean(m_ign > 2.0)),
        "max_M": max_m,
        "at_max_M_Ti0_kev": float(TT.ravel()[max_m_idx]),
        "at_max_M_ni0_1e20": float(NN.ravel()[max_m_idx]),
        "at_max_M_Pfus_MW": float(pfus.ravel()[max_m_idx]),
        "at_max_M_Pheat_MW": float(pheat.ravel()[max_m_idx]),
        "at_max_M_betaT_pct": float(beta_t.ravel()[max_m_idx] * 100.0),
        "max_Q_in_driven_zone": max_q_finite,
        "Q_ge_1_fraction": float(np.mean((ign) | (q_raw >= 1.0))),
        "Q_ge_2_fraction": float(np.mean((ign) | (q_raw >= 2.0))),
        "Q_ge_5_fraction": float(np.mean((ign) | (q_raw >= 5.0))),
        "Q_ge_10_fraction": float(np.mean((ign) | (q_raw >= 10.0))),
    }
    if "Ti_over_Te" in maps:
        base["at_max_M_Ti_over_Te"] = float(maps["Ti_over_Te"].ravel()[max_m_idx])

    if not np.any(ign):
        base.update({
            "min_Ti0_ign_kev": None,
            "max_Ti0_ign_kev": None,
            "min_ni0_ign_1e20": None,
            "min_betaT_ign_pct": None,
        })
        return base

    min_idx = int(np.argmin(np.where(ign, beta_t, np.inf)))
    base.update({
        "min_Ti0_ign_kev": float(np.min(TT[ign])),
        "max_Ti0_ign_kev": float(np.max(TT[ign])),
        "min_ni0_ign_1e20": float(np.min(NN[ign])),
        "min_betaT_ign_pct": float(beta_t.ravel()[min_idx] * 100.0),
        "at_min_betaT_Ti0_kev": float(TT.ravel()[min_idx]),
        "at_min_betaT_ni0_1e20": float(NN.ravel()[min_idx]),
        "at_min_betaT_Pfus_MW": float(pfus.ravel()[min_idx]),
    })
    if "Ti_over_Te" in maps:
        base["at_min_betaT_Ti_over_Te"] = float(maps["Ti_over_Te"].ravel()[min_idx])
    return base


def _worker_scan_case(task: tuple[str, float, str, str, np.ndarray, np.ndarray, str]) -> tuple[str, str, dict[str, np.ndarray], dict]:
    """Scan one (case, mode) pair over the 2D (Ti0, ni0) plane."""
    case_key, fsig, infile, mode, ti0_grid, ni0_grid, tmp_root = task
    run = _init_runner(infile, fsig, tmp_root)
    nt, nn = len(ti0_grid), len(ni0_grid)

    base_fields = ("Pfus", "Pheat", "Qfus", "Pbrem", "Pcycl", "Pth", "betaT", "f_alpha_ion", "P_ie")
    fields = base_fields if mode == "forced4x" else (*base_fields, "Te0", "Ti_over_Te", "e_residual")
    maps = {k: np.full((nt, nn), np.nan, dtype=float) for k in fields}

    max_balance_err = 0.0
    max_e_res = 0.0

    for j, ni0 in enumerate(ni0_grid):
        te_prev = None
        for i, ti0 in enumerate(ti0_grid):
            if mode == "forced4x":
                st = eval_forced_4x(run, float(ti0), float(ni0))
                pheat = st["Pheat_global"]
                qval = st["Qfus_global"]
            else:
                te_star, st = eval_dual_t(run, float(ti0), float(ni0), te_vol_guess=te_prev)
                te_prev = te_star
                pheat = st["Pheat_dual"]
                qval = st["Qfus_dual"]
                maps["Te0"][i, j] = st["Te0"]
                maps["Ti_over_Te"][i, j] = st["Ti_over_Te"]
                maps["e_residual"][i, j] = st["Paux_e"]
                max_e_res = max(max_e_res, abs(st["Paux_e"]))

            maps["Pfus"][i, j] = st["Pfus"]
            maps["Pheat"][i, j] = pheat
            maps["Qfus"][i, j] = qval
            maps["Pbrem"][i, j] = st["Pbrem"]
            maps["Pcycl"][i, j] = st["Pcycl"]
            maps["Pth"][i, j] = st["Pth"]
            maps["betaT"][i, j] = st["betaT"]
            maps["f_alpha_ion"][i, j] = st["f_alpha_ion"]
            maps["P_ie"][i, j] = st["P_ie"]
            max_balance_err = max(max_balance_err, st["balance_err"])

    # Exact EHL-3B nominal point
    if mode == "forced4x":
        nom = eval_forced_4x(run, EHL3B["Ti0_nom"], EHL3B["ni0_nom"])
    else:
        _, nom = eval_dual_t(run, EHL3B["Ti0_nom"], EHL3B["ni0_nom"])

    meta = {
        "case_key": case_key,
        "f_sigma": fsig,
        "mode": mode,
        "infile": infile,
        "nominal": nom,
        "stats": _ignition_stats(ti0_grid, ni0_grid, maps),
        "max_balance_err_MW": max_balance_err,
        "max_abs_e_residual_MW": max_e_res if mode == "dualT" else None,
    }
    if mode == "dualT":
        meta["Ti_over_Te_range"] = [
            float(np.nanmin(maps["Ti_over_Te"])),
            float(np.nanmax(maps["Ti_over_Te"])),
        ]
    return case_key, mode, maps, meta


def _select_levels(candidates: list[float], vmin: float, vmax: float) -> list[float]:
    return [v for v in candidates if vmin * 1.02 < v < vmax * 0.98]


def _draw_popcon_panel(
    ax,
    ti0_grid: np.ndarray,
    ni0_grid: np.ndarray,
    maps: dict[str, np.ndarray],
    title: str,
    is_dual: bool,
    is_wide: bool = False,
    compact: bool = False,
) -> None:
    """Draw a single (Ti0, ni0) POPCON panel with bold lines, clean density & large fonts."""
    ni20 = ni0_grid / 1e20
    TT, NN = np.meshgrid(ti0_grid, ni20, indexing="ij")

    pfus = maps["Pfus"]
    pheat = maps["Pheat"]
    beta_pct = maps["betaT"] * 100.0

    theta_q = np.arctan2(pfus, pheat)
    p_loss_eff = np.maximum(pfus + pheat, 1e-6)
    m_ign = pfus / p_loss_eff

    has_ign = bool(np.nanmax(theta_q) > 0.5 * np.pi)
    has_m2 = bool(np.nanmax(m_ign) > 2.02)

    # Font & linewidth scale (generous sizing for effortless reading)
    fs_q = 11.4 if compact else 12.6
    fs_lbl = 10.4 if compact else 11.4
    fs_beta = 10.6 if compact else 11.6
    lw_ign = 3.2 if compact else 3.5
    lw_q = 2.7 if compact else 3.0
    lw_pf = 2.0 if compact else 2.2
    lw_ph = 1.9 if compact else 2.1
    lw_beta = 2.1 if compact else 2.4
    lw_ratio = 1.9 if compact else 2.1

    # 1. Self-sustained ignition shading (two-tone green split at M = 2)
    if has_ign:
        ax.contourf(
            TT, NN, m_ign,
            levels=[1.0, 2.0, 100.0],
            colors=["#ccebc5", "#74c476"],
            alpha=0.45,
            zorder=1,
        )
        ax.contour(
            TT, NN, pheat,
            levels=[0.0],
            colors=["#146c2e"],
            linewidths=lw_ign,
            zorder=6,
        )
        if has_m2:
            cs_m = ax.contour(
                TT, NN, m_ign,
                levels=[2.0],
                colors=["#005a32"],
                linestyles="--",
                linewidths=2.2,
                zorder=5,
            )
            cl_m = ax.clabel(cs_m, fmt="M=2", fontsize=fs_lbl)
            for t in cl_m:
                t.set_fontweight("bold")
                t.set_bbox({"boxstyle": "round,pad=0.10", "facecolor": "#edf8e9", "edgecolor": "none", "alpha": 0.92})

    # 2. Fusion power Pfus contours (3 clean, matched bold blue lines across both f_sigma)
    pf_max = float(np.nanmax(pfus))
    if is_wide:
        pf_cand = [100, 500, 2000, 5000]
    else:
        pf_cand = [50, 200, 500]
    pf_lv = _select_levels(pf_cand, max(0.0, float(np.nanmin(pfus))), pf_max)
    if pf_lv:
        cs_pf = ax.contour(TT, NN, pfus, levels=pf_lv, colors="#1f6fb2", linewidths=lw_pf, alpha=0.90, zorder=3)
        cl_pf = ax.clabel(cs_pf, fmt="Pfus=%.0f", fontsize=fs_lbl, inline_spacing=5)
        for t in cl_pf:
            t.set_fontweight("semibold")
            t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.80})

    # 3. Fusion gain Q contours (reduced to 3-4 bold prominent green lines)
    th_min = float(np.nanmin(theta_q))
    th_max = float(np.nanmax(theta_q))
    if has_ign:
        q_cand = [0.5, 1.0, 2.0, 10.0]
    else:
        q_max_approx = float(np.tan(min(th_max, 1.56)))
        q_cand = [0.2, 0.5, 1.0] if q_max_approx < 2.2 else [0.5, 1.0, 2.0, 5.0]
    q_lv = [q for q in q_cand if th_min + 0.02 < float(np.arctan(q)) < th_max - 0.02]
    if q_lv:
        th_lv = [float(np.arctan(q)) for q in q_lv]
        q_fmt = {
            th: (f"Q={q:.0f}" if abs(q - round(q)) < 1e-6 else f"Q={q:.1f}")
            for th, q in zip(th_lv, q_lv)
        }
        cs_q = ax.contour(TT, NN, theta_q, levels=th_lv, colors="#147a2e", linewidths=lw_q, zorder=5)
        cl_q = ax.clabel(cs_q, fmt=q_fmt, fontsize=fs_q, inline_spacing=6)
        for t in cl_q:
            t.set_fontweight("bold")
            t.set_bbox({"boxstyle": "round,pad=0.09", "facecolor": "white", "edgecolor": "none", "alpha": 0.86})

    # 4. Auxiliary heating power Pheat > 0 contours (3-4 crisp red dashed lines)
    ph_max = float(np.nanmax(pheat))
    if is_wide:
        ph_cand = [100, 500, 1500, 3000]
    elif is_dual:
        ph_cand = [50, 100, 200, 300]
    else:
        ph_cand = [10, 50, 100]
    ph_lv = [v for v in ph_cand if max(0.0, float(np.nanmin(pheat))) < v < ph_max * 0.96]
    if ph_lv:
        cs_ph = ax.contour(TT, NN, pheat, levels=ph_lv, colors="#c92a2a", linestyles="--", linewidths=lw_ph, zorder=4)
        cl_ph = ax.clabel(cs_ph, fmt="Ph=%.0f", fontsize=fs_lbl, inline_spacing=5)
        for t in cl_ph:
            t.set_fontweight("semibold")
            t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.84})

    # 5. Thermal beta contours (crisp bold teal dotted lines, clearly labeled)
    b_cand = [20, 40, 60, 80, 100, 150, 200, 300] if is_wide else [20, 40, 60, 80, 100]
    b_lv = _select_levels(b_cand, 0.0, float(np.nanmax(beta_pct)))
    if b_lv:
        cs_b = ax.contour(TT, NN, beta_pct, levels=b_lv, colors="#00838f", linestyles=":", linewidths=lw_beta, zorder=4)
        b_fmt = {lv: rf"$\beta_T$={lv:.0f}%" for lv in b_lv}
        cl_b = ax.clabel(cs_b, fmt=b_fmt, fontsize=fs_beta, inline_spacing=5)
        for t in cl_b:
            t.set_fontweight("bold")
            t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.84})

    # 6. Self-consistent Ti/Te ratio contours (Dual-T only, 4 clean purple dash-dot lines)
    if is_dual and "Ti_over_Te" in maps:
        r_vals = maps["Ti_over_Te"]
        r_cand = [1.2, 1.5, 2.0, 2.5, 3.5] if is_wide else [1.2, 1.5, 1.8, 2.2]
        r_lv = [r for r in r_cand if float(np.nanmin(r_vals)) * 1.01 < r < float(np.nanmax(r_vals)) * 0.99]
        if r_lv:
            cs_r = ax.contour(TT, NN, r_vals, levels=r_lv, colors="#7b2cbf", linestyles="-.", linewidths=lw_ratio, zorder=4)
            cl_r = ax.clabel(cs_r, fmt="Ti/Te=%.1f", fontsize=fs_lbl, inline_spacing=5)
            for t in cl_r:
                t.set_fontweight("semibold")
                t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.84})

    # 7. EHL-3B nominal marker + legend (lower-left keeps upper-right Q/ignition/beta clean)
    star = ax.plot(
        EHL3B["Ti0_nom"], EHL3B["ni0_nom"] / 1e20,
        "r*", markersize=15.5 if compact else 17.0, markeredgecolor="black", markeredgewidth=0.8,
        label="EHL-3B nominal", zorder=10,
    )[0]
    handles = [star]
    if has_ign:
        handles.append(Line2D([0], [0], color="#146c2e", lw=3.2, label=r"Ignition ($P_{\mathrm{heat}}=0, M=1$)"))
        handles.append(Patch(facecolor="#ccebc5", edgecolor="#41ab5d", alpha=0.80, label=r"Self-sustained ($1<M\leq 2$)"))
        if has_m2:
            handles.append(Patch(facecolor="#74c476", edgecolor="#005a32", alpha=0.80, label=r"High-margin ($M>2$)"))
    else:
        max_m_val = float(np.nanmax(m_ign))
        handles.append(Patch(facecolor="#f5f5f5", edgecolor="#888888", alpha=0.90, label=f"No ignition (max $M={max_m_val:.2f}$)"))

    leg = ax.legend(
        handles=handles,
        loc="lower left",
        fontsize=10.0 if compact else 11.0,
        framealpha=0.96,
        borderpad=0.45,
        handlelength=2.2,
    )
    leg.set_zorder(20)
    ax.set_xlim(float(ti0_grid[0]), float(ti0_grid[-1]))
    ax.set_ylim(float(ni20[0]), float(ni20[-1]))
    ax.set_title(title, fontsize=12.4 if compact else 13.4, fontweight="bold", pad=8)
    ax.tick_params(axis="both", labelsize=11.6 if compact else 12.4, width=1.1, length=5)
    ax.grid(True, alpha=0.26, linewidth=0.8)


def _format_nominal_line(meta: dict) -> str:
    nom = meta["nominal"]
    is_dual = meta["mode"] == "dualT"
    ph = nom["Pheat_dual"] if is_dual else nom["Pheat_global"]
    q = nom["Qfus_dual"] if is_dual else nom["Qfus_global"]
    q_str = r"\infty" if ph <= 0.0 else f"{q:.2f}"
    if is_dual:
        return (
            f"Nominal: $T_i/T_e={nom['Ti_over_Te']:.2f}$, "
            f"$P_{{\\mathrm{{fus}}}}={nom['Pfus']:.1f}$ MW, "
            f"$P_{{\\mathrm{{heat}}}}={ph:.1f}$ MW, $Q={q_str}$"
        )
    return (
        f"Nominal ($T_i/T_e=4$): "
        f"$P_{{\\mathrm{{fus}}}}={nom['Pfus']:.1f}$ MW, "
        f"$P_{{\\mathrm{{heat}}}}={ph:.1f}$ MW, $Q={q_str}$"
    )


def _build_contour_legend_handles(include_ratio: bool) -> list[Line2D]:
    handles = [
        Line2D([0], [0], color="#1f6fb2", lw=2.4, label=r"$P_{\mathrm{fus}}$ [MW]"),
        Line2D([0], [0], color="#147a2e", lw=3.0, label=r"$Q_{\mathrm{fus}} = P_{\mathrm{fus}}/P_{\mathrm{heat}}$"),
        Line2D([0], [0], color="#c92a2a", lw=2.3, ls="--", label=r"$P_{\mathrm{heat}}$ [MW]"),
        Line2D([0], [0], color="#00838f", lw=2.5, ls=":", label=r"$\beta_T$ [%]"),
    ]
    if include_ratio:
        handles.append(Line2D([0], [0], color="#7b2cbf", lw=2.3, ls="-.", label=r"$T_i/T_e$ (Dual-T)"))
    return handles


def plot_all_figures(
    ti0_grid: np.ndarray,
    ni0_grid: np.ndarray,
    all_maps: dict[tuple[str, str], dict[str, np.ndarray]],
    all_metas: dict[tuple[str, str], dict],
    out_dir: Path,
    *,
    is_wide: bool = False,
    export_standalone: bool = True,
) -> list[Path]:
    saved: list[Path] = []
    wtag = "_wide" if is_wide else ""
    param_line = (
        r"$R_0=3.2\,$m, $A=1.7$, $\kappa=2.5$, $B_0=4\,$T, "
        r"$S_n=S_T=2$, $f_p=0.9$, $f_B=0.1$, $\tau_E=25\,$s, Tentori–Belloni 2023"
    )

    # 1. Per-mode 1x2 comparison figures (Forced 4x separate, Dual-T separate)
    mode_specs = (
        (
            "forced4x",
            False,
            "Forced $4\\times$ Hot-Ion Mode ($T_i/T_e = 4$, Global Balance, No $P_{ie}$)",
            f"popcon_ehl3b_forced4x_fsig1p0_vs_1p6{wtag}.png",
        ),
        (
            "dualT",
            True,
            "Dual-T Self-Consistent Mode ($P_{\\mathrm{aux},e}=0$ with $P_{ie}$ Exchange)",
            f"popcon_ehl3b_dualT_fsig1p0_vs_1p6{wtag}.png",
        ),
    )

    for mode, is_dual, mode_title, fname in mode_specs:
        fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.0), sharey=True)
        for ax, c in zip(axes, CASES):
            key = c["key"]
            meta = all_metas[(key, mode)]
            panel_title = f"{c['long_label']}\n{_format_nominal_line(meta)}"
            _draw_popcon_panel(
                ax, ti0_grid, ni0_grid, all_maps[(key, mode)],
                panel_title, is_dual=is_dual, is_wide=is_wide, compact=False,
            )
            ax.set_xlabel(r"On-axis ion temperature $T_{i0}$ [keV]", fontsize=13.8, fontweight="bold")
        axes[0].set_ylabel(r"On-axis ion density $n_{i0}$ [$10^{20}\,\mathrm{m}^{-3}$]", fontsize=13.8, fontweight="bold")

        fig.suptitle(
            f"EHL-3B $(n_{{i0}}, T_{{i0}})$ POPCON — {mode_title}\n{param_line}",
            fontsize=14.4,
            fontweight="bold",
            y=0.975,
        )
        fig.legend(
            handles=_build_contour_legend_handles(include_ratio=is_dual),
            loc="lower center",
            ncol=5 if is_dual else 4,
            fontsize=12.0,
            frameon=True,
            framealpha=0.96,
            handlelength=2.8,
            columnspacing=1.8,
            bbox_to_anchor=(0.5, 0.008),
        )
        fig.tight_layout(rect=(0.0, 0.068, 1.0, 0.895))
        p = out_dir / fname
        fig.savefig(p, dpi=220)
        plt.close(fig)
        saved.append(p)
        print(f"Saved: {p}")

    # 2. Combined 2x2 overview figure
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 12.8), sharex=True, sharey=True)
    for row_idx, (mode, is_dual, row_label) in enumerate((
        ("forced4x", False, r"Forced $4\times$ Hot-Ion ($T_i/T_e=4$, no $P_{ie}$)"),
        ("dualT", True, r"Dual-T Self-Consistent (with $P_{ie}$)"),
    )):
        for col_idx, c in enumerate(CASES):
            key = c["key"]
            meta = all_metas[(key, mode)]
            ax = axes[row_idx, col_idx]
            panel_title = f"{row_label}  |  {c['short_title']}\n{_format_nominal_line(meta)}"
            _draw_popcon_panel(
                ax, ti0_grid, ni0_grid, all_maps[(key, mode)],
                panel_title, is_dual=is_dual, is_wide=is_wide, compact=True,
            )
    for ax in axes[1, :]:
        ax.set_xlabel(r"On-axis ion temperature $T_{i0}$ [keV]", fontsize=13.5, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"On-axis ion density $n_{i0}$ [$10^{20}\,\mathrm{m}^{-3}$]", fontsize=13.5, fontweight="bold")

    fig.suptitle(
        r"EHL-3B $(n_{i0}, T_{i0})$ POPCON: $f_\sigma = 1.0$ (No Gain) vs $f_\sigma = 1.6$ (Spin-Polarized Gain)"
        + f"\n{param_line}",
        fontsize=14.6,
        fontweight="bold",
        y=0.982,
    )
    fig.legend(
        handles=_build_contour_legend_handles(include_ratio=True),
        loc="lower center",
        ncol=5,
        fontsize=12.0,
        frameon=True,
        framealpha=0.96,
        handlelength=2.8,
        columnspacing=1.8,
        bbox_to_anchor=(0.5, 0.006),
    )
    fig.tight_layout(rect=(0.0, 0.044, 1.0, 0.928))
    ov_path = out_dir / f"popcon_ehl3b_fsig1p0_vs_1p6_overview{wtag}.png"
    fig.savefig(ov_path, dpi=220)
    plt.close(fig)
    saved.append(ov_path)
    print(f"Saved: {ov_path}")

    # 3. 4 standalone single-panel PNGs (for the standard window)
    if export_standalone:
        for mode, is_dual, mode_short in (
            ("forced4x", False, r"Forced $4\times$ Hot-Ion ($T_i/T_e=4$, Global)"),
            ("dualT", True, r"Dual-T Self-Consistent (with $P_{ie}$)"),
        ):
            for c in CASES:
                key = c["key"]
                meta = all_metas[(key, mode)]
                fig_s, ax_s = plt.subplots(1, 1, figsize=(9.2, 7.6))
                _draw_popcon_panel(
                    ax_s, ti0_grid, ni0_grid, all_maps[(key, mode)],
                    f"EHL-3B POPCON — {mode_short} | {c['short_title']}\n{_format_nominal_line(meta)}",
                    is_dual=is_dual, is_wide=is_wide, compact=False,
                )
                ax_s.set_xlabel(r"On-axis ion temperature $T_{i0}$ [keV]", fontsize=13.8, fontweight="bold")
                ax_s.set_ylabel(r"On-axis ion density $n_{i0}$ [$10^{20}\,\mathrm{m}^{-3}$]", fontsize=13.8, fontweight="bold")
                fig_s.legend(
                    handles=_build_contour_legend_handles(include_ratio=is_dual),
                    loc="lower center",
                    ncol=5 if is_dual else 4,
                    fontsize=11.0,
                    frameon=True,
                    framealpha=0.96,
                    handlelength=2.4,
                    columnspacing=1.4,
                    bbox_to_anchor=(0.5, 0.008),
                )
                fig_s.tight_layout(rect=(0.0, 0.068, 1.0, 1.0))
                sp = out_dir / f"popcon_ehl3b_{mode}_{key}{wtag}.png"
                fig_s.savefig(sp, dpi=220)
                plt.close(fig_s)
                saved.append(sp)
                print(f"Saved: {sp}")

    return saved


def run_grid_scan(
    input_dir: Path,
    out_dir: Path,
    ti_min: float,
    ti_max: float,
    ni_min: float,
    ni_max: float,
    n_grid: int,
    *,
    is_wide: bool,
    replot: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[str, str], dict[str, np.ndarray]], dict[tuple[str, str], dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wtag = "_wide" if is_wide else ""
    npz_path = out_dir / f"ehl3b_popcon_fsig1p0_1p6_grid{wtag}.npz"
    meta_path = out_dir / f"ehl3b_popcon_fsig1p0_1p6_summary{wtag}.json"

    if replot and npz_path.exists() and meta_path.exists():
        print(f"Loading cached grid from {npz_path}")
        cache = np.load(npz_path)
        summary = json.loads(meta_path.read_text(encoding="utf-8"))
        ti0_grid = cache["ti0_grid"]
        ni0_grid = cache["ni0_grid"]
        all_maps = {}
        all_metas = {}
        for c in CASES:
            for mode in ("forced4x", "dualT"):
                prefix = f"{c['key']}_{mode}_"
                all_maps[(c["key"], mode)] = {
                    k[len(prefix):]: cache[k] for k in cache.files if k.startswith(prefix)
                }
                all_metas[(c["key"], mode)] = summary["results"][f"{c['key']}_{mode}"]
        return ti0_grid, ni0_grid, all_maps, all_metas

    ti0_grid = np.linspace(ti_min, ti_max, n_grid)
    ni0_grid = np.linspace(ni_min * 1e20, ni_max * 1e20, n_grid)

    tmp_root = out_dir / ".tmp_popcon"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for c in CASES:
        infile = str(input_dir / c["infile"])
        for mode in ("forced4x", "dualT"):
            tasks.append((c["key"], c["fsig"], infile, mode, ti0_grid, ni0_grid, str(tmp_root)))

    print(
        f"Running 4 parallel {n_grid}x{n_grid} POPCON scans "
        f"(Ti0 in [{ti_min:.0f}, {ti_max:.0f}] keV, ni0 in [{ni_min:.2f}, {ni_max:.2f}]e20 m^-3)...",
        flush=True,
    )
    all_maps: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    all_metas: dict[tuple[str, str], dict] = {}
    try:
        with ProcessPoolExecutor(max_workers=4) as ex:
            for case_key, mode, maps, meta in ex.map(_worker_scan_case, tasks):
                all_maps[(case_key, mode)] = maps
                all_metas[(case_key, mode)] = meta
                st = meta["stats"]
                nom = meta["nominal"]
                ph_nom = nom["Pheat_dual"] if mode == "dualT" else nom["Pheat_global"]
                q_nom = nom["Qfus_dual"] if mode == "dualT" else nom["Qfus_global"]
                print(
                    f"  done [{case_key} | {mode:8s}]: "
                    f"nom Pfus={nom['Pfus']:.1f} MW, Pheat={ph_nom:.1f} MW, Q={q_nom:.2f}, "
                    f"Ti/Te={nom['Ti_over_Te']:.2f} | "
                    f"ign_frac={st['ignited_fraction']*100:.1f}%, max_M={st['max_M']:.3f}, "
                    f"max_bal_err={meta['max_balance_err_MW']:.2e} MW",
                    flush=True,
                )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    payload: dict[str, np.ndarray] = {"ti0_grid": ti0_grid, "ni0_grid": ni0_grid}
    for (ck, mode), maps in all_maps.items():
        for fk, arr in maps.items():
            payload[f"{ck}_{mode}_{fk}"] = arr
    np.savez_compressed(npz_path, **payload)

    summary = {
        "preset": "ehl-3b",
        "baseline_params": EHL3B,
        "xsec_model": "Tentori-Belloni 2023 (i_p11b_xsec_model=2)",
        "sync_model": "Trubnikov radial profile (i_sync_rad_model=1, f_sync_reflect=0.95)",
        "scan_range": {
            "Ti0_kev": [float(ti_min), float(ti_max)],
            "ni0_1e20": [float(ni_min), float(ni_max)],
            "grid": [n_grid, n_grid],
            "wide": is_wide,
        },
        "results": {f"{ck}_{mode}": meta for (ck, mode), meta in all_metas.items()},
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved NPZ cache: {npz_path}")
    print(f"Saved JSON summary: {meta_path}")
    return ti0_grid, ni0_grid, all_maps, all_metas


def main() -> None:
    parser = argparse.ArgumentParser(description="EHL-3B POPCON comparison for f_sigma = 1.0 vs 1.6")
    parser.add_argument("--replot", action="store_true", help="Replot from cached NPZ/JSON without rerunning PROCESS")
    parser.add_argument("--grid", type=int, default=45, help="Grid points per axis (default: 45)")
    parser.add_argument("--ti-min", type=float, default=40.0, help="Min on-axis Ti0 [keV] (default: 40)")
    parser.add_argument("--ti-max", type=float, default=350.0, help="Max on-axis Ti0 [keV] (default: 350)")
    parser.add_argument("--ni-min", type=float, default=0.5, help="Min on-axis ni0 [1e20 m^-3] (default: 0.5)")
    parser.add_argument("--ni-max", type=float, default=3.5, help="Max on-axis ni0 [1e20 m^-3] (default: 3.5)")
    parser.add_argument("--wide-also", action="store_true", help="Also run wide scan [40, 600] keV x [0.5, 10.0]e20")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing ehl3b_fsig1p0.IN.DAT and ehl3b_fsig1p6.IN.DAT",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for PNGs, NPZ cache, and JSON summary",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unified EHL-3B window bounded by beta_T <= 100%: Ti0 in [40, 350] keV, ni0 in [0.5, 3.5]e20 m^-3
    #    (dual-T max betaT ~ 96.4%; forced 4x max betaT ~ 75.1%)
    ti_std, ni_std, maps_std, metas_std = run_grid_scan(
        input_dir, out_dir, args.ti_min, args.ti_max, args.ni_min, args.ni_max, args.grid, is_wide=False, replot=args.replot
    )
    plot_all_figures(ti_std, ni_std, maps_std, metas_std, out_dir, is_wide=False, export_standalone=True)

    # 2. Optional wide exploratory window: Ti0 in [40, 600] keV, ni0 in [0.5, 10.0]e20 m^-3
    if args.wide_also:
        ti_w, ni_w, maps_w, metas_w = run_grid_scan(
            input_dir, out_dir, 40.0, 600.0, 0.5, 10.0, args.grid, is_wide=True, replot=args.replot
        )
        plot_all_figures(ti_w, ni_w, maps_w, metas_w, out_dir, is_wide=True, export_standalone=False)


if __name__ == "__main__":
    main()
