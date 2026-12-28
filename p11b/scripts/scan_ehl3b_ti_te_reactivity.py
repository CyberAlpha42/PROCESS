"""EHL-3B (Ti0, Te0) 2D plane comparison for f_sigma = 1.0 vs 1.6 (streamlined, bold styling).

Evaluates PROCESS (p11b-main) at fixed EHL-3B nominal density (ni0 = 2.5e20 m^-3,
tauE = 25 s, Sn = ST = 2, f_p = 0.9, f_B = 0.1, Tentori-Belloni 2023 xsec,
Trubnikov radial synchrotron, B11 + e-e relativistic bremsstrahlung) for:
  - f_sigma = 1.0 (ehl3b_fsig1p0.IN.DAT): No reactivity gain
  - f_sigma = 1.6 (ehl3b_fsig1p6.IN.DAT): Possible spin-polarized fuel gain

Produces clean, decluttered, large-font figures under ``p11b/outputs/ti_te_reactivity/`` by default:
  - ti_te_ehl3b_global_fsig1p0_vs_1p6.png   (1x2: Global balance, no P_ie)
  - ti_te_ehl3b_dualT_fsig1p0_vs_1p6.png    (1x2: Dual-T self-consistent, with P_ie)
  - ti_te_ehl3b_fsig1p0_vs_1p6_overview.png (2x2: Global top row, Dual-T bottom row)
  - 4 standalone single-panel PNGs:
      ti_te_ehl3b_global_fsig1p0.png, ti_te_ehl3b_global_fsig1p6.png,
      ti_te_ehl3b_dualT_fsig1p0.png,  ti_te_ehl3b_dualT_fsig1p6.png
  - Cached NPZ grid & JSON numerical summary.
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
DEFAULT_OUT_DIR = P11B_DIR / "outputs" / "ti_te_reactivity"
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import RegularGridInterpolator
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
    "Ti0_nom": 140.0,
    "Te0_nom": 35.0,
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

FIELDS = (
    "Pfus",
    "Pbrem",
    "Pcycl",
    "Prad",
    "Pth",
    "P_ie",
    "Pheat_global",
    "Paux_i",
    "Paux_e",
    "betaT",
    "f_alpha_ion",
)


def _init_runner(infile: str, expected_fsig: float, tmp_root: str) -> SingleRun:
    Path(tmp_root).mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="proc_tite_", dir=tmp_root))
    atexit.register(shutil.rmtree, tmp_dir, True)
    tmp_in = tmp_dir / Path(infile).name
    shutil.copy2(infile, tmp_in)
    run = SingleRun(str(tmp_in))
    actual = float(run.data.physics.f_p11b_reactivity_mult)
    if abs(actual - expected_fsig) > 1e-9:
        raise ValueError(f"Expected f_p11b_reactivity_mult={expected_fsig} in {infile}, got {actual}")
    run.data.physics.f_temp_plasma_ion_electron = 0.0
    run.models.plasma_geom.run()
    return run


def eval_ti_te_point(run: SingleRun, ti0_kev: float, te0_kev: float, ni0_m3: float) -> dict[str, float]:
    phys = run.data.physics
    st = EHL3B["ST"]
    sn = EHL3B["Sn"]
    f1 = EHL3B["f1"]

    phys.f_temp_plasma_ion_electron = 0.0
    phys.temp_plasma_ion_vol_avg_kev = ti0_kev / (1.0 + st)
    phys.temp_plasma_electron_vol_avg_kev = te0_kev / (1.0 + st)
    phys.nd_plasma_electrons_vol_avg = (ni0_m3 * (f1 * 1.0 + (1.0 - f1) * 5.0)) / (1.0 + sn)

    run.models.physics.run()

    vol = float(phys.vol_plasma)
    p_fus = float(phys.p_fusion_total_mw)
    p_alpha_dep = float(
        phys.f_p_alpha_plasma_deposited * (1.0 - phys.f_alpha_extracted) * phys.p_alpha_total_mw
    )
    p_alpha_i = float(phys.f_pden_alpha_ions_mw * vol)
    p_alpha_e = float(phys.f_pden_alpha_electron_mw * vol)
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

    return {
        "Pfus": p_fus,
        "Pbrem": p_brem,
        "Pcycl": p_sync,
        "Prad": p_rad,
        "Pth": p_th,
        "P_ie": p_ie,
        "Pheat_global": p_heat_global,
        "Paux_i": p_aux_i,
        "Paux_e": p_aux_e,
        "betaT": float(phys.beta_thermal_vol_avg),
        "f_alpha_ion": float(phys.f_alpha_ion),
        "balance_err": abs((p_aux_i + p_aux_e) - (p_heat_global - p_ohm)),
    }


def solve_te0_star(run: SingleRun, ti0_kev: float, ni0_m3: float) -> tuple[float, dict[str, float]]:
    def res(te0_val: float) -> float:
        return eval_ti_te_point(run, ti0_kev, te0_val, ni0_m3)["Paux_e"]

    lo = max(3.0, min(30.0, 0.1 * ti0_kev))
    hi = ti0_kev * 1.05
    r_lo = res(lo)
    while r_lo >= 0.0 and lo > 1.0:
        lo *= 0.5
        r_lo = res(lo)
    r_hi = res(hi)
    while r_hi <= 0.0 and hi < 600.0:
        hi *= 1.3
        r_hi = res(hi)
    if r_lo < 0.0 and r_hi > 0.0:
        te_star = float(brentq(res, lo, hi, xtol=1e-3, rtol=1e-5, maxiter=50))
    else:
        te_star = float(lo if r_lo >= 0.0 else hi)
    return te_star, eval_ti_te_point(run, ti0_kev, te_star, ni0_m3)


def _worker_scan_ti_te(task: tuple[str, float, str, np.ndarray, np.ndarray, float, str]) -> tuple[str, dict[str, np.ndarray], dict]:
    case_key, fsig, infile, ti0_grid, te0_grid, ni0_m3, tmp_root = task
    run = _init_runner(infile, fsig, tmp_root)
    nt, ne = len(ti0_grid), len(te0_grid)
    maps = {k: np.full((nt, ne), np.nan, dtype=float) for k in FIELDS}

    max_err = 0.0
    for i, ti0 in enumerate(ti0_grid):
        for j, te0 in enumerate(te0_grid):
            st = eval_ti_te_point(run, float(ti0), float(te0), ni0_m3)
            for k in FIELDS:
                maps[k][i, j] = st[k]
            max_err = max(max_err, st["balance_err"])

    nom_global = eval_ti_te_point(run, EHL3B["Ti0_nom"], EHL3B["Te0_nom"], ni0_m3)
    te0_star_nom, nom_dual = solve_te0_star(run, EHL3B["Ti0_nom"], ni0_m3)

    paux_e = maps["Paux_e"]
    paux_i = maps["Paux_i"]
    pheat_g = maps["Pheat_global"]
    pfus = maps["Pfus"]
    feasible = (paux_e >= 0.0) & (paux_i >= 0.0)
    both_neg = (paux_e <= 0.0) & (paux_i <= 0.0)

    pheat_feas = np.where(feasible, paux_i + paux_e, np.nan)
    q_feas = np.where(feasible & (pheat_feas > 0.0), pfus / np.maximum(pheat_feas, 1e-12), np.nan)
    max_q_dual = float(np.nanmax(q_feas)) if np.any(np.isfinite(q_feas)) else 0.0

    m_g = pfus / np.maximum(pfus + pheat_g, 1e-9)
    m_d = np.where(feasible | both_neg, pfus / np.maximum(pfus + paux_i + paux_e, 1e-9), np.nan)

    meta = {
        "case_key": case_key,
        "f_sigma": fsig,
        "infile": infile,
        "ni0_m3": ni0_m3,
        "max_balance_err_MW": max_err,
        "nominal_global": nom_global,
        "nominal_dualT_Te0_star_kev": te0_star_nom,
        "nominal_dualT_Ti_over_Te": EHL3B["Ti0_nom"] / te0_star_nom,
        "nominal_dualT": nom_dual,
        "stats": {
            "global_ignited_frac": float(np.mean(pheat_g <= 0.0)),
            "global_max_M": float(np.nanmax(m_g)),
            "dualT_feasible_frac": float(np.mean(feasible)),
            "dualT_e_cool_frac": float(np.mean((paux_e < 0.0) & (paux_i > 0.0))),
            "dualT_i_cool_frac": float(np.mean((paux_i < 0.0) & (paux_e > 0.0))),
            "dualT_ignited_frac": float(np.mean(both_neg)),
            "dualT_max_Q_feasible": max_q_dual,
            "dualT_max_M_feasible": float(np.nanmax(m_d)) if np.any(np.isfinite(m_d)) else 0.0,
            "max_betaT_pct": float(np.nanmax(maps["betaT"]) * 100.0),
        },
    }
    return case_key, maps, meta


def _upsample(ti0_grid: np.ndarray, te0_grid: np.ndarray, maps: dict[str, np.ndarray], n_fine: int = 241):
    ti_f = np.linspace(float(ti0_grid[0]), float(ti0_grid[-1]), n_fine)
    te_f = np.linspace(float(te0_grid[0]), float(te0_grid[-1]), n_fine)
    TT, EE = np.meshgrid(ti_f, te_f, indexing="ij")
    pts = np.stack([TT.ravel(), EE.ravel()], axis=-1)
    out = {}
    for k, arr in maps.items():
        out[k] = RegularGridInterpolator((ti0_grid, te0_grid), arr, method="cubic")(pts).reshape(TT.shape)
    return ti_f, te_f, TT, EE, out


def _draw_ratio_rays(ax, ti_max: float, te_max: float, compact: bool = False) -> None:
    """Draw 3 clean constant Ti/Te rays: Ti=Te, Ti/Te=2, Ti/Te=4."""
    ti_line = np.linspace(0.0, ti_max, 200)
    fs = 10.6 if compact else 11.4
    for r in (1.0, 2.0, 4.0):
        te_line = ti_line / r
        is_eq = (r == 1.0)
        ax.plot(
            ti_line, te_line,
            ls="--" if is_eq else ":",
            lw=1.7 if is_eq else 1.4,
            color="#555555" if is_eq else "#777777",
            alpha=0.80,
            zorder=2,
        )
        if ti_max / r <= te_max:
            lx = ti_max * 0.985
            ly = lx / r
            ha, va = "right", "bottom"
        else:
            ly = te_max * 0.975
            lx = ly * r
            ha, va = "left", "top"
        lbl = r"$T_i=T_e$" if is_eq else rf"$T_i/T_e={r:g}$"
        ax.text(
            lx, ly, lbl,
            fontsize=fs, fontweight="bold", color="#333333",
            ha=ha, va=va,
            bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=9,
        )


def _select_levels(candidates: list[float], vmin: float, vmax: float) -> list[float]:
    return [v for v in candidates if vmin * 1.03 < v < vmax * 0.97]


def _draw_global_panel(
    ax,
    ti_f: np.ndarray,
    te_f: np.ndarray,
    TT: np.ndarray,
    EE: np.ndarray,
    maps: dict[str, np.ndarray],
    title: str,
    compact: bool = False,
) -> None:
    """Streamlined Global Balance (no P_ie) panel: bold lines, minimal text."""
    ti_min, ti_max = float(ti_f[0]), float(ti_f[-1])
    te_min, te_max = float(te_f[0]), float(te_f[-1])

    pfus = maps["Pfus"]
    pheat = maps["Pheat_global"]
    beta_pct = maps["betaT"] * 100.0
    theta_q = np.arctan2(pfus, pheat)
    has_ign = bool(np.nanmax(theta_q) > 0.5 * np.pi)

    fs_q = 11.6 if compact else 12.6
    fs_lbl = 10.6 if compact else 11.4
    lw_ign = 3.2 if compact else 3.5
    lw_q = 2.8 if compact else 3.0
    lw_ph = 2.0 if compact else 2.2
    lw_pf = 1.9 if compact else 2.1
    lw_beta = 2.0 if compact else 2.3

    # 1. Apparent ignited zone (Pheat_global <= 0)
    if has_ign:
        ax.contourf(TT, EE, theta_q, levels=[0.5 * np.pi, np.pi], colors=["#c7e9c0"], alpha=0.50, zorder=1)
        ax.contour(TT, EE, pheat, levels=[0.0], colors=["#146c2e"], linewidths=lw_ign, zorder=6)

    # 2. Only 2 clean, matched vertical Pfus lines (100, 200 MW) placed cleanly below the legend
    pf_lv = _select_levels([100, 200], 0.0, float(np.nanmax(pfus)))
    if pf_lv:
        cs_pf = ax.contour(TT, EE, pfus, levels=pf_lv, colors="#1f6fb2", linewidths=lw_pf, alpha=0.85, zorder=3)
        manual_pf = []
        for idx_lv, lv in enumerate(pf_lv):
            ti_x = float(ti_f[int(np.argmin(np.abs(pfus[:, 0] - lv)))])
            y_frac = 0.68 if ti_x > ti_min + 0.42 * (ti_max - ti_min) else 0.62
            manual_pf.append((ti_x, te_min + y_frac * (te_max - te_min)))
        cl_pf = ax.clabel(cs_pf, fmt="Pfus=%.0f", fontsize=fs_lbl, manual=manual_pf)
        for t in cl_pf:
            t.set_fontweight("semibold")
            t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.86})

    # 3. Clean thermal beta contours (20%, 40%, 60%)
    b_lv = _select_levels([20, 40, 60], 0.0, float(np.nanmax(beta_pct)))
    if b_lv:
        cs_b = ax.contour(TT, EE, beta_pct, levels=b_lv, colors="#00838f", linestyles=":", linewidths=lw_beta, zorder=3)
        b_fmt = {lv: rf"$\beta_T$={lv:.0f}%" for lv in b_lv}
        cl_b = ax.clabel(cs_b, fmt=b_fmt, fontsize=fs_lbl, inline_spacing=5)
        for t in cl_b:
            t.set_fontweight("bold")
            t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.84})

    # 4. Bold green Q contours (only 3 levels: 0.5, 1, 5)
    q_lv = [q for q in [0.5, 1.0, 5.0] if float(np.nanmin(theta_q)) + 0.02 < float(np.arctan(q)) < float(np.nanmax(theta_q)) - 0.02]
    if q_lv:
        th_lv = [float(np.arctan(q)) for q in q_lv]
        q_fmt = {th: (f"Q={q:.0f}" if abs(q - round(q)) < 1e-6 else f"Q={q:.1f}") for th, q in zip(th_lv, q_lv)}
        cs_q = ax.contour(TT, EE, theta_q, levels=th_lv, colors="#147a2e", linewidths=lw_q, zorder=5)
        cl_q = ax.clabel(cs_q, fmt=q_fmt, fontsize=fs_q, inline_spacing=6)
        for t in cl_q:
            t.set_fontweight("bold")
            t.set_bbox({"boxstyle": "round,pad=0.09", "facecolor": "white", "edgecolor": "none", "alpha": 0.88})

    # 5. Bold red dashed Pheat contours (only 2-3 levels: 100, 250)
    ph_lv = _select_levels([100, 250], 0.0, float(np.nanmax(pheat)))
    if ph_lv:
        cs_ph = ax.contour(TT, EE, pheat, levels=ph_lv, colors="#c92a2a", linestyles="--", linewidths=lw_ph, zorder=4)
        cl_ph = ax.clabel(cs_ph, fmt="Ph=%.0f", fontsize=fs_lbl, inline_spacing=5)
        for t in cl_ph:
            t.set_fontweight("semibold")
            t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.86})

    _draw_ratio_rays(ax, ti_max, te_max, compact=compact)

    # 6. Nominal EHL-3B star (no wordy callout box — numbers are in panel title)
    star = ax.plot(
        EHL3B["Ti0_nom"], EHL3B["Te0_nom"],
        "r*", markersize=16.0 if compact else 17.5, markeredgecolor="black", markeredgewidth=0.8,
        label=r"EHL-3B nominal ($T_i/T_e=4$)", zorder=10,
    )[0]
    handles = [star]
    if has_ign:
        handles.append(Line2D([0], [0], color="#146c2e", lw=3.2, label=r"Apparent ignition ($P_{\mathrm{heat}}=0$)"))
        handles.append(Patch(facecolor="#c7e9c0", edgecolor="#146c2e", alpha=0.75, label=r"Apparent ignited ($P_{\mathrm{heat}}\leq 0$)"))
    leg = ax.legend(handles=handles, loc="upper left", fontsize=10.0 if compact else 10.8, framealpha=0.96, handlelength=2.1)
    leg.set_zorder(20)

    ax.set_xlim(ti_min, ti_max)
    ax.set_ylim(te_min, te_max)
    ax.set_title(title, fontsize=12.4 if compact else 13.4, fontweight="bold", pad=8)
    ax.tick_params(axis="both", labelsize=11.6 if compact else 12.4, width=1.1, length=5)
    ax.grid(True, alpha=0.25, linewidth=0.8)


def _draw_dual_panel(
    ax,
    ti_f: np.ndarray,
    te_f: np.ndarray,
    TT: np.ndarray,
    EE: np.ndarray,
    maps: dict[str, np.ndarray],
    te0_star_nom: float,
    title: str,
    compact: bool = False,
    q_levels: list[float] | None = None,
) -> None:
    """Streamlined 5-region Dual-T Self-Consistent map (Stix + f_alpha,i in [0, 1] hard bounds)."""
    ti_min, ti_max = float(ti_f[0]), float(ti_f[-1])
    te_min, te_max = float(te_f[0]), float(te_f[-1])

    pfus = maps["Pfus"]
    p_ie = maps["P_ie"]
    paux_e_stix = maps["Paux_e"]
    paux_i_stix = maps["Paux_i"]
    f_ai_stix = maps["f_alpha_ion"]
    beta_pct = maps["betaT"] * 100.0

    # Exact no-alpha hard channel bounds (f_alpha,i = 0 for ions, f_alpha,i = 1 for electrons):
    #   P_aux,i(0) = P_trans,i + P_ie             (< 0 iff P_{e->i} > P_trans,i)
    #   P_aux,e(1) = P_rad + P_trans,e - P_ie     (< 0 iff P_ie > P_rad + P_trans,e)
    paux_i_hard = paux_i_stix + f_ai_stix * pfus
    paux_e_hard = paux_e_stix + (1.0 - f_ai_stix) * pfus
    p_tot = paux_i_stix + paux_e_stix

    # 5-region partition (+ Region 6 ignited if p_tot <= 0 enters the reachable envelope)
    r1_hard_i = paux_i_hard < 0.0
    r5_hard_e = paux_e_hard < 0.0
    r6_ign = (~r1_hard_i) & (~r5_hard_e) & (p_tot <= 0.0)
    reachable = (~r1_hard_i) & (~r5_hard_e) & (p_tot > 0.0)
    r2_a2e = reachable & (paux_i_stix < 0.0)
    r4_a2i = reachable & (paux_e_stix < 0.0)

    fs_q = 11.4 if compact else 12.4
    fs_lbl = 10.4 if compact else 11.2
    fs_reg = 10.6 if compact else 11.6
    lw_hard = 3.1 if compact else 3.5
    lw_stix = 2.3 if compact else 2.6
    lw_q = 2.7 if compact else 3.0
    lw_pie = 1.8 if compact else 2.0
    lw_beta = 1.9 if compact else 2.2

    # 1. Shaded regions: ONLY true no-alpha hard forbidden zones (Regions 1 & 5) are hatched
    ax.contourf(TT, EE, r1_hard_i.astype(float), levels=[0.5, 1.5], colors=["#d7e5f5"], alpha=0.78, zorder=1)
    with plt.rc_context({"hatch.linewidth": 0.72}):
        cs_h1 = ax.contourf(TT, EE, r1_hard_i.astype(float), levels=[0.5, 1.5], colors="none", hatches=["\\\\"], zorder=2)
        cs_h1.set_edgecolor("#7d9dc2")

    ax.contourf(TT, EE, r2_a2e.astype(float), levels=[0.5, 1.5], colors=["#e6f4ff"], alpha=0.88, zorder=1)
    ax.contourf(TT, EE, r4_a2i.astype(float), levels=[0.5, 1.5], colors=["#fff0d6"], alpha=0.92, zorder=1)

    ax.contourf(TT, EE, r5_hard_e.astype(float), levels=[0.5, 1.5], colors=["#fae0e0"], alpha=0.76, zorder=1)
    with plt.rc_context({"hatch.linewidth": 0.72}):
        cs_h5 = ax.contourf(TT, EE, r5_hard_e.astype(float), levels=[0.5, 1.5], colors="none", hatches=["//"], zorder=2)
        cs_h5.set_edgecolor("#d27d7d")

    has_ign = bool(np.any(r6_ign))
    if has_ign:
        ax.contourf(TT, EE, r6_ign.astype(float), levels=[0.5, 1.5], colors=["#b7e4b5"], alpha=0.82, zorder=2)

    # 2. Four crisp channel boundaries (solid = hard no-alpha bounds, dashed/black = Stix bounds)
    if float(np.nanmin(paux_i_hard)) < 0.0 < float(np.nanmax(paux_i_hard)):
        ax.contour(TT, EE, paux_i_hard, levels=[0.0], colors=["#1b4f8a"], linewidths=lw_hard, zorder=7)
    if float(np.nanmin(paux_i_stix)) < 0.0 < float(np.nanmax(paux_i_stix)):
        ax.contour(TT, EE, paux_i_stix, levels=[0.0], colors=["#2c7bb6"], linestyles="--", linewidths=lw_stix, zorder=7)
    if float(np.nanmin(paux_e_stix)) < 0.0 < float(np.nanmax(paux_e_stix)):
        ax.contour(TT, EE, paux_e_stix, levels=[0.0], colors=["#111111"], linewidths=lw_stix, zorder=7)
    if float(np.nanmin(paux_e_hard)) < 0.0 < float(np.nanmax(paux_e_hard)):
        ax.contour(TT, EE, paux_e_hard, levels=[0.0], colors=["#9b1c1c"], linewidths=lw_hard, zorder=7)

    # 3. Only 2 clean P_ie contours (300, 1500 MW)
    pie_lv = _select_levels([300, 1500], 0.0, float(np.nanmax(p_ie)))
    if pie_lv:
        cs_pie = ax.contour(
            TT, EE, p_ie, levels=pie_lv, colors="#7b2cbf", linestyles="-.", linewidths=lw_pie, alpha=0.88, zorder=4
        )
        cl_pie = ax.clabel(cs_pie, fmt="Pie=%.0f", fontsize=fs_lbl, inline_spacing=5)
        for t in cl_pie:
            t.set_fontweight("semibold")
            t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.86})

    # 4. Clean thermal beta contours (20%, 40%, 60%) with collision-free placement
    b_lv = _select_levels([20, 40, 60], 0.0, float(np.nanmax(beta_pct)))
    if b_lv:
        cs_b = ax.contour(TT, EE, beta_pct, levels=b_lv, colors="#00838f", linestyles=":", linewidths=lw_beta, alpha=0.88, zorder=3)
        b_fmt = {lv: rf"$\beta_T$={lv:.0f}%" for lv in b_lv}
        manual_b = []
        for lv in b_lv:
            if lv <= 25:
                tx = 105.0
            elif lv <= 45:
                tx = 225.0
            else:
                tx = 325.0
            ii = int(np.argmin(np.abs(ti_f - tx)))
            jj = int(np.argmin(np.abs(beta_pct[ii, :] - lv)))
            manual_b.append((float(ti_f[ii]), float(te_f[jj])))
        cl_b = ax.clabel(cs_b, fmt=b_fmt, fontsize=fs_lbl, manual=manual_b)
        for t in cl_b:
            t.set_fontweight("bold")
            t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.86})

    # 5. Continuous bold green Q contours seamlessly across all reachable regions (Regions 2, 3, 4)
    pheat_reach = np.where(reachable, p_tot, np.nan)
    theta_q_reach = np.where(reachable, np.arctan2(pfus, p_tot), np.nan)
    if np.any(np.isfinite(pheat_reach)):
        q_vals = np.where(reachable & (pheat_reach > 0.0), pfus / np.maximum(pheat_reach, 1e-12), np.nan)
        q_max_r = float(np.nanmax(q_vals)) if np.any(np.isfinite(q_vals)) else 0.0
        q_cand = (
            list(q_levels)
            if q_levels is not None
            else ([0.5, 1.0] if q_max_r < 1.6 else [0.5, 1.0, 2.0, 3.0])
        )
        q_lv = [q for q in q_cand if q < q_max_r * 0.96]
        if q_lv:
            th_lv = [float(np.arctan(q)) for q in q_lv]
            q_fmt = {th: (f"Q={q:.0f}" if abs(q - round(q)) < 1e-6 else f"Q={q:.1f}") for th, q in zip(th_lv, q_lv)}
            cs_q = ax.contour(TT, EE, theta_q_reach, levels=th_lv, colors="#147a2e", linewidths=lw_q, zorder=6)
            cl_q = ax.clabel(cs_q, fmt=q_fmt, fontsize=fs_q, inline_spacing=5)
            for t in cl_q:
                t.set_fontweight("bold")
                t.set_bbox({"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.92})

    _draw_ratio_rays(ax, ti_max, te_max, compact=compact)

    # 6. Concise, physically intuitive hard forbidden-zone labels (strictly INSIDE Regions 1 & 5)
    ax.text(
        ti_max * 0.75, te_min + 0.16 * (te_max - te_min),
        "Forbidden\n" + r"$P_{ie} > P_{\mathrm{rad}}+P_{\mathrm{trans},e}$",
        fontsize=fs_reg, fontweight="bold", color="#8b1a1a",
        ha="center", va="center",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "#c96f6f", "lw": 0.9, "alpha": 0.92},
        zorder=8,
    )
    ax.text(
        46.0, 146.0,
        "Forbidden\n" + r"$P_{e\to i} > P_{\mathrm{trans},i}$",
        fontsize=fs_reg - 0.5, fontweight="bold", color="#1b4f8a",
        ha="left", va="top",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#7d9dc2", "lw": 0.9, "alpha": 0.92},
        zorder=8,
    )

    # 7. Clean jump arrow from nominal (140, 35) star -> Stix gold dot & hard f_ai=1 diamond
    ti_nom, te_nom = EHL3B["Ti0_nom"], EHL3B["Te0_nom"]
    i_nom = int(np.argmin(np.abs(ti_f - ti_nom)))
    col_e1 = paux_e_hard[i_nom, :]
    te0_hard_nom = float("nan")
    for j in range(len(te_f) - 1):
        if col_e1[j] * col_e1[j + 1] <= 0.0 and col_e1[j] != col_e1[j + 1]:
            frac = abs(col_e1[j]) / (abs(col_e1[j]) + abs(col_e1[j + 1]))
            te0_hard_nom = float(te_f[j] + frac * (te_f[j + 1] - te_f[j]))
            break

    ax.plot(
        ti_nom, te_nom, "r*",
        markersize=16.0 if compact else 17.5, markeredgecolor="black", markeredgewidth=0.8,
        zorder=10,
    )
    ax.plot(
        ti_nom, te0_star_nom, "o",
        color="#ffbe0b", markersize=10.5 if compact else 12.0, markeredgecolor="black", markeredgewidth=1.2,
        zorder=12,
    )
    if np.isfinite(te0_hard_nom):
        ax.plot(
            ti_nom, te0_hard_nom, "D",
            color="#d62728", markersize=7.0 if compact else 8.0, markeredgecolor="black", markeredgewidth=0.9,
            zorder=11,
        )
    ax.annotate(
        "",
        xy=(ti_nom, te0_star_nom - 5.0),
        xytext=(ti_nom, te_nom + 6.0),
        arrowprops={"arrowstyle": "->,head_width=0.45,head_length=0.65", "color": "#111111", "lw": 2.6},
        zorder=10,
    )

    # Compact 5-region swatch legend in upper-left (keeps blue hatched area open below it)
    handles = [
        Patch(facecolor="#d7e5f5", edgecolor="#1b4f8a", hatch="\\\\", label=r"Forbidden: $P_{e\to i} > P_{\mathrm{trans},i}$"),
        Patch(facecolor="#e6f4ff", edgecolor="#2c7bb6", label=r"Forbidden by Stix $\alpha$ (ions)"),
        Patch(facecolor="white", edgecolor="#111111", lw=1.2, label="Stix self-consistent"),
        Patch(facecolor="#fff0d6", edgecolor="#9b1c1c", label=r"Forbidden by Stix $\alpha$ (electrons)"),
        Patch(facecolor="#fae0e0", edgecolor="#9b1c1c", hatch="//", label=r"Forbidden: $P_{ie} > P_{\mathrm{rad}}+P_{\mathrm{tr},e}$"),
    ]
    if has_ign:
        handles.insert(3, Patch(facecolor="#b7e4b5", edgecolor="#146c2e", label="Ignited"))
    leg = ax.legend(
        handles=handles, loc="upper left",
        fontsize=8.6 if compact else 9.6,
        framealpha=0.96, handlelength=1.9, labelspacing=0.25,
    )
    leg.set_zorder(20)

    ax.set_xlim(ti_min, ti_max)
    ax.set_ylim(te_min, te_max)
    ax.set_title(title, fontsize=12.4 if compact else 13.4, fontweight="bold", pad=8)
    ax.tick_params(axis="both", labelsize=11.6 if compact else 12.4, width=1.1, length=5)
    ax.grid(True, alpha=0.25, linewidth=0.8)


def _global_subtitle(meta: dict) -> str:
    ng = meta["nominal_global"]
    ph = ng["Pheat_global"]
    q = ng["Pfus"] / ph if ph > 0 else float("inf")
    return f"Nominal (140, 35 keV): $P_{{\\mathrm{{fus}}}}={ng['Pfus']:.0f}$ MW, $P_{{\\mathrm{{heat}}}}={ph:.0f}$ MW, $Q={q:.2f}$"


def _dual_subtitle(meta: dict) -> str:
    nd = meta["nominal_dualT"]
    ph = nd["Paux_i"]
    q = nd["Pfus"] / ph if ph > 0 else float("inf")
    return (
        f"Nominal Dual-T: $T_{{e0}}^*={meta['nominal_dualT_Te0_star_kev']:.0f}$ keV "
        f"($T_i/T_e={meta['nominal_dualT_Ti_over_Te']:.2f}$), "
        f"$P_{{\\mathrm{{heat}}}}={ph:.0f}$ MW, $Q={q:.2f}$"
    )


def _legend_handles_global() -> list[Line2D]:
    return [
        Line2D([0], [0], color="#147a2e", lw=3.0, label=r"$Q_{\mathrm{global}}$"),
        Line2D([0], [0], color="#c92a2a", lw=2.3, ls="--", label=r"$P_{\mathrm{heat}}$ [MW]"),
        Line2D([0], [0], color="#1f6fb2", lw=2.2, label=r"$P_{\mathrm{fus}}$ [MW]"),
        Line2D([0], [0], color="#00838f", lw=2.4, ls=":", label=r"$\beta_T$ [%]"),
    ]


def _legend_handles_dual() -> list[Line2D]:
    return [
        Line2D([0], [0], color="#1b4f8a", lw=3.2, label=r"$P_{e\to i}=P_{\mathrm{trans},i}$"),
        Line2D([0], [0], color="#2c7bb6", lw=2.4, ls="--", label=r"Stix $P_{\mathrm{aux},i}=0$"),
        Line2D([0], [0], color="#111111", lw=2.6, label=r"Stix $P_{\mathrm{aux},e}=0$"),
        Line2D([0], [0], color="#9b1c1c", lw=3.2, label=r"$P_{ie}=P_{\mathrm{rad}}+P_{\mathrm{tr},e}$"),
        Line2D([0], [0], color="#147a2e", lw=3.0, label=r"$Q$"),
        Line2D([0], [0], color="#7b2cbf", lw=2.1, ls="-.", label=r"$P_{ie}$ [MW]"),
        Line2D([0], [0], color="#00838f", lw=2.3, ls=":", label=r"$\beta_T$ [%]"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="r", markeredgecolor="k", markersize=13, label=r"Nominal ($T_i/T_e=4$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffbe0b", markeredgecolor="k", markersize=9, label=r"Stix $T_{e0}^*$"),
    ]


def plot_all_ti_te(
    ti0_grid: np.ndarray,
    te0_grid: np.ndarray,
    all_maps: dict[str, dict[str, np.ndarray]],
    all_metas: dict[str, dict],
    out_dir: Path,
) -> list[Path]:
    saved: list[Path] = []
    up_maps = {}
    ti_f = te_f = TT = EE = None
    for c in CASES:
        ti_f, te_f, TT, EE, up_maps[c["key"]] = _upsample(ti0_grid, te0_grid, all_maps[c["key"]])

    param_line = (
        r"$n_{i0}=2.5\times 10^{20}\,\mathrm{m}^{-3}$, $\tau_E=25\,$s, "
        r"$R_0=3.2\,$m, $A=1.7$, $\kappa=2.5$, $B_0=4\,$T, $S_n=S_T=2$, $f_p=0.9$"
    )

    # 1. Global Balance 1x2 comparison
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.0), sharey=True)
    for ax, c in zip(axes, CASES):
        k = c["key"]
        _draw_global_panel(ax, ti_f, te_f, TT, EE, up_maps[k], f"{c['long_label']}\n{_global_subtitle(all_metas[k])}", compact=False)
        ax.set_xlabel(r"On-axis ion temperature $T_{i0}$ [keV]", fontsize=13.8, fontweight="bold")
    axes[0].set_ylabel(r"On-axis electron temperature $T_{e0}$ [keV]", fontsize=13.8, fontweight="bold")
    fig.suptitle(
        f"EHL-3B $(T_{{i0}}, T_{{e0}})$ Plane — Global Balance (No $P_{{ie}}$)\n{param_line}",
        fontsize=14.4, fontweight="bold", y=0.975,
    )
    fig.legend(
        handles=_legend_handles_global(), loc="lower center", ncol=4,
        fontsize=12.0, frameon=True, framealpha=0.96, handlelength=2.8, columnspacing=2.0,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.tight_layout(rect=(0.0, 0.068, 1.0, 0.895))
    p = out_dir / "ti_te_ehl3b_global_fsig1p0_vs_1p6.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    saved.append(p)
    print(f"Saved: {p}")

    # 2. Dual-T Self-Consistent 1x2 comparison
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.0), sharey=True)
    for ax, c in zip(axes, CASES):
        k = c["key"]
        _draw_dual_panel(
            ax, ti_f, te_f, TT, EE, up_maps[k],
            all_metas[k]["nominal_dualT_Te0_star_kev"],
            f"{c['long_label']}\n{_dual_subtitle(all_metas[k])}",
            compact=False,
        )
        ax.set_xlabel(r"On-axis ion temperature $T_{i0}$ [keV]", fontsize=13.8, fontweight="bold")
    axes[0].set_ylabel(r"On-axis electron temperature $T_{e0}$ [keV]", fontsize=13.8, fontweight="bold")
    fig.suptitle(
        f"EHL-3B $(T_{{i0}}, T_{{e0}})$ Plane — Dual-T Self-Consistent (With $P_{{ie}}$)\n{param_line}",
        fontsize=14.4, fontweight="bold", y=0.975,
    )
    fig.legend(
        handles=_legend_handles_dual(), loc="lower center", ncol=5,
        fontsize=10.6, frameon=True, framealpha=0.96, handlelength=2.2, columnspacing=1.2,
        bbox_to_anchor=(0.5, 0.004),
    )
    fig.tight_layout(rect=(0.0, 0.092, 1.0, 0.895))
    p = out_dir / "ti_te_ehl3b_dualT_fsig1p0_vs_1p6.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    saved.append(p)
    print(f"Saved: {p}")

    # 3. Combined 2x2 overview
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 12.8), sharex=True, sharey=True)
    for col_idx, c in enumerate(CASES):
        k = c["key"]
        _draw_global_panel(
            axes[0, col_idx], ti_f, te_f, TT, EE, up_maps[k],
            f"Global Balance (No $P_{{ie}}$)  |  {c['short_title']}\n{_global_subtitle(all_metas[k])}",
            compact=True,
        )
        _draw_dual_panel(
            axes[1, col_idx], ti_f, te_f, TT, EE, up_maps[k],
            all_metas[k]["nominal_dualT_Te0_star_kev"],
            f"Dual-T Self-Consistent (With $P_{{ie}}$)  |  {c['short_title']}\n{_dual_subtitle(all_metas[k])}",
            compact=True,
        )
    for ax in axes[1, :]:
        ax.set_xlabel(r"On-axis ion temperature $T_{i0}$ [keV]", fontsize=13.5, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"On-axis electron temperature $T_{e0}$ [keV]", fontsize=13.5, fontweight="bold")
    fig.suptitle(
        r"EHL-3B $(T_{i0}, T_{e0})$ Plane: $f_\sigma = 1.0$ (No Gain) vs $f_\sigma = 1.6$ (Spin-Polarized Gain)"
        + f"\n{param_line}",
        fontsize=14.6, fontweight="bold", y=0.982,
    )
    ov_handles = [
        Line2D([0], [0], color="#147a2e", lw=3.0, label=r"$Q$"),
        Line2D([0], [0], color="#c92a2a", lw=2.2, ls="--", label=r"$P_{\mathrm{heat}}$ [MW]"),
        Line2D([0], [0], color="#1f6fb2", lw=2.1, label=r"$P_{\mathrm{fus}}$ [MW]"),
        Line2D([0], [0], color="#00838f", lw=2.3, ls=":", label=r"$\beta_T$ [%]"),
        Line2D([0], [0], color="#1b4f8a", lw=3.0, label=r"$P_{e\to i}=P_{\mathrm{tr},i}$"),
        Line2D([0], [0], color="#9b1c1c", lw=3.0, label=r"$P_{ie}=P_{\mathrm{loss},e}$"),
        Line2D([0], [0], color="#111111", lw=2.4, label=r"Stix $P_{\mathrm{aux},e}=0$"),
        Line2D([0], [0], color="#7b2cbf", lw=2.1, ls="-.", label=r"$P_{ie}$ [MW]"),
    ]
    fig.legend(
        handles=ov_handles, loc="lower center", ncol=8,
        fontsize=10.4, frameon=True, framealpha=0.96, handlelength=2.1, columnspacing=1.0,
        bbox_to_anchor=(0.5, 0.006),
    )
    fig.tight_layout(rect=(0.0, 0.044, 1.0, 0.928))
    p = out_dir / "ti_te_ehl3b_fsig1p0_vs_1p6_overview.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    saved.append(p)
    print(f"Saved: {p}")

    # 4. 4 standalone single-panel PNGs
    for c in CASES:
        k = c["key"]
        # Global standalone
        fig_g, ax_g = plt.subplots(1, 1, figsize=(9.2, 7.6))
        _draw_global_panel(
            ax_g, ti_f, te_f, TT, EE, up_maps[k],
            f"EHL-3B $(T_{{i0}}, T_{{e0}})$ Global Balance | {c['short_title']}\n{_global_subtitle(all_metas[k])}",
            compact=False,
        )
        ax_g.set_xlabel(r"On-axis ion temperature $T_{i0}$ [keV]", fontsize=13.8, fontweight="bold")
        ax_g.set_ylabel(r"On-axis electron temperature $T_{e0}$ [keV]", fontsize=13.8, fontweight="bold")
        fig_g.legend(
            handles=_legend_handles_global(), loc="lower center", ncol=4,
            fontsize=11.2, frameon=True, framealpha=0.96, handlelength=2.5, columnspacing=1.5,
            bbox_to_anchor=(0.5, 0.008),
        )
        fig_g.tight_layout(rect=(0.0, 0.068, 1.0, 1.0))
        sp_g = out_dir / f"ti_te_ehl3b_global_{k}.png"
        fig_g.savefig(sp_g, dpi=220)
        plt.close(fig_g)
        saved.append(sp_g)
        print(f"Saved: {sp_g}")

        # Dual-T standalone
        fig_d, ax_d = plt.subplots(1, 1, figsize=(9.2, 7.6))
        _draw_dual_panel(
            ax_d, ti_f, te_f, TT, EE, up_maps[k],
            all_metas[k]["nominal_dualT_Te0_star_kev"],
            f"EHL-3B $(T_{{i0}}, T_{{e0}})$ Dual-T Self-Consistent | {c['short_title']}\n{_dual_subtitle(all_metas[k])}",
            compact=False,
        )
        ax_d.set_xlabel(r"On-axis ion temperature $T_{i0}$ [keV]", fontsize=13.8, fontweight="bold")
        ax_d.set_ylabel(r"On-axis electron temperature $T_{e0}$ [keV]", fontsize=13.8, fontweight="bold")
        fig_d.legend(
            handles=_legend_handles_dual(), loc="lower center", ncol=3,
            fontsize=9.6, frameon=True, framealpha=0.96, handlelength=2.0, columnspacing=0.9,
            bbox_to_anchor=(0.5, 0.004),
        )
        fig_d.tight_layout(rect=(0.0, 0.122, 1.0, 1.0))
        sp_d = out_dir / f"ti_te_ehl3b_dualT_{k}.png"
        fig_d.savefig(sp_d, dpi=220)
        plt.close(fig_d)
        saved.append(sp_d)
        print(f"Saved: {sp_d}")

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Streamlined EHL-3B (Ti0, Te0) plane for f_sigma = 1.0 vs 1.6")
    parser.add_argument("--replot", action="store_true", help="Replot from cached NPZ/JSON without rerunning PROCESS")
    parser.add_argument("--grid", type=int, default=49, help="Grid points per axis (default: 49)")
    parser.add_argument("--ti-min", type=float, default=40.0)
    parser.add_argument("--ti-max", type=float, default=350.0)
    parser.add_argument("--te-min", type=float, default=15.0)
    parser.add_argument("--te-max", type=float, default=220.0)
    parser.add_argument("--ni0", type=float, default=2.5, help="Fixed on-axis ion density in 1e20 m^-3 (default: 2.5)")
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
    npz_path = out_dir / "ehl3b_ti_te_fsig1p0_1p6_grid.npz"
    meta_path = out_dir / "ehl3b_ti_te_fsig1p0_1p6_summary.json"
    ni0_m3 = args.ni0 * 1.0e20

    if args.replot and npz_path.exists() and meta_path.exists():
        print(f"Loading cached (Ti0, Te0) grid from {npz_path}")
        cache = np.load(npz_path)
        summary = json.loads(meta_path.read_text(encoding="utf-8"))
        ti0_grid = cache["ti0_grid"]
        te0_grid = cache["te0_grid"]
        all_maps = {
            c["key"]: {k: cache[f"{c['key']}_{k}"] for k in FIELDS}
            for c in CASES
        }
        all_metas = summary["results"]
        plot_all_ti_te(ti0_grid, te0_grid, all_maps, all_metas, out_dir)
        return

    tmp_root = out_dir / ".tmp_tite"
    tmp_root.mkdir(parents=True, exist_ok=True)
    ti0_grid = np.linspace(args.ti_min, args.ti_max, args.grid)
    te0_grid = np.linspace(args.te_min, args.te_max, args.grid)
    tasks = [
        (c["key"], c["fsig"], str(input_dir / c["infile"]), ti0_grid, te0_grid, ni0_m3, str(tmp_root))
        for c in CASES
    ]
    print(
        f"Running 2 parallel {args.grid}x{args.grid} (Ti0, Te0) scans at ni0={args.ni0:.2f}e20 m^-3 "
        f"(Ti0 in [{args.ti_min:.0f}, {args.ti_max:.0f}] keV, Te0 in [{args.te_min:.0f}, {args.te_max:.0f}] keV)...",
        flush=True,
    )
    all_maps: dict[str, dict[str, np.ndarray]] = {}
    all_metas: dict[str, dict] = {}
    try:
        with ProcessPoolExecutor(max_workers=2) as ex:
            for ck, maps, meta in ex.map(_worker_scan_ti_te, tasks):
                all_maps[ck] = maps
                all_metas[ck] = meta
                st = meta["stats"]
                print(
                    f"  done [{ck}]: global ign={st['global_ignited_frac']*100:.1f}%, "
                    f"dualT feasible={st['dualT_feasible_frac']*100:.1f}%, "
                    f"dualT ign={st['dualT_ignited_frac']*100:.1f}%, "
                    f"dualT maxQ={st['dualT_max_Q_feasible']:.2f}, "
                    f"max_betaT={st['max_betaT_pct']:.1f}%, "
                    f"max_bal_err={meta['max_balance_err_MW']:.2e} MW",
                    flush=True,
                )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    payload: dict[str, np.ndarray] = {"ti0_grid": ti0_grid, "te0_grid": te0_grid}
    for ck, maps in all_maps.items():
        for fk, arr in maps.items():
            payload[f"{ck}_{fk}"] = arr
    np.savez_compressed(npz_path, **payload)

    summary = {
        "preset": "ehl-3b",
        "ni0_m3": ni0_m3,
        "tauE_s": EHL3B["tauE"],
        "scan_range": {
            "Ti0_kev": [float(args.ti_min), float(args.ti_max)],
            "Te0_kev": [float(args.te_min), float(args.te_max)],
            "grid": [args.grid, args.grid],
        },
        "results": all_metas,
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved NPZ cache: {npz_path}")
    print(f"Saved JSON summary: {meta_path}")
    plot_all_ti_te(ti0_grid, te0_grid, all_maps, all_metas, out_dir)


if __name__ == "__main__":
    main()
