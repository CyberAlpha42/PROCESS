"""PROCESS VMCON dual-temperature self-consistent ST optimization study vs EHL-3B.

Runs genuine PROCESS (`process-pB-main`) evaluation and VMCON optimization cases
under strict ST configuration (`itart = 1`) and dual-temperature ion/electron
power balance (`icc = 3, 4` with ICRF ion heating `i_hcd_primary = 2`, ensuring
`P_aux,e = 0` with no unphysical electron cooling).

All generated ``.IN.DAT``, ``.OUT.DAT``, ``.MFILE.DAT``, and JSON summaries are saved
under ``p11b/outputs/st_dualT_opt/`` by default.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
P11B_DIR = SCRIPT_DIR.parent
REPO_ROOT = P11B_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

from process.core.solver.constraints import ConstraintManager
from process.main import SingleRun
from process.models.physics.confinement_time import PlasmaConfinementTime

DEFAULT_BASE_IN = P11B_DIR / "inputs" / "ehl3b_base.IN.DAT"
DEFAULT_OUT_DIR = P11B_DIR / "outputs" / "st_dualT_opt"


def get_git_meta() -> dict[str, str]:
    def _git(args: list[str]) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), *args],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            return "unknown"

    return {
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "commit": _git(["rev-parse", "--short", "HEAD"]),
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def make_in_dat(base_text: str, header_block: str, overrides: dict[str, str]) -> str:
    lines = base_text.splitlines()
    cut_idx = 0
    for i, ln in enumerate(lines):
        if "Cs Fatigue Variables" in ln:
            cut_idx = i
            break
    body_lines = lines[cut_idx:]

    used: set[str] = set()
    new_body: list[str] = []
    for ln in body_lines:
        stripped = ln.strip()
        replaced = False
        for k, v in overrides.items():
            if (
                stripped.startswith(k)
                and len(stripped) > len(k)
                and stripped[len(k)] in (" ", "\t", "=")
            ):
                new_body.append(f"{k} = {v}")
                used.add(k)
                replaced = True
                break
        if not replaced:
            new_body.append(ln)

    extras = [f"{k} = {v}" for k, v in overrides.items() if k not in used]
    return (
        header_block.strip()
        + "\n"
        + "\n".join(new_body)
        + "\n\n* --- Study Overrides ---\n"
        + "\n".join(extras)
        + "\n"
    )


def run_case(
    name: str,
    label: str,
    header: str,
    overrides: dict[str, str],
    *,
    base_in: Path,
    out_dir: Path,
) -> dict:
    base_text = base_in.read_text(encoding="utf-8")
    in_path = out_dir / f"{name}.IN.DAT"
    in_path.write_text(make_in_dat(base_text, header, overrides), encoding="utf-8")

    cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        run = SingleRun(str(in_path))
        run.run()
    finally:
        os.chdir(cwd)

    d = run.data
    p = d.physics
    cd = d.current_drive
    b = d.build
    tf = d.tfcoil
    num = d.numerics

    vol = float(p.vol_plasma)
    p_fus = float(p.p_fusion_total_mw)
    p_rad = float(p.p_plasma_rad_mw)
    p_sync = float(p.p_plasma_sync_mw)
    # Preserve the historical non-sync proxy for legacy results only.
    p_brem = float(p.p_plasma_brems_mw) if p.i_brems_model else p_rad - p_sync
    p_ti = float(p.p_ion_transport_loss_mw)
    p_te = float(p.p_electron_transport_loss_mw)
    p_th = p_ti + p_te
    p_ie = float(p.pden_ion_electron_equilibration_mw * vol)
    p_ai = float(p.f_pden_alpha_ions_mw * vol)
    p_ae = float(p.f_pden_alpha_electron_mw * vol)
    p_ohm = float(p.p_plasma_ohmic_mw)
    p_inj = float(cd.p_hcd_injected_total_mw)
    p_cd = float(cd.p_hcd_primary_injected_mw)
    p_extra = float(cd.p_hcd_primary_extra_heat_mw)

    # Exact dual-T channel diagnostics (independent check of icc=3, 4)
    p_aux_i_req = p_ti + p_ie - p_ai
    p_aux_e_req = (p_te + p_rad) - (p_ae + p_ie + p_ohm)

    pct = PlasmaConfinementTime()
    tau_k_pth = float(
        pct.kurskiev_st_confinement_time(
            cur_plasma_ma=float(p.plasma_current / 1e6),
            b_plasma_toroidal_on_axis=float(p.b_plasma_toroidal_on_axis),
            nd_plasma_electron_line_19=float(p.nd_plasma_electron_line / 1e19),
            p_plasma_loss_mw=max(p_th, 1e-3),
            rmajor=float(p.rmajor),
            kappa_ipb=float(p.kappa_ipb),
        )
    )
    tau_k_ptot = float(
        pct.kurskiev_st_confinement_time(
            cur_plasma_ma=float(p.plasma_current / 1e6),
            b_plasma_toroidal_on_axis=float(p.b_plasma_toroidal_on_axis),
            nd_plasma_electron_line_19=float(p.nd_plasma_electron_line / 1e19),
            p_plasma_loss_mw=max(p_th + p_rad, 1e-3),
            rmajor=float(p.rmajor),
            kappa_ipb=float(p.kappa_ipb),
        )
    )

    c_summary = []
    max_ineq_viol = 0.0
    max_eq_viol = 0.0
    active_ineqs: list[str] = []
    for idx in range(int(num.n_constraints)):
        cid = int(num.icc[idx])
        res = ConstraintManager.evaluate_constraint(cid, d)
        nres = float(res.normalised_residual)
        c_summary.append(
            {
                "icc": cid,
                "symbol": res.symbol,
                "val": float(res.constraint_value),
                "bound": float(res.constraint_bound),
                "nres": nres,
            }
        )
        if idx < int(num.n_equality_constraints):
            max_eq_viol = max(max_eq_viol, abs(nres))
        else:
            max_ineq_viol = max(max_ineq_viol, max(0.0, nres))
            if abs(nres) < 1e-3:
                active_ineqs.append(f"icc={cid}")

    beta_tor = float(
        p.beta_total_vol_avg * (p.b_plasma_total / p.b_plasma_toroidal_on_axis) ** 2
    )
    beta_N_tor = float(
        beta_tor
        * 100.0
        * p.rminor
        * p.b_plasma_toroidal_on_axis
        / (p.plasma_current / 1e6)
    )
    f_rad = float(p.f_p_plasma_separatrix_rad)

    try:
        in_dat_rel = str(in_path.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        in_dat_rel = str(in_path)

    info = {
        "name": name,
        "label": label,
        "in_dat": in_dat_rel,
        "feasible": bool(max_eq_viol < 1e-4 and max_ineq_viol < 1e-4),
        "sqsumsq": float(getattr(num, "sqsumsq", float("nan"))),
        "n_iter": int(getattr(num, "n_solver_iterations", -1)),
        "max_eq_viol": max_eq_viol,
        "max_ineq_viol": max_ineq_viol,
        "active_ineqs": active_ineqs,
        "R0": float(p.rmajor),
        "a": float(p.rminor),
        "A": float(p.aspect),
        "kappa": float(p.kappa),
        "triang": float(p.triang),
        "Vp": vol,
        "B0": float(p.b_plasma_toroidal_on_axis),
        "B_peak": float(tf.b_tf_inboard_peak_symmetric),
        "Ip_MA": float(p.plasma_current / 1e6),
        "q95": float(p.q95),
        "Ti_avg": float(p.temp_plasma_ion_vol_avg_kev),
        "Te_avg": float(p.temp_plasma_electron_vol_avg_kev),
        "Ti0": float(p.temp_plasma_ion_vol_avg_kev * (1.0 + p.alphat)),
        "Te0": float(p.temp_plasma_electron_vol_avg_kev * (1.0 + p.alphat)),
        "Ti_Te": float(
            p.temp_plasma_ion_vol_avg_kev / p.temp_plasma_electron_vol_avg_kev
        ),
        "ne_avg_20": float(p.nd_plasma_electrons_vol_avg / 1e20),
        "ni0_20": float(p.nd_plasma_electrons_vol_avg / 1.4 * (1.0 + p.alphan) / 1e20),
        "f_GW": float(p.nd_plasma_electron_line / p.nd_plasma_electrons_max),
        "beta_T_pct": float(p.beta_thermal_vol_avg * 100.0),
        "beta_tot_pct": float(p.beta_total_vol_avg * 100.0),
        "beta_tor_pct": float(beta_tor * 100.0),
        "beta_N_tot": float(p.beta_norm_total),
        "beta_N_tor": beta_N_tor,
        "tauE": float(p.t_energy_confinement),
        "tau_k_pth": tau_k_pth,
        "tau_k_ptot": tau_k_ptot,
        "H_ST_pth": float(p.t_energy_confinement / tau_k_pth),
        "H_ST_ptot": float(p.t_energy_confinement / tau_k_ptot),
        "i_confinement_time": int(p.i_confinement_time),
        "fsig": float(p.f_p11b_reactivity_mult),
        "R_w": float(p.f_sync_reflect),
        "Pfus": p_fus,
        "Pbrem": p_brem,
        "Pnon_sync": p_rad - p_sync,
        "Pbrem_explicit": float(p.p_plasma_brems_mw),
        "Psync": p_sync,
        "Prad": p_rad,
        "Pth": p_th,
        "f_rad": f_rad,
        "P_ie": p_ie,
        "P_ai": p_ai,
        "P_ae": p_ae,
        "P_aux_i_req": p_aux_i_req,
        "P_aux_e_req": p_aux_e_req,
        "f_alpha_ion": float(p.f_alpha_ion),
        "Pinj": p_inj,
        "Pcd_prim": p_cd,
        "Pextra": p_extra,
        "Q": float(cd.big_q_plasma),
        "f_bs": float(cd.f_c_plasma_bootstrap),
        "Pfw_rad": float(p.pflux_fw_rad_mw),
        "Psep_R": float(p_th / p.rmajor),
        "P_LH": float(p.p_l_h_threshold_mw),
        "dr_tf": float(b.dr_tf_inboard),
        "r_tf_out": float(b.r_tf_inboard_out),
        "rbld": float(b.rbld),
        "sig_case_MPa": float(tf.sig_tf_case / 1e6),
        "sig_wp_MPa": float(tf.sig_tf_wp / 1e6),
        "constraints": c_summary,
    }
    tag = "OK  " if info["feasible"] else "FAIL"
    print(
        f"[{tag}] {name:28s} | R0={info['R0']:.2f} A={info['A']:.2f} k={info['kappa']:.2f} "
        f"B0={info['B0']:.2f}(pk {info['B_peak']:.1f}) Ip={info['Ip_MA']:.1f} q95={info['q95']:.2f} | "
        f"Ti0={info['Ti0']:.0f} Te0={info['Te0']:.0f}(r={info['Ti_Te']:.2f}) ni0={info['ni0_20']:.2f} "
        f"bTor={info['beta_tor_pct']:.1f}%(bN={info['beta_N_tor']:.2f}) | "
        f"tau={info['tauE']:.1f}s frad={info['f_rad']:.2f} Pfus={info['Pfus']:.0f} "
        f"Prad={info['Prad']:.0f}(B={info['Pbrem']:.0f},S={info['Psync']:.0f}) Pth={info['Pth']:.0f} "
        f"Pinj={info['Pinj']:.0f} | Q={info['Q']:.3f} | act={','.join(active_ineqs)}"
    )
    return info


COMMON_DUALT = {
    "f_temp_plasma_ion_electron": "0.0",
    "i_hcd_primary": "2",
    "dr_bore": "0.10",
    "dr_cs": "0.001",
    "dr_shld_inboard": "0.10",
    "dr_vv_inboard": "0.10",
    "b_tf_inboard_max": "20.0",
    "p_fusion_total_max_mw": "2500.0",
    "f_p_plasma_separatrix_rad_max": "0.85",
    "pflux_fw_rad_max": "2.0",
    "maxcal": "400",
}

# Warm start near converged dual-T ST operating point
WARM_ST = {
    **COMMON_DUALT,
    "rmajor": "3.6",
    "aspect": "1.9",
    "b_plasma_toroidal_on_axis": "5.8",
    "kappa": "2.7",
    "q95": "5.5",
    "nd_plasma_electrons_vol_avg": "0.68e20",
    "temp_plasma_ion_vol_avg_kev": "85.0",
    "temp_plasma_electron_vol_avg_kev": "42.0",
    "p_hcd_primary_extra_heat_mw": "120.0",
    "dr_tf_inboard": "1.15",
    "dr_tf_nose_case": "0.22",
}


def make_st_header(
    fom: int,
    r0_lo: float,
    r0_hi: float,
    a_lo: float = 1.6,
    a_hi: float = 2.2,
    k_lo: float = 2.2,
    k_hi: float = 2.8,
    q_lo: float = 5.5,
    q_hi: float = 15.0,
    with_frad: bool = True,
    extra_icc: list[int] | None = None,
    b0_hi: float = 12.0,
) -> str:
    iccs = [3, 4, 11, 5, 24, 25, 31, 32, 33, 9]
    if with_frad:
        iccs.append(17)
    if extra_icc:
        iccs.extend(extra_icc)
    icc_str = "\n".join(f"icc = {c}" for c in iccs)
    return f"""
i_process_run_mode = 1
i_figure_merit = {fom}
n_equality_constraints = 3
{icc_str}
ixc = 1
boundl(1) = {a_lo}
boundu(1) = {a_hi}
ixc = 2
boundl(2) = 3.0
boundu(2) = {b0_hi}
ixc = 3
boundl(3) = {r0_lo}
boundu(3) = {r0_hi}
ixc = 4
boundl(4) = 15.0
boundu(4) = 160.0
ixc = 6
boundl(6) = 0.20e20
boundu(6) = 5.0e20
ixc = 8
boundl(8) = 30.0
boundu(8) = 200.0
ixc = 11
boundl(11) = 1.0e-3
boundu(11) = 2.0e4
ixc = 13
boundl(13) = 0.2
boundu(13) = 2.5
ixc = 18
boundl(18) = {q_lo}
boundu(18) = {q_hi}
ixc = 57
boundl(57) = 0.05
boundu(57) = 0.8
ixc = 175
boundl(175) = {k_lo}
boundu(175) = {k_hi}
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PROCESS VMCON dual-T self-consistent ST optimization cases vs EHL-3B."
    )
    parser.add_argument(
        "--base-in",
        type=Path,
        default=DEFAULT_BASE_IN,
        help="Path to base EHL-3B IN.DAT template (default: p11b/inputs/ehl3b_base.IN.DAT)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for generated IN/OUT/MFILE and summary JSON",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="Case names, including opt-in ref0c_ehl3b_relativistic (default: original 13 cases)",
    )
    args = parser.parse_args()

    base_in = args.base_in.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = get_git_meta()
    print(f"PROCESS p11b-main @ {meta['branch']} ({meta['commit']}), {meta['run_date']}\n")

    selected = set(args.cases) if args.cases else None
    results: dict[str, dict] = {}

    def _run_if_selected(
        name: str, label: str, header: str, overrides: dict[str, str]
    ) -> None:
        if selected is not None and name not in selected:
            return
        results[name] = run_case(
            name, label, header, overrides, base_in=base_in, out_dir=out_dir
        )

    # Ref-0a: EHL-3B nominal forced Ti/Te=4 (global icc=2 only, non-self-consistent!)
    h_0a = """
i_process_run_mode = -2
n_equality_constraints = 1
icc = 2
ixc = 11
boundl(11) = 1.0e-3
boundu(11) = 2.0e4
"""
    _run_if_selected(
        "ref0a_ehl3b_forced4x",
        "EHL-3B nominal (forced Ti/Te=4, non-self-consistent)",
        h_0a,
        {
            "dr_bore": "0.10",
            "dr_cs": "0.001",
            "dr_shld_inboard": "0.10",
            "dr_vv_inboard": "0.10",
            "i_hcd_primary": "2",
            "f_temp_plasma_ion_electron": "4.0",
            "temp_plasma_electron_vol_avg_kev": "11.666666666666666",
            "p_hcd_primary_extra_heat_mw": "10.0",
        },
    )

    # Ref-0b: EHL-3B fixed point with Dual-T self-consistency (icc=3, 4)
    h_0b = """
i_process_run_mode = -2
n_equality_constraints = 2
icc = 3
icc = 4
ixc = 4
boundl(4) = 5.0
boundu(4) = 150.0
ixc = 11
boundl(11) = 1.0e-3
boundu(11) = 2.0e4
"""
    fixed_dual = {
        **COMMON_DUALT,
        "temp_plasma_ion_vol_avg_kev": "46.666666666666664",
        "temp_plasma_electron_vol_avg_kev": "34.0",
        "p_hcd_primary_extra_heat_mw": "135.0",
    }
    _run_if_selected(
        "ref0b_ehl3b_dualT",
        "EHL-3B fixed params + Dual-T self-consistent (exceeds beta limit)",
        h_0b,
        fixed_dual,
    )
    if selected and "ref0c_ehl3b_relativistic" in selected:
        _run_if_selected(
            "ref0c_ehl3b_relativistic",
            "EHL-3B Dual-T with relativistic electrons (exceeds beta limit)",
            h_0b,
            {
                **fixed_dual,
                "i_ie_exchange_model": "1",
                "i_electron_thermal_energy_model": "1",
                "i_relativistic_transport_model": "1",
                "i_brems_model": "1",
                "i_alpha_rel_ec": "1",
                "i_ie_coulomb_log_model": "0",
                "i_confinement_power_basis": "0",
            },
        )

    # Opt-1: Exact EHL-3B machine (R0=3.2, A=1.7, k=2.5, B0=4.0, Ip=22.4 MA, tauE=25s), optimize (Ti,Te,ne) under Dual-T + beta_N<=5
    h_opt1 = """
i_process_run_mode = 1
i_figure_merit = -5
n_equality_constraints = 2
icc = 3
icc = 4
icc = 5
icc = 24
ixc = 4
boundl(4) = 10.0
boundu(4) = 150.0
ixc = 6
boundl(6) = 0.2e20
boundu(6) = 5.0e20
ixc = 8
boundl(8) = 20.0
boundu(8) = 200.0
ixc = 11
boundl(11) = 1.0e-3
boundu(11) = 2.0e4
"""
    _run_if_selected(
        "opt1_ehl3b_oppoint",
        "EHL-3B fixed machine, optimize operating point (betaN<=5)",
        h_opt1,
        {
            **COMMON_DUALT,
            "temp_plasma_ion_vol_avg_kev": "83.0",
            "temp_plasma_electron_vol_avg_kev": "39.0",
            "nd_plasma_electrons_vol_avg": "0.31e20",
            "p_hcd_primary_extra_heat_mw": "35.0",
        },
    )

    # Opt-2: Same R0=3.2 m & tauE=25s, free ST geometry (A, kappa), B0, q95>=5.5 + HTS TF & radial build
    _run_if_selected(
        "opt2_st_tau25_R3p2",
        "Fixed R0=3.2m, tauE=25s, optimize ST geometry & B0",
        make_st_header(-5, 3.199, 3.201, with_frad=True),
        {
            **WARM_ST,
            "i_confinement_time": "0",
            "tauee_in": "25.0",
            "rmajor": "3.2",
            "aspect": "2.0",
            "b_plasma_toroidal_on_axis": "6.0",
            "dr_tf_inboard": "1.10",
        },
    )

    # Opt-3: Fixed tauE=25s, R0<=4.0 m, free ST geometry & B0
    _run_if_selected(
        "opt3_st_tau25_R4p0",
        "Fixed tauE=25s, R0<=4.0m, optimize ST",
        make_st_header(-5, 2.5, 4.0, with_frad=True),
        {
            **WARM_ST,
            "i_confinement_time": "0",
            "tauee_in": "25.0",
            "rmajor": "4.0",
            "aspect": "1.82",
            "b_plasma_toroidal_on_axis": "5.6",
            "dr_tf_inboard": "1.25",
        },
    )

    # Opt-4: Kurskiev ST (H=1.0), R0=3.2 m, f_rad <= 0.94
    WARM_K_BASE = {
        **COMMON_DUALT,
        "i_confinement_time": "53",
        "hfact": "1.0",
        "f_p_plasma_separatrix_rad_max": "0.94",
        "kappa": "2.78",
        "q95": "5.55",
        "nd_plasma_electrons_vol_avg": "0.60e20",
        "temp_plasma_ion_vol_avg_kev": "84.0",
        "temp_plasma_electron_vol_avg_kev": "42.7",
        "dr_tf_nose_case": "0.22",
    }

    _run_if_selected(
        "opt4_st_kurskiev_R3p2",
        "Kurskiev(H=1), fixed R0=3.2m",
        make_st_header(-5, 3.199, 3.201, with_frad=True),
        {
            **WARM_K_BASE,
            "rmajor": "3.200",
            "aspect": "1.90",
            "b_plasma_toroidal_on_axis": "5.30",
            "dr_tf_inboard": "1.00",
            "dr_tf_nose_case": "0.20",
            "p_hcd_primary_extra_heat_mw": "50.0",
        },
    )

    # Opt-5: Kurskiev ST (H=1.0), minimize R0 for Q >= 2.0, f_rad <= 0.94
    _run_if_selected(
        "opt5_st_kurskiev_minR_Q2",
        "Kurskiev(H=1), min R0 for Q>=2",
        make_st_header(1, 2.5, 6.0, with_frad=True, extra_icc=[28]),
        {
            **WARM_K_BASE,
            "big_q_plasma_min": "2.0",
            "rmajor": "4.00",
            "aspect": "1.85",
            "b_plasma_toroidal_on_axis": "5.40",
            "kappa": "2.65",
            "q95": "5.80",
            "nd_plasma_electrons_vol_avg": "0.52e20",
            "temp_plasma_ion_vol_avg_kev": "86.0",
            "temp_plasma_electron_vol_avg_kev": "44.0",
            "dr_tf_inboard": "1.26",
            "p_hcd_primary_extra_heat_mw": "110.0",
        },
    )

    # Opt-6: Kurskiev ST (H=1.0), minimize R0 for Q >= 3.0, f_rad <= 0.94
    WARM_K_Q3 = {
        **WARM_K_BASE,
        "rmajor": "4.50",
        "aspect": "1.62",
        "b_plasma_toroidal_on_axis": "4.45",
        "kappa": "2.78",
        "q95": "5.55",
        "nd_plasma_electrons_vol_avg": "0.53e20",
        "temp_plasma_ion_vol_avg_kev": "86.0",
        "temp_plasma_electron_vol_avg_kev": "46.0",
        "dr_tf_inboard": "1.21",
        "p_hcd_primary_extra_heat_mw": "68.0",
    }

    _run_if_selected(
        "opt6_st_kurskiev_minR_Q3",
        "Kurskiev(H=1), min R0 for Q>=3",
        make_st_header(1, 2.5, 6.0, with_frad=True, extra_icc=[28]),
        {
            **WARM_K_Q3,
            "big_q_plasma_min": "3.0",
        },
    )

    # Opt-7: Kurskiev ST (H=1.0), R0<=4.5 m, f_rad <= 0.94, max Q
    _run_if_selected(
        "opt7_st_kurskiev_R4p5",
        "Kurskiev(H=1), R0<=4.5m max Q",
        make_st_header(-5, 2.5, 4.5, with_frad=True),
        {
            **WARM_K_BASE,
            "rmajor": "4.30",
            "aspect": "1.82",
            "b_plasma_toroidal_on_axis": "5.40",
            "kappa": "2.65",
            "q95": "5.80",
            "nd_plasma_electrons_vol_avg": "0.52e20",
            "temp_plasma_ion_vol_avg_kev": "86.0",
            "temp_plasma_electron_vol_avg_kev": "44.0",
            "dr_tf_inboard": "1.36",
            "p_hcd_primary_extra_heat_mw": "110.0",
        },
    )

    # Opt-8: Pure Maxwellian fsig=1.0, Kurskiev ST (H=1.0), R0<=4.5 m, f_rad<=0.94
    _run_if_selected(
        "opt8_st_kurskiev_fsig1",
        "Thermal f_sigma=1.0, Kurskiev R0<=4.5m",
        make_st_header(-5, 2.5, 4.5, with_frad=True),
        {
            **WARM_K_BASE,
            "f_p11b_reactivity_mult": "1.0",
            "rmajor": "4.30",
            "aspect": "1.82",
            "b_plasma_toroidal_on_axis": "5.40",
            "kappa": "2.65",
            "q95": "5.80",
            "nd_plasma_electrons_vol_avg": "0.52e20",
            "temp_plasma_ion_vol_avg_kev": "86.0",
            "temp_plasma_electron_vol_avg_kev": "44.0",
            "dr_tf_inboard": "1.36",
            "p_hcd_primary_extra_heat_mw": "220.0",
        },
    )

    # Opt-9: Conservative ST scaling Buxton NSTX (48, H=1.0), fsig=2.0, R0<=4.5 m, f_rad<=0.85
    _run_if_selected(
        "opt9_st_buxton48_R4p5",
        "Buxton NSTX scaling(H=1), R0<=4.5m",
        make_st_header(-5, 2.5, 4.5, with_frad=True),
        {
            **WARM_ST,
            "i_confinement_time": "48",
            "hfact": "1.0",
            "rmajor": "4.5",
            "aspect": "1.80",
            "b_plasma_toroidal_on_axis": "5.5",
            "dr_tf_inboard": "1.45",
            "nd_plasma_electrons_vol_avg": "0.70e20",
            "p_hcd_primary_extra_heat_mw": "280.0",
        },
    )

    # Opt-10: Higher wall reflectivity R_w = 0.98 at R0=3.2 m, fixed tauE=25 s (direct comparison to opt2!)
    _run_if_selected(
        "opt10_st_tau25_R3p2_Rw98",
        "High-reflectivity wall (Rw=0.98), fixed tauE=25s, R0=3.2m",
        make_st_header(-5, 3.199, 3.201, with_frad=True),
        {
            **WARM_K_BASE,
            "i_confinement_time": "0",
            "tauee_in": "25.0",
            "f_sync_reflect": "0.98",
            "rmajor": "3.200",
            "aspect": "2.00",
            "b_plasma_toroidal_on_axis": "6.20",
            "dr_tf_inboard": "1.09",
            "dr_tf_nose_case": "0.20",
            "nd_plasma_electrons_vol_avg": "0.68e20",
            "p_hcd_primary_extra_heat_mw": "65.0",
        },
    )

    # Opt-11: Higher wall reflectivity R_w = 0.98, Kurskiev H=1.0, f_rad<=0.94, min R0 for Q >= 5.0
    _run_if_selected(
        "opt11_st_kurskiev_minR_Q5_Rw98",
        "High-reflectivity wall (Rw=0.98), Kurskiev min R0 for Q>=5",
        make_st_header(1, 2.5, 6.0, with_frad=True, extra_icc=[28]),
        {
            **WARM_K_Q3,
            "f_sync_reflect": "0.98",
            "big_q_plasma_min": "5.0",
            "p_hcd_primary_extra_heat_mw": "48.0",
        },
    )

    payload = {"meta": meta, "cases": results}
    out_json = out_dir / "st_dualT_opt_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary to {out_json}")


if __name__ == "__main__":
    main()
