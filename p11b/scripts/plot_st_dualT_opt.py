"""Audit and plot PROCESS VMCON dual-T ST optimization results vs EHL-3B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
P11B_DIR = SCRIPT_DIR.parent
DEFAULT_SUMMARY = P11B_DIR / "outputs" / "st_dualT_opt" / "st_dualT_opt_summary.json"

REQUIRED_PLOT_KEYS = (
    "ref0a_ehl3b_forced4x",
    "ref0b_ehl3b_dualT",
    "opt1_ehl3b_oppoint",
    "opt2_st_tau25_R3p2",
    "opt3_st_tau25_R4p0",
    "opt4_st_kurskiev_R3p2",
    "opt5_st_kurskiev_minR_Q2",
    "opt6_st_kurskiev_minR_Q3",
    "opt7_st_kurskiev_R4p5",
    "opt8_st_kurskiev_fsig1",
    "opt9_st_buxton48_R4p5",
    "opt10_st_tau25_R3p2_Rw98",
    "opt11_st_kurskiev_minR_Q5_Rw98",
)

plt.rcParams["axes.unicode_minus"] = False


def audit_summary(payload: dict) -> None:
    meta = payload["meta"]
    cases = payload["cases"]
    n_tot = len(cases)
    n_ok = sum(1 for c in cases.values() if c["feasible"])
    print(
        f"=== PROCESS Dual-T ST Optimization Audit "
        f"({meta['branch']} @ {meta['commit']}, {meta['run_date']}) ==="
    )
    print(f"Feasible cases: {n_ok}/{n_tot}\n")
    header = (
        f"{'Case':30s} | {'Feas':4s} | {'eq_err':7s} | {'iq_err':7s} | "
        f"{'Paux_i':7s} | {'Paux_e':8s} | {'Pinj':6s} | {'H_ptot':6s} | "
        f"{'f_GW':5s} | {'bN_tor':6s} | {'Bpk':5s} | {'Pfw':5s} | {'Q':6s}"
    )
    print(header)
    print("-" * len(header))
    for k, c in cases.items():
        print(
            f"{k:30s} | {('OK' if c['feasible'] else 'FAIL'):4s} | "
            f"{c['max_eq_viol']:7.1e} | {c['max_ineq_viol']:7.1e} | "
            f"{c['P_aux_i_req']:7.1f} | {c['P_aux_e_req']:+8.2f} | "
            f"{c['Pinj']:6.1f} | {c['H_ST_ptot']:6.2f} | "
            f"{c['f_GW']:5.2f} | {c['beta_N_tor']:6.2f} | "
            f"{c['B_peak']:5.1f} | {c['Pfw_rad']:5.2f} | {c['Q']:6.3f}"
        )


def make_figure(payload: dict, out_dir: Path) -> Path:
    cases = payload["cases"]
    missing = [k for k in REQUIRED_PLOT_KEYS if k not in cases]
    if missing:
        raise KeyError(
            f"Cannot render the full 4-panel comparison figure; missing cases: {', '.join(missing)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=180)
    fig.subplots_adjust(
        left=0.065, right=0.975, top=0.905, bottom=0.075, wspace=0.22, hspace=0.28
    )
    fig.suptitle(
        "PROCESS VMCON Dual-T Self-Consistent p-11B Spherical Tokamak Optimization vs EHL-3B",
        fontsize=14.2,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.928,
        f"p11b-main @ {payload['meta']['commit']} | 9:1 p:B, S_n=S_T=2, Tentori-Belloni (f_sigma=2 except Opt-8), "
        "Trubnikov sync, Stix alpha split, dual-T icc=3,4 (P_aux,e=0), beta_N,tor<=5.0, HTS radial build & stress/Jc",
        ha="center",
        fontsize=9.2,
        color="#333333",
    )

    # ------------------------------------------------------------------
    # Panel A: (Ti0, Te0) Operating Point Shift
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ti_line = np.linspace(50, 310, 200)
    for ratio, ls, col in [
        (4.0, "--", "#bbbbbb"),
        (2.0, "-.", "#777777"),
        (1.5, ":", "#999999"),
        (1.0, "-", "#cccccc"),
    ]:
        ax.plot(ti_line, ti_line / ratio, ls=ls, color=col, lw=1.1, zorder=1)
        x_lbl = 292 if ratio >= 1.5 else 178
        y_lbl = x_lbl / ratio
        if y_lbl < 170:
            ax.text(
                x_lbl,
                y_lbl + 2.5,
                f"$T_i/T_e={ratio:g}$",
                fontsize=8.2,
                color="#555555",
                ha="right",
            )

    ax.fill_between(ti_line, 0, ti_line / 2.35, color="#fde8e8", alpha=0.45, zorder=0)
    ax.text(
        130,
        20,
        "High $T_i/T_e$ collisional drain\n(requires $P_{\\mathrm{aux,e}} < 0$)",
        fontsize=8.3,
        color="#a83232",
        ha="center",
    )

    c0a = cases["ref0a_ehl3b_forced4x"]
    c0b = cases["ref0b_ehl3b_dualT"]
    c1 = cases["opt1_ehl3b_oppoint"]
    c2 = cases["opt2_st_tau25_R3p2"]
    c5 = cases["opt5_st_kurskiev_minR_Q2"]
    c7 = cases["opt7_st_kurskiev_R4p5"]
    c11 = cases["opt11_st_kurskiev_minR_Q5_Rw98"]
    c9 = cases["opt9_st_buxton48_R4p5"]

    ax.scatter(
        c0a["Ti0"], c0a["Te0"], marker="X", s=130, color="#d62728",
        edgecolor="black", lw=0.8, zorder=5, label="EHL-3B nominal (forced 4x, non-self-consistent)",
    )
    ax.scatter(
        c0b["Ti0"], c0b["Te0"], marker="s", s=110, color="#ff7f0e",
        edgecolor="black", lw=0.8, zorder=5, label=f"EHL-3B fixed + Dual-T (Q={c0b['Q']:.2f}, betaN={c0b['beta_N_tor']:.1f})",
    )
    ax.scatter(
        c1["Ti0"], c1["Te0"], marker="^", s=105, color="#9467bd",
        edgecolor="black", lw=0.8, zorder=5, label=f"Opt-1 same machine op-point (Q={c1['Q']:.2f})",
    )
    ax.scatter(
        c2["Ti0"], c2["Te0"], marker="o", s=110, color="#1f77b4",
        edgecolor="black", lw=0.8, zorder=6, label=f"Opt-2 R0=3.2m, tauE=25s (Q={c2['Q']:.2f})",
    )
    ax.scatter(
        c5["Ti0"], c5["Te0"], marker="D", s=105, color="#2ca02c",
        edgecolor="black", lw=0.8, zorder=6, label=f"Opt-5 Kurskiev Q=2 (R0={c5['R0']:.2f}m)",
    )
    ax.scatter(
        c7["Ti0"], c7["Te0"], marker="P", s=115, color="#17becf",
        edgecolor="black", lw=0.8, zorder=6, label=f"Opt-7 Kurskiev R0=4.5m (Q={c7['Q']:.2f})",
    )
    ax.scatter(
        c11["Ti0"], c11["Te0"], marker="*", s=180, color="#e377c2",
        edgecolor="black", lw=0.8, zorder=7, label=f"Opt-11 Rw=0.98 Q=5 (R0={c11['R0']:.2f}m)",
    )

    ax.annotate(
        "",
        xy=(c0b["Ti0"], c0b["Te0"] - 4),
        xytext=(c0a["Ti0"], c0a["Te0"] + 4),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.6, ls="--"),
    )
    ax.text(
        145,
        67,
        f"Enforce Dual-T\n$T_{{e0}}$ {c0a['Te0']:.0f}->{c0b['Te0']:.0f} keV",
        fontsize=8.0,
        color="#b22222",
    )

    ax.annotate(
        "",
        xy=(c2["Ti0"] - 6, c2["Te0"] - 2),
        xytext=(c0b["Ti0"] + 6, c0b["Te0"] + 2),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.8),
    )
    ax.text(
        192,
        102,
        "PROCESS VMCON\nRaise $T_{i0}$ ~255 keV\nLower $n_{i0}$, raise $B_0$",
        fontsize=8.0,
        color="#124e82",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1f77b4", alpha=0.85),
    )

    ax.set_xlim(90, 305)
    ax.set_ylim(10, 175)
    ax.set_xlabel("On-axis ion temperature $T_{i0}$ [keV]", fontsize=10.5)
    ax.set_ylabel("On-axis electron temperature $T_{e0}$ [keV]", fontsize=10.5)
    ax.set_title("(a) Dual-T Operating Point Shift into ~255 keV Window", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Q vs R0 Tradeoff Curve
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.axhline(1.0, color="#666666", ls="--", lw=1.1, label="Scientific breakeven Q = 1")

    r_t25 = [cases["opt2_st_tau25_R3p2"]["R0"], cases["opt3_st_tau25_R4p0"]["R0"]]
    q_t25 = [cases["opt2_st_tau25_R3p2"]["Q"], cases["opt3_st_tau25_R4p0"]["Q"]]
    ax.plot(r_t25, q_t25, "-o", color="#1f77b4", lw=2.2, ms=8, label="Fixed tauE=25s ST (Rw=0.95)")

    k_keys = [
        "opt4_st_kurskiev_R3p2",
        "opt5_st_kurskiev_minR_Q2",
        "opt6_st_kurskiev_minR_Q3",
        "opt7_st_kurskiev_R4p5",
    ]
    r_k = [cases[k]["R0"] for k in k_keys]
    q_k = [cases[k]["Q"] for k in k_keys]
    ax.plot(r_k, q_k, "-D", color="#2ca02c", lw=2.2, ms=7.5, label="Kurskiev (H=1, frad<=0.94, Rw=0.95)")

    ax.scatter(
        c0b["R0"], c0b["Q"], marker="s", s=110, color="#ff7f0e",
        edgecolor="black", lw=0.8, zorder=6, label="EHL-3B fixed + Dual-T (betaN>5)",
    )
    ax.scatter(
        c1["R0"], c1["Q"], marker="^", s=105, color="#9467bd",
        edgecolor="black", lw=0.8, zorder=6, label="Opt-1 same machine (betaN<=5)",
    )
    c10 = cases["opt10_st_tau25_R3p2_Rw98"]
    ax.scatter(
        c10["R0"], c10["Q"], marker="o", s=105, facecolors="white",
        edgecolor="#1f77b4", lw=2.0, zorder=6, label="Opt-10 fixed tauE=25s, Rw=0.98",
    )
    ax.scatter(
        c11["R0"], c11["Q"], marker="*", s=200, color="#e377c2",
        edgecolor="black", lw=0.8, zorder=7, label="Opt-11 Kurskiev, Rw=0.98 (Q=5)",
    )
    ax.scatter(
        c9["R0"], c9["Q"], marker="v", s=110, color="#8c564b",
        edgecolor="black", lw=0.8, zorder=6, label="Opt-9 Buxton NSTX scaling (H=1)",
    )
    c8 = cases["opt8_st_kurskiev_fsig1"]
    ax.scatter(
        c8["R0"], c8["Q"], marker="X", s=125, color="#d62728",
        edgecolor="black", lw=0.8, zorder=6, label="Opt-8 thermal f_sigma=1.0 (Kurskiev)",
    )

    ann = [
        (c0b["R0"] - 0.04, c0b["Q"] + 0.16, f"EHL-3B Dual-T\nQ={c0b['Q']:.2f}", "#cc5500", "right"),
        (c1["R0"] - 0.04, c1["Q"] - 0.28, f"Opt-1\nQ={c1['Q']:.2f}", "#6b3f99", "right"),
        (c2["R0"] + 0.06, c2["Q"] - 0.25, f"Opt-2\nQ={c2['Q']:.2f}", "#1f77b4", "left"),
        (c10["R0"] - 0.05, c10["Q"] + 0.10, f"Opt-10 (Rw=.98)\nQ={c10['Q']:.2f}", "#1f77b4", "right"),
        (
            cases["opt4_st_kurskiev_R3p2"]["R0"] - 0.04,
            cases["opt4_st_kurskiev_R3p2"]["Q"] + 0.18,
            f"Opt-4\nQ={cases['opt4_st_kurskiev_R3p2']['Q']:.2f}",
            "#1d7a1d",
            "right",
        ),
        (c5["R0"] + 0.07, c5["Q"] - 0.26, f"Opt-5\nR0={c5['R0']:.2f}m, Q={c5['Q']:.1f}", "#1d7a1d", "left"),
        (
            cases["opt6_st_kurskiev_minR_Q3"]["R0"] + 0.06,
            cases["opt6_st_kurskiev_minR_Q3"]["Q"] - 0.28,
            f"Opt-6\nR0={cases['opt6_st_kurskiev_minR_Q3']['R0']:.2f}m, Q={cases['opt6_st_kurskiev_minR_Q3']['Q']:.1f}",
            "#1d7a1d",
            "left",
        ),
        (c7["R0"] - 0.05, c7["Q"] + 0.20, f"Opt-7\nQ={c7['Q']:.2f}", "#1d7a1d", "right"),
        (c11["R0"] - 0.06, c11["Q"] - 0.12, f"Opt-11 (Rw=.98)\nR0={c11['R0']:.2f}m, Q={c11['Q']:.1f}", "#b02678", "right"),
        (c9["R0"] - 0.05, c9["Q"] + 0.14, f"Opt-9 Buxton\nQ={c9['Q']:.2f}", "#6e3e34", "right"),
        (c8["R0"] - 0.05, c8["Q"] - 0.25, f"Opt-8 f_sig=1\nQ={c8['Q']:.2f}", "#b22222", "right"),
    ]
    for x_pos, y_pos, txt, col, ha in ann:
        ax.text(x_pos, y_pos, txt, fontsize=7.6, color=col, ha=ha, fontweight="bold")
    ax.text(
        cases["opt3_st_tau25_R4p0"]["R0"] + 0.04,
        cases["opt3_st_tau25_R4p0"]["Q"] - 0.16,
        f"Opt-3\nQ={cases['opt3_st_tau25_R4p0']['Q']:.2f}",
        fontsize=7.6,
        color="#1f77b4",
        ha="left",
        fontweight="bold",
    )

    ax.set_xlim(2.85, 4.75)
    ax.set_ylim(0.2, 5.45)
    ax.set_xlabel("Major radius $R_0$ [m]", fontsize=10.5)
    ax.set_ylabel("Plasma fusion gain $Q_{\\mathrm{plasma}}$", fontsize=10.5)
    ax.set_title("(b) Engineering-Closed ST $Q$ vs $R_0$ Pareto Frontier", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.1, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Power Balance Decomposition (Normalized to Pfus = 100%)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    p_keys = [
        ("ref0b_ehl3b_dualT", "EHL-3B\nDual-T"),
        ("opt1_ehl3b_oppoint", "Opt-1\nOp-pt"),
        ("opt2_st_tau25_R3p2", "Opt-2\nR0=3.2\ntau=25s"),
        ("opt4_st_kurskiev_R3p2", "Opt-4\nR0=3.2\nKurskiev"),
        ("opt5_st_kurskiev_minR_Q2", "Opt-5\nR0=3.42\nQ=2.0"),
        ("opt7_st_kurskiev_R4p5", "Opt-7\nR0=4.50\nQ=3.6"),
        ("opt11_st_kurskiev_minR_Q5_Rw98", "Opt-11\nRw=0.98\nQ=5.0"),
        ("opt8_st_kurskiev_fsig1", "Opt-8\nf_sig=1.0\nKurskiev"),
    ]
    x = np.arange(len(p_keys))
    pbrem_r = [100.0 * cases[k]["Pbrem"] / cases[k]["Pfus"] for k, _ in p_keys]
    psync_r = [100.0 * cases[k]["Psync"] / cases[k]["Pfus"] for k, _ in p_keys]
    pth_r = [100.0 * cases[k]["Pth"] / cases[k]["Pfus"] for k, _ in p_keys]

    w = 0.56
    ax.bar(x, pbrem_r, width=w, color="#4e79a7", label=r"Bremsstrahlung $P_{\mathrm{brem}} / P_{\mathrm{fus}}$")
    ax.bar(x, psync_r, width=w, bottom=pbrem_r, color="#f28e2b", label=r"Synchrotron $P_{\mathrm{sync}} / P_{\mathrm{fus}}$")
    bot2 = [a + b for a, b in zip(pbrem_r, psync_r)]
    ax.bar(x, pth_r, width=w, bottom=bot2, color="#76b7b2", label=r"Transport $P_{\mathrm{th}} / P_{\mathrm{fus}}$")

    ax.axhline(100.0, color="#d62728", ls="--", lw=1.4, label=r"Ignition line ($P_{\mathrm{loss}} = P_{\mathrm{fus}}$)")
    for i, (b, s, t) in enumerate(zip(pbrem_r, psync_r, pth_r)):
        tot = b + s + t
        ax.text(
            i, tot + 4, f"Q={cases[p_keys[i][0]]['Q']:.2f}\n({tot:.0f}%)",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
        )
        if b > 22:
            ax.text(i, b * 0.5, f"{b:.0f}%", ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")
        if s > 22:
            ax.text(i, b + s * 0.5, f"{s:.0f}%", ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in p_keys], fontsize=8.3)
    ax.set_ylabel("Loss channels relative to $P_{\\mathrm{fus}}$ [%]", fontsize=10.5)
    ax.set_ylim(0, 315)
    ax.set_title("(c) Power Loss Breakdown: Brem Reduced, Sync Dominates at High $T_e$", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(loc="upper center", ncol=2, fontsize=7.9, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Direct Key Parameter Comparison (EHL-3B vs Optimized STs)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    comp_cases = [
        ("ref0b_ehl3b_dualT", "EHL-3B Dual-T (fixed)", "#ff7f0e"),
        ("opt2_st_tau25_R3p2", "Opt-2 (R0=3.2m, tauE=25s)", "#1f77b4"),
        ("opt5_st_kurskiev_minR_Q2", "Opt-5 (R0=3.42m, Q=2.0)", "#2ca02c"),
        ("opt11_st_kurskiev_minR_Q5_Rw98", "Opt-11 (R0=4.07m, Rw=.98, Q=5)", "#e377c2"),
    ]
    metrics = [
        ("R0 [m]\n(/3.2)", lambda c: c["R0"] / 3.2, lambda c: f"{c['R0']:.2f}"),
        ("Aspect A\n(/1.7)", lambda c: c["A"] / 1.7, lambda c: f"{c['A']:.2f}"),
        ("B0 [T]\n(/4.0)", lambda c: c["B0"] / 4.0, lambda c: f"{c['B0']:.2f}"),
        ("Ti0 [keV]\n(/140)", lambda c: c["Ti0"] / 140.0, lambda c: f"{c['Ti0']:.0f}"),
        ("Ti/Te\n(/1.38)", lambda c: c["Ti_Te"] / 1.378, lambda c: f"{c['Ti_Te']:.2f}"),
        ("ni0 [e20]\n(/2.5)", lambda c: c["ni0_20"] / 2.5, lambda c: f"{c['ni0_20']:.2f}"),
        ("betaN,tor\n(/5.0 lim)", lambda c: c["beta_N_tor"] / 5.0, lambda c: f"{c['beta_N_tor']:.1f}"),
    ]

    xm = np.arange(len(metrics))
    bw = 0.19
    for j, (ck, clbl, col) in enumerate(comp_cases):
        vals = [fn(cases[ck]) for _, fn, _ in metrics]
        txts = [tfn(cases[ck]) for _, _, tfn in metrics]
        bars = ax.bar(
            xm + (j - 1.5) * bw, vals, width=bw, color=col,
            edgecolor="black", lw=0.5, label=clbl,
        )
        for bar, txt in zip(bars, txts):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.04,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.7,
                rotation=90,
            )

    ax.axhline(1.0, color="#555555", ls="--", lw=1.0)
    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax.set_ylabel("Ratio to baseline (betaN,tor vs 5.0 limit)", fontsize=10.0)
    ax.set_ylim(0, 3.15)
    ax.set_title("(d) Key Parameters: Optimized ST Satisfies betaN<=5 with Higher B0 & Ti0", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, framealpha=0.92)

    out_png = out_dir / "st_dualT_opt_vs_ehl3b.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"\nSaved figure to {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit and plot PROCESS VMCON dual-T ST optimization results."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help="Path to st_dualT_opt_summary.json (default: p11b/outputs/st_dualT_opt/st_dualT_opt_summary.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for PNG figure (default: same directory as --summary)",
    )
    args = parser.parse_args()

    payload = json.loads(args.summary.read_text(encoding="utf-8"))
    audit_summary(payload)

    out_dir = args.out_dir if args.out_dir is not None else args.summary.parent
    missing = [k for k in REQUIRED_PLOT_KEYS if k not in payload["cases"]]
    if missing:
        print(
            f"\nSkipping 4-panel figure because {len(missing)} case(s) are not in summary: "
            + ", ".join(missing)
        )
    else:
        make_figure(payload, out_dir)


if __name__ == "__main__":
    main()
