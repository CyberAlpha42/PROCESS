"""Shared bold-line, sparse-contour plotting defaults for PROCESS p-11B figures.

Conventions:
- Bold line widths so curves stay crisp on projectors and papers
- Sparse contour counts (2-3 levels per family in multi-panel figures)
- Large bold white-haloed contour labels with collision-free placement
- Clean shared bottom legends and exact nominal numbers in panel titles
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Default bold line widths
LW_BOUNDARY = 3.4   # Ignition (M=1) or hard channel boundary
LW_PRIMARY = 3.0    # Primary metric (Q contours)
LW_AUX = 2.1        # Secondary contours (Pfus, Pheat, beta_T, P_ie, Ti/Te)

# Default readable font sizes
FS_TITLE = 12.8
FS_AXIS = 13.5
FS_TICK = 12.0
FS_CLABEL_PRIMARY = 12.2
FS_CLABEL_AUX = 11.0
FS_LEGEND = 12.0

# Consistent color palette across POPCON and (Ti0, Te0) maps
COLORS = {
    "ignition": "#146c2e",
    "ignition_fill": "#ccebc5",
    "Q": "#147a2e",
    "Pfus": "#1f6fb2",
    "Pheat": "#c92a2a",
    "betaT": "#00838f",
    "ratio_or_pie": "#7b2cbf",
    "hard_ion": "#1b4f8a",
    "hard_electron": "#9b1c1c",
}

# Sparse default contour levels for multi-panel (compact) POPCON plots
SPARSE_POPCON_LEVELS = {
    "Q_global": [1.0, 10.0],
    "Q_dual_ign": [1.0, 2.0, 10.0],
    "Q_dual_no_ign": [0.5, 1.0, 2.0, 5.0],
    "Ph_global": [10.0, 50.0],
    "Ph_dual": [50.0, 200.0],
    "Pfus": [100.0, 500.0],
    "betaT": [20.0, 60.0],
    "Ti_over_Te": [1.5, 2.0],
}


def apply_default_rcparams(chinese: bool = False) -> None:
    """Apply crisp sans-serif defaults for PROCESS figures."""
    if chinese:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.linewidth"] = 1.1


def style_clabels(
    clabels,
    *,
    weight: str = "bold",
    alpha: float = 0.90,
    pad: float = 0.10,
) -> None:
    """Add crisp white rounded halo boxes to contour labels."""
    for txt in clabels:
        txt.set_fontweight(weight)
        txt.set_bbox(
            {
                "boxstyle": f"round,pad={pad}",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": alpha,
            }
        )


def popcon_legend_handles(include_ratio: bool = True) -> list[Line2D]:
    """Return consistent bottom-legend handles matching bold POPCON line styles."""
    handles = [
        Line2D([0], [0], color=COLORS["Pfus"], lw=2.4, label=r"$P_{\mathrm{fus}}$ [MW]"),
        Line2D(
            [0],
            [0],
            color=COLORS["Q"],
            lw=LW_PRIMARY,
            label=r"$Q_{\mathrm{fus}} = P_{\mathrm{fus}}/P_{\mathrm{heat}}$",
        ),
        Line2D([0], [0], color=COLORS["Pheat"], lw=2.3, ls="--", label=r"$P_{\mathrm{heat}}$ [MW]"),
        Line2D([0], [0], color=COLORS["betaT"], lw=2.5, ls=":", label=r"$\beta_T$ [%]"),
    ]
    if include_ratio:
        handles.append(
            Line2D(
                [0],
                [0],
                color=COLORS["ratio_or_pie"],
                lw=2.3,
                ls="-.",
                label=r"$T_i/T_e$ (Dual-T)",
            )
        )
    return handles
