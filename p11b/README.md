# PROCESS p-11B Examples & Analysis Scripts

> **Languages**: [English](#english) | [中文使用指南](#中文使用指南)
>
> [Physics model and validity checks](../documentation/source/physics-models/fusion_reactions/p11b_reactions.md) · [模型、功率平衡与适用范围](../documentation/source/physics-models/fusion_reactions/p11b_reactions.md)
>
> [EHL-3B reference results and variable bounds / 双温算例复现与边界检查](REFERENCE_CASES.md)
>
> For the complete list of physics, solver, and I/O changes relative to upstream `ukaea/PROCESS`, see [`../CHANGELOG_P11B.md`](../CHANGELOG_P11B.md).

---

## English

### 1. Directory Layout

```text
p11b/
├─ README.md                                # This guide
├─ inputs/
│  ├─ p11b_pure.IN.DAT                      # Pure p-11B DEMO-template solver smoke input (f_p=5/6, f_B=1/6)
│  ├─ ehl3b_base.IN.DAT                     # EHL-3B fixed-ratio comparison (f_sigma=2.0, template for optimize_st_dualT.py)
│  ├─ ehl3b_fsig1p0.IN.DAT                  # EHL-3B fixed-ratio comparison (f_sigma=1.0)
│  └─ ehl3b_fsig1p6.IN.DAT                  # EHL-3B reactivity-enhanced case (f_sigma=1.6)
├─ scripts/
│  ├─ plot_style.py                         # Shared bold-line, sparse-contour Matplotlib styling helpers
│  ├─ scan_ehl3b_reactivity_mult.py         # (n_i0, T_i0) POPCON scan: forced hot-ion vs Dual-T, f_sigma=1.0 vs 1.6
│  ├─ scan_ehl3b_ti_te_reactivity.py        # (T_i0, T_e0) plane scan: Global vs Dual-T self-consistency, f_sigma=1.0 vs 1.6
│  ├─ optimize_st_dualT.py                  # PROCESS VMCON dual-T self-consistent ST optimization suite vs EHL-3B
│  └─ plot_st_dualT_opt.py                  # Audit table & 4-panel comparison plotter for optimize_st_dualT.py
└─ outputs/                                 # Auto-created at runtime (git-ignored)
```

### 2. Installation

Requires **Python >= 3.11**. From the repository root:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e .
```

All bundled scripts also automatically add the repository root to `sys.path`, so they work both with an editable install and when invoked directly from a cloned checkout.

### 3. Quick Start

#### 3.1 Run a Single PROCESS Input File

The three EHL-3B cards reproduce the **global power balance assumption** used in the earlier ETSC comparison. They prescribe `Ti/Te = 4` and solve for extra heating (`ixc = 11`) with `icc = 2`. Use the resulting Q for fixed-ratio comparisons. Ion–electron exchange cancels in the sum, so global balance alone cannot establish that the heating sustains the chosen temperature ratio.

For **separate ion and electron balances**, run the paired cases in section 3.4 below. The script uses ICRF for both references, whereas running a card directly uses ECRH. The reference pair compares two balance assumptions within PROCESS. It does not run ETSC.

```bash
process -i p11b/inputs/ehl3b_base.IN.DAT
```

*(Tip: run from a scratch directory if you do not want `.OUT.DAT` / `.MFILE.DAT` / `process.log` created inside `p11b/inputs/`.)*

#### 3.2 Run the `(n_i0, T_i0)` POPCON Reactivity Scan

Compares `f_sigma = 1.0` (pure thermal Maxwellian) vs `f_sigma = 1.6` under both forced hot-ion (`Ti/Te = 4`, global balance only) and Dual-T self-consistent (`P_aux,e = 0` with radial $P_{ie}$) models:

```bash
# Quick smoke test (11x11 grid, finishes in ~15-30 s)
python p11b/scripts/scan_ehl3b_reactivity_mult.py --grid 11

# Full publication grid (default 45x45, parallel 4 workers)
python p11b/scripts/scan_ehl3b_reactivity_mult.py

# Replot from cached .npz / .json without rerunning PROCESS
python p11b/scripts/scan_ehl3b_reactivity_mult.py --replot
```

Outputs are written to `p11b/outputs/popcon_reactivity/` (override with `--out-dir`).

#### 3.3 Run the `(T_i0, T_e0)` Dual-T Self-Consistency Plane Scan

Maps Global vs Dual-T self-consistent operating regions at fixed on-axis density (`ni0 = 2.5e20 m^-3` by default):

```bash
# Quick smoke test (11x11 grid)
python p11b/scripts/scan_ehl3b_ti_te_reactivity.py --grid 11

# Full publication grid (default 49x49, parallel 2 workers)
python p11b/scripts/scan_ehl3b_ti_te_reactivity.py

# Replot from cache
python p11b/scripts/scan_ehl3b_ti_te_reactivity.py --replot
```

Outputs are written to `p11b/outputs/ti_te_reactivity/` (override with `--out-dir`).

#### 3.4 Run PROCESS VMCON Dual-T ST Optimization & Plot Results

The suite includes a fixed-ratio reference and dual-temperature evaluations and optimizations. Use these two cases to compare the balance assumptions at the EHL-3B reference point.

| Case | Active power balances | Prescribed and solved quantities |
|---|---|---|
| `ref0a_ehl3b_forced4x` | Global (`icc = 2`) | Fix Te and Ti/Te = 4. Solve for extra heating. |
| `ref0b_ehl3b_dualT` | Ions and electrons (`icc = 3, 4`) | Fix volume-averaged Ti at 46.67 keV. Solve for Te and extra ion heating (`ixc = 4, 11`). |

With consistent power accounting, the two channel balances imply global balance. Do not add `icc = 2` as a third independent equality. Check both channel residuals and assess beta and engineering limits separately.

```bash
# Quick 2-case evaluation smoke test
python p11b/scripts/optimize_st_dualT.py --cases ref0a_ehl3b_forced4x ref0b_ehl3b_dualT

# Full 13-case optimization study (required for the 4-panel comparison figure)
python p11b/scripts/optimize_st_dualT.py

# Audit summary and render 4-panel comparison figure
python p11b/scripts/plot_st_dualT_opt.py
```

Outputs are written to `p11b/outputs/st_dualT_opt/` (override with `--out-dir` / `--summary`).

### 4. Running the p-11B Unit Tests

```bash
pip install -e ".[test]"
pytest -q \
  tests/unit/test_p11b_alpha_routing.py \
  tests/unit/test_p11b_alpha_spectrum.py \
  tests/unit/test_p11b_aneutronic_guards.py \
  tests/unit/test_p11b_boron_bremsstrahlung.py \
  tests/unit/test_p11b_cross_sections.py \
  tests/unit/test_p11b_enn_models.py \
  tests/unit/test_p11b_fuel_composition.py \
  tests/unit/test_p11b_reaction.py \
  tests/unit/core/test_dual_temperature_power_balance.py \
  tests/unit/models/physics/test_equilibration_profile.py \
  tests/unit/models/physics/test_ion_temperature_iteration.py \
  tests/unit/models/physics/test_ion_temperature_relation_constraint.py \
  tests/unit/models/physics/test_reactivity.py \
  tests/unit/core/io/plot/test_summary_utils.py
```

---

## 中文使用指南

### 1. 目录说明

- `p11b/inputs/`：4 个精选 `.IN.DAT` 输入模板（纯 p-¹¹B 冒烟算例 `p11b_pure.IN.DAT`、EHL-3B 基准 `ehl3b_base.IN.DAT` 以及 $f_\sigma = 1.0 / 1.6$ 对照卡）。
- `p11b/scripts/`：5 个去外部依赖的独立脚本：
  - `plot_style.py`：公共宽线宽、稀疏等值线绘图样式工具；
  - `scan_ehl3b_reactivity_mult.py`：EHL-3B $(n_{i0}, T_{i0})$ POPCON 扫描（对比强制 4× 热离子与双温自洽，$f_\sigma = 1.0$ vs $1.6$）；
  - `scan_ehl3b_ti_te_reactivity.py`：EHL-3B $(T_{i0}, T_{e0})$ 双温平面扫描（全局平衡 vs 双温自洽，$f_\sigma = 1.0$ vs $1.6$）；
  - `optimize_st_dualT.py`：PROCESS VMCON 球形托卡马克双温自洽优化（13 组基准/优化算例，支持 `--cases` 仅跑子集）；
  - `plot_st_dualT_opt.py`：优化结果约束审计表打印与 4 联图绘制。
- `p11b/outputs/`：脚本默认输出目录（已在 `.gitignore` 中忽略，不会污染 Git 工作区）。

### 2. EHL-3B 对照卡与双温算例

三张 EHL-3B 卡用于和早期 ETSC 在相同的功率平衡假设下对比。直接运行时固定 `Ti/Te = 4`，用全局约束 `icc = 2` 求额外加热功率（`ixc = 11`）。离子与电子之间的换热在总功率中抵消，因此这里的 Q 只表示指定温比下的全局平衡结果。

要检验加热能否维持温差，可在仓库根目录运行以下两组 PROCESS 参考算例。

```bash
python p11b/scripts/optimize_st_dualT.py --cases ref0a_ehl3b_forced4x ref0b_ehl3b_dualT
```

- `ref0a_ehl3b_forced4x` 固定电子温度和四倍温比，使用 `icc = 2`。
- `ref0b_ehl3b_dualT` 固定体积平均离子温度约 46.67 keV，使用 `icc = 3, 4` 分别平衡离子和电子功率，联立求解电子温度和额外离子加热功率（`ixc = 4, 11`）。

两组参考算例都使用 ICRF，直接运行输入卡则使用 ECRH。脚本只运行 PROCESS。分通道功率平衡相加已包含全局平衡，无需再把约束 2 作为独立等式。请分别核查两个通道的残差、β 限值和工程约束。

### 3. 环境安装与运行

在仓库根目录执行（需 Python >= 3.11）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

快速验证全部脚本连通性（低分辨率快速跑通）：

```powershell
# 1. POPCON 扫描（--grid 11 快速验证；去掉 --grid 跑完整 45x45 网格；--replot 复用缓存重绘）
python p11b/scripts/scan_ehl3b_reactivity_mult.py --grid 11

# 2. (Ti0, Te0) 双温平面扫描
python p11b/scripts/scan_ehl3b_ti_te_reactivity.py --grid 11

# 3. ST 双温优化（完整 13 组去掉 --cases）与结果审计绘图
python p11b/scripts/optimize_st_dualT.py
python p11b/scripts/plot_st_dualT_opt.py
```

> **提示**：上述扫描和优化算例用于展示 p-¹¹B 双温物理特性与参数敏感性，使用结果时请同时检查 `OUT.DAT` 中的约束裕度与警告，并参考 [`../CHANGELOG_P11B.md`](../CHANGELOG_P11B.md) 中的已知限制说明。
