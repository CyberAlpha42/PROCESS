# PROCESS p-11B Release Notes & Changelog (`v3.4.2+p11b.1`)

> **Languages**: [English](#english) | [中文说明](#中文说明)
>
> **Important Scientific Notice**: This milestone release provides a verified 0D/1D systems-code physics framework for proton–boron-11 (p-¹¹B) plasma composition, dual-temperature power balance, high-temperature radiation, alpha slowing-down, and spherical tokamak (ST) sensitivity/optimization studies. Several key physics and engineering subsystems remain incomplete (see [Known Limitations](#4-known-limitations)). Bundled inputs and scan/optimization scripts are **physics benchmarks and sensitivity studies, not proof of p-¹¹B ignition or commercial engineering feasibility**.

---

## English

### Documentation updates since the tag

The [model guide](documentation/source/physics-models/fusion_reactions/p11b_reactions.md) explains the reaction, heating, radiation and validity checks. The [EHL-3B examples](p11b/README.md) distinguish the fixed Ti/Te comparison with ETSC (constraint 2) from separate ion and electron balances (constraints 3 and 4). The three input headers were corrected without changing their active settings.

### 1. Release Overview & Upstream Baseline

| Item | Value |
|---|---|
| Release Tag | `v3.4.2+p11b.1` (PEP 440 compatible with `hatch-vcs`) |
| Development Branch | `p11b-main` |
| Upstream PROCESS Base | `ukaea/PROCESS` @ `02ba0f46` (post-`v3.4.2` / pre-`v3.4.3`) |
| Windows Compatibility Base | `win-compat-main` @ `1826db52` (close idempotence output files before unlinking on Windows) |
| Backward Compatibility | Default D-T / D-D / D-³He behavior is preserved; p-¹¹B-specific models activate automatically only for p-¹¹B fuel or via explicit opt-in switches |
| Bundled Examples & Scripts | [`p11b/`](p11b/README.md) (`inputs/`, `scripts/`, `README.md`) |

### 2. Summary of Changes Since Upstream PROCESS

#### 2.1 Five-Species Fuel Composition & Charge Accounting
- Extended PROCESS fuel fraction normalization (constraint `icc = 91`) to five fuel species:
  `f_plasma_fuel_deuterium + f_plasma_fuel_tritium + f_plasma_fuel_helium3 + f_plasma_fuel_protium + f_plasma_fuel_boron11 = 1`.
- Implemented quasineutral fuel ion accounting `n_fuel = q_avail / Z_bar` and five-species average fuel mass `m_fuel_amu` including protons ($Z=1$) and boron-11 ($Z=5$).
- Added electron-relative seeding/accounting inputs (`f_nd_boron11_electrons`, `f_nd_protium_electrons`) and pure p-¹¹B fuel detection (`is_p11b_fuel()`).

#### 2.2 p-¹¹B Cross-Section Library, Reactivity Engine & 148 keV Resonance Integration
- Added `process/models/physics/p11b_cross_sections.py` and `process/models/physics/reactivity.py` with four selectable p-¹¹B cross-section models (`i_p11b_xsec_model`):
  - `0` — Wang et al. (2026) *(default)*
  - `1` — Nevins & Swain (2000)
  - `2` — Tentori & Belloni (2023)
  - `3` — Sikora & Weller (2016) lower bound
- Resolved the narrow 148 keV p-¹¹B resonance in thermal reactivity integration via composite Gauss–Legendre quadrature.
- Integrated the `p + 11B -> 3 alpha` channel (`8.683 MeV`, 3 alphas per reaction, `0` neutrons) into `PlasmaReactions` alongside optional global reactivity multiplier `f_p11b_reactivity_mult` (`[0, 20]`, default `1.0`) for non-Maxwellian / spin-polarized sensitivity studies.

#### 2.3 Dual-Temperature Solver & Species-Resolved Power Balance
- Enabled volume-averaged ion temperature `temp_plasma_ion_vol_avg_kev` as iteration variable `ixc = 8` (`5–600 keV`, requires `f_temp_plasma_ion_electron = 0`).
- Re-enabled ion power balance (`icc = 3`) and electron power balance (`icc = 4`) with bounded-scale residuals (`eq_stable`), partitioned consistently with global power balance (`icc = 2`):
  - Auxiliary heating split by system (ICRF → ions; ECRH / LH / EBW → electrons; NBI split by `f_p_beam_injected_ions`).
  - Ohmic and non-alpha charged fusion power credited to electrons; alpha deposition applied once.
- Added affine ion–electron temperature relation constraint `icc = 94` (`Ti = temp_ion_electron_relation_slope * Te + temp_ion_electron_relation_offset_kev`).
- Upgraded ion–electron Coulomb equilibration power $P_{ie}$ to radial-profile integration (replacing single volume-averaged approximation) and fixed summary plots and pressure profiles to use actual `Ti/Te` when `f_temp_plasma_ion_electron = 0`.

#### 2.4 p-¹¹B Alpha Power Routing, 5-Group Spectrum & Relativistic Stix Slowing-Down
- Added `process/models/physics/alpha_slowing_down.py` and p-¹¹B-specific alpha physics in `physics.py`:
  - `i_alpha_split_model` (`0` = auto: Fenstermacher for D-T, Stix for p-¹¹B; `1` = Stix; `2` = Fenstermacher).
  - Optional 5-group p-¹¹B 3α birth spectrum (`i_pb_alpha_spec = 1`, default `0`) and Maxwell–Jüttner relativistic electron drag correction to critical energy $E_c$ and slowing-down time $\tau_{se}$ (`i_alpha_rel_ec = 1`, default `0`).
  - Wave-driven alpha channeling to ions (`f_alpha_channeled_ions`).
  - Direct alpha extraction and direct energy conversion branch (`f_alpha_extracted`, `eta_alpha_electric`; outputs `p_alpha_extracted_mw`, `p_alpha_plasma_mw`, `p_plant_electric_alpha_mw`).
  - Classical slowing-down fast-alpha beta (`beta_fast_alpha`) for p-¹¹B instead of the D-T empirical fit.

#### 2.5 High-Temperature Radiation & Spherical Tokamak Confinement
- **Boron-11 & e-e Relativistic Bremsstrahlung**: Added relativistic B⁵⁺ ($Z^2=25$) e-i bremsstrahlung and relativistic e-e bremsstrahlung (`p_plasma_rad_boron11_mw`, `p_plasma_rad_ee_brem_mw`) as an additive layer when `nd_plasma_boron11_vol_avg > 0`, without altering PROCESS's 14-element ADAS impurity enum.
- **Trubnikov Synchrotron Radiation**: Added `i_sync_rad_model = 1` (default `0` = Albajar 2001) computing high-temperature Trubnikov synchrotron radiation via radial-profile integration.
- **Kurskiev (2022) ST Scaling**: Added spherical tokamak energy confinement scaling `i_confinement_time = 53` (`ConfinementTimeModel.KURSKIEV_ST`).

#### 2.6 Aneutronic & Pure-Parabolic Numerical Guards
- Added numerical guards for aneutronic operation (zero neutron power, negative net electric power clamping in costing, zero `p_sep` divertor Wade guard, zero SOL decay lengths, zero-density collision times) and pure-parabolic profiles (`i_plasma_pedestal = 0`, where `n_sep = n_ped = 0`) across `power.py`, `costs.py`, `divertor.py`, `exhaust.py`, `scrape_off_layer.py`, `bootstrap_current.py`, and `physics.py`.

#### 2.7 Curated Standalone Scripts, Inputs & Unit Tests
- Added [`p11b/`](p11b/README.md) with 4 curated `.IN.DAT` templates and 5 portable scan, optimization, and plotting scripts (no external private dependencies).
- Added 14 unit-test modules covering cross-sections, reactivity, fuel composition, dual-temperature balance, radial $P_{ie}$, alpha routing/spectrum, boron bremsstrahlung, Kurskiev/Trubnikov models, and aneutronic guards (**200 unit tests passing**).

### 3. Key New & Extended Input Variables

| Variable | Type / Range | Default | Description |
|---|---|---|---|
| `f_plasma_fuel_protium` | `float [0, 1]` | `0.0` | Protium fuel ion fraction |
| `f_plasma_fuel_boron11` | `float [0, 1]` | `0.0` | Boron-11 fuel ion fraction |
| `f_nd_boron11_electrons` | `float [0, 1]` | `0.0` | Optional electron-relative boron-11 seeding |
| `i_p11b_xsec_model` | `int {0, 1, 2, 3}` | `0` | p-¹¹B cross-section (`0`: Wang 2026, `1`: Nevins–Swain 2000, `2`: Tentori–Belloni 2023, `3`: Sikora–Weller lower bound) |
| `f_p11b_reactivity_mult` | `float [0, 20]` | `1.0` | Global p-¹¹B reactivity multiplier ($f_\sigma$) |
| `temp_plasma_ion_vol_avg_kev` | `float [5, 600]` | — | Volume-averaged ion temperature [keV] (usable as `ixc = 8` when `f_temp_plasma_ion_electron = 0`) |
| `f_temp_plasma_ion_electron` | `float [0, 8]` | `1.0` | Fixed `Ti/Te` ratio; set `0.0` for independent `Ti` |
| `temp_ion_electron_relation_slope` | `float [0, 8]` | `1.0` | Slope `a` in constraint `icc = 94` (`Ti = a*Te + b`) |
| `temp_ion_electron_relation_offset_kev` | `float [-600, 600]` | `0.0` | Offset `b` [keV] in constraint `icc = 94` |
| `i_alpha_split_model` | `int {0, 1, 2}` | `0` | Alpha i/e heating split (`0`: auto, `1`: Stix, `2`: Fenstermacher) |
| `i_pb_alpha_spec` | `int {0, 1}` | `0` | `1`: 5-group p-¹¹B 3α birth spectrum for Stix split |
| `i_alpha_rel_ec` | `int {0, 1}` | `0` | `1`: Maxwell–Jüttner relativistic electron drag in Stix $E_c$ and $\tau_{se}$ |
| `f_alpha_channeled_ions` | `float [0, 1]` | `0.0` | Fraction of alpha electron-heating power channeled to ions |
| `f_alpha_extracted` | `float [0, 1]` | `0.0` | Fraction of alpha power directly extracted out of plasma |
| `eta_alpha_electric` | `float [0, 1]` | `0.0` | Direct conversion efficiency of extracted alpha power |
| `i_sync_rad_model` | `int {0, 1}` | `0` | Synchrotron model (`0`: Albajar 2001, `1`: Trubnikov radial profile) |
| `i_confinement_time` | `int` (added `53`) | — | `53`: Kurskiev (2022) spherical tokamak confinement scaling |

### 4. Known Limitations

- **Radiation**: Boron line radiation is not yet modeled; ADAS deduplication and high-$T_e$ extrapolation for general impurities (`i_brems_model`) remain future work.
- **Non-thermal kinetics**: Beam–target p-¹¹B reactions, general non-Maxwellian ion/electron distributions, and self-consistent 4-species Fokker–Planck 0D kinetics are not yet coupled into the solver (only global `f_p11b_reactivity_mult` sensitivity scaling is currently available).
- **Transport & profiles**: Ion and electron confinement times remain coupled ($\tau_i = \tau_e$), and ion temperature shares the electron profile shape (`alphat`).
- **Aneutronic plant engineering & costing**: Blanket, shielding, divertor thermal loads, direct energy conversion balance-of-plant, and costing models still originate from D-T tokamak assumptions and have only received numerical stability guards for aneutronic operation.

---

## 中文说明

### 标签发布后的文档更新

新增[模型与适用范围说明](documentation/source/physics-models/fusion_reactions/p11b_reactions.md)。三张 EHL-3B 卡保留 ETSC 对照所需的固定温比和约束 2，已更正过时注释，输入值未变。[配对示例](p11b/README.md)另用约束 3、4 检验双温功率平衡。

### 1. 版本概览与上游基线

- **发布标签**：`v3.4.2+p11b.1`（符合 PEP 440 规范，兼容 `hatch-vcs` 构建）
- **开发分支**：`p11b-main`
- **上游基线**：`ukaea/PROCESS @ 02ba0f46` + `win-compat-main @ 1826db52`（Windows 文件句柄幂等性修复）
- **兼容性**：保持原版 D-T / D-D / D-³He 默认行为不变；p-¹¹B 专用模型仅在含硼燃料或显式开启对应开关时生效。
- **随附脚本与算例**：见 [`p11b/README.md`](p11b/README.md)（包含 4 个精选输入卡和 5 个可直接运行的扫描、优化与出图脚本）。

### 2. 相对上游 PROCESS 的主要改动

1. **五组分燃料成分与准中性记账**：将约束 `icc = 91` 扩展为 D + T + ³He + p + ¹¹B = 1，完善含质子与硼-11 的燃料密度 `n_fuel = q_avail / Z_bar` 和燃料平均质量 `m_fuel_amu`。
2. **p-¹¹B 截面库、反应率引擎与 148 keV 共振积分**：新增 `p11b_cross_sections.py` 与 `reactivity.py`，提供 4 套截面模型（`i_p11b_xsec_model`：0 = Wang 2026，1 = Nevins–Swain 2000，2 = Tentori–Belloni 2023，3 = Sikora–Weller 下界），采用分段复合 Gauss–Legendre 积分精确解析 148 keV 窄共振；支持全局反应率乘子 `f_p11b_reactivity_mult`（$f_\sigma$）；将全部 8.683 MeV 反应能与 3 个 $\alpha$ 粒子记入 $\alpha$ 通道（零中子）。
3. **双温求解器与分物种功率平衡**：开放体平均离子温度作为迭代变量 `ixc = 8`（`f_temp_plasma_ion_electron = 0`）；重新启用并统一离子/电子功率平衡约束 `icc = 3, 4`（按辅助加热系统分摊至离子/电子通道，并与总功率平衡 `icc = 2` 严格自洽）；新增仿射 $T_i$-$T_e$ 关系约束 `icc = 94`；将离子-电子库仑热交换功率 $P_{ie}$ 升级为径向剖面积分；修正 summary 绘图与压强剖面中的实际 $T_i/T_e$ 读取。
4. **p-¹¹B 专用 $\alpha$ 功率路由、五群宽谱与相对论 Stix 慢化**：新增 `alpha_slowing_down.py`，提供自动/Stix/Fenstermacher 分配开关 `i_alpha_split_model`、可选五群 3α 出生能谱 `i_pb_alpha_spec`、Maxwell–Jüttner 相对论电子慢化修正 `i_alpha_rel_ec`、波驱动离子能量转移 `f_alpha_channeled_ions`、$\alpha$ 直接引出/直转分支 `f_alpha_extracted` / `eta_alpha_electric`，以及 p-¹¹B 经典慢化快 $\alpha$ 压比 `beta_fast_alpha`。
5. **高温辐射与球形托卡马克约束模型**：外挂式新增硼-11（$Z=5$）相对论 e-i 轫致辐射与 e-e 相对论轫致辐射（`p_plasma_rad_boron11_mw`、`p_plasma_rad_ee_brem_mw`）；新增径向剖面积分版 Trubnikov 高温同步辐射（`i_sync_rad_model = 1`）；新增 Kurskiev (2022) 球形托卡马克约束标度（`i_confinement_time = 53`）。
6. **无中子与纯抛物剖面数值保护**：在功率、成本、偏滤器、排热、SOL 与自举电流模块中补齐无中子零功率、零 SOL 衰减长度、零碰撞密度以及纯抛物剖面（`i_plasma_pedestal = 0`）零分界面/台基密度保护。
7. **配套测试与独立脚本包**：新增 14 个单元测试模块（200 项单元测试全部通过）及独立 `p11b/` 示例与脚本目录。

### 3. 已知限制与免责声明

- 尚未包含硼线辐射、一般非麦氏/束-靶反应动力学、四组分 Fokker–Planck 0D 自洽耦合、$\tau_i / \tau_e$ 解耦、独立 $T_i$ 径向剖面形状以及完整的无中子包层/直转电厂/经济性工程链。
- 本版本附带的算例、POPCON 扫描与 VMCON 优化结果用于物理对比与参数敏感性研究，**不构成** p-¹¹B 点火或工程可行性证明。
