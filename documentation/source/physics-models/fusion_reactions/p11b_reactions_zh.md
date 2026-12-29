# 氢硼聚变物理模型与开关说明

[English](p11b_reactions.md)

本文对应 PROCESS 的 `p11b-main` 分支，模型基线为 `4fa52d6c`。相对论电子换热、储能、输运和全物种轫致辐射等选项在 `v3.4.2+p11b.1` 发布后加入。复现时请同时记录提交号、输入卡和启用的约束。

## 快速查阅

下表列出 EHL-3B 双温算例涉及的主要开关。**程序默认值与算例取值可能不同**。例如，程序默认只在功率平衡中计入折减后的核心辐射，EHL-3B 算例计入全部辐射。

| 输入变量 | 默认值 | 可选值及含义 |
| --- | ---: | --- |
| `i_ie_exchange_model` | 0 | 0 经典 Spitzer 换热，1 相对论电子修正 |
| `i_ie_coulomb_log_model` | 0 | 0 全局库仑对数，1 按径向温度和密度计算局部经验值 |
| `i_electron_thermal_energy_model` | 0 | 0 经典电子内能，1 Maxwell–Jüttner（MJ）电子内能 |
| `i_relativistic_transport_model` | 0 | 0 经典输运损失，1 用 MJ 电子内能计算输运损失，2 按 MJ 储能分配份额并保持经典总输运损失 |
| `i_confinement_power_basis` | 0 | 0 按扣除所选辐射后的功率定标，1 按吸收功率定标并换算输运时间 |
| `i_brems_model` | 0 | 0 旧版混合辐射模型，1 全物种相对论轫致辐射与 ADAS 残差 |
| `i_alpha_rel_ec` | 0 | 0 经典临界能，1 对 α 粒子慢化临界能施加相对论修正 |
| `i_rad_loss` | 1 | 0 全部辐射，1 折减后的核心辐射，2 不显式计入辐射 |
| `i_sync_rad_model` | 0 | 0 原同步辐射模型，1 Trubnikov 径向积分 |

### EHL-3B 相对论双温算例的设置

`ref0c_ehl3b_relativistic` 在双温基准 `ref0b_ehl3b_dualT` 上启用五项修正。以下是相关输入片段，完整输入卡可用文末命令生成。

```text
i_ie_exchange_model = 1
i_electron_thermal_energy_model = 1
i_relativistic_transport_model = 1
i_brems_model = 1
i_alpha_rel_ec = 1
i_ie_coulomb_log_model = 0
i_confinement_power_basis = 0
i_rad_loss = 0
i_confinement_time = 0
tauee_in = 25
hfact = 1
```

**混用模型会触发警告，程序保留用户选择并继续求解。** 例如，只开启相对论换热而保留经典储能时，日志和 `OUT.DAT` 会列出相关开关。旧版含硼算例即使所有新开关均为 0，也会收到提示，因为硼离子与电子之间、电子与电子之间的轫致辐射已经包含相对论修正。

局部库仑对数和定标功率口径单独选择。输运模式 2、全局定标搭配非全辐射口径，以及开启 α 临界能修正却使用 Fenstermacher 加热分配时，程序另有提示。定标公式分母非正属于计算域错误，详见下文。

## 燃料组分与反应率

`f_plasma_fuel_protium` 和 `f_plasma_fuel_boron11` 分别表示质子和硼-11 占燃料离子总数的比例。约束 91 将它们与氘、氚和氦-3 一并计入燃料组分。以电子密度为分母的密度比与燃料离子份额不能直接互换。程序根据可用于燃料的电荷量和燃料平均电荷数求燃料密度。

局部热聚变反应率密度为 $n_p n_B\langle\sigma v\rangle(T_i)$，程序沿径向剖面积分。主反应每次释放 8.683 MeV，产生 3 个 α 粒子。模型将主反应能量全部分配给 α 粒子，中子能量份额取零。

| `i_p11b_xsec_model` | 截面参数化模型 |
| ---: | --- |
| 0 | Wang 等（2026），程序默认，含 4.7 MeV 共振 |
| 1 | Nevins 与 Swain（2000） |
| 2 | Tentori 与 Belloni（2023），随附的 EHL-3B 输入卡采用此模型 |
| 3 | Sikora 与 Weller（2016），用于下界对照 |

`f_p11b_reactivity_mult` 对整个反应率系数乘以同一因子，默认值为 1。EHL-3B 基准卡取 2，另外两张对照卡分别取 1 和 1.6。报告结果时应同时注明截面模型和乘子。该乘子无法区分各共振的不确定度，也不计算非热分布。

聚变功率见 `p_plasma_p11b_mw`，反应率密度见 `fusden_plasma_p11b`。α 粒子产生率密度 `fusden_plasma_p11b_alpha` 已包含因子 3。

## 总功率平衡与双温平衡

| 研究目的 | 功率平衡约束 | 温度与加热设置 |
| --- | --- | --- |
| 与早期 ETSC 的总功率平衡假设对照 | `icc = 2` | 固定 Ti/Te = 4，以 `ixc = 11` 调整额外加热功率 |
| 检验离子和电子各自能否维持稳态 | `icc = 3` 和 `icc = 4` | 固定体积平均 Ti 为 46.67 keV，以 `ixc = 4` 和 `ixc = 11` 求 Te 和额外加热功率 |

对这里的非点火算例，规定 $P_{ie}>0$ 表示能量从离子流向电子。各项以 MW 计，两个通道分别满足

```text
离子输运损失 + 离子向电子换热 = α 沉积给离子的功率 + 离子辅助加热
电子输运损失 + 所选辐射损失   = α 沉积给电子的功率 + 电子辅助加热
                             + 离子向电子换热 + 欧姆加热 + 其他带电聚变产物功率
```

两式相加时，换热项抵消。因此，总功率平衡无法单独证明给定的 Ti/Te 可以维持。**启用约束 3 和 4 时，不要再将约束 2 作为独立等式。** 核对两通道时，先比较归一化前的功率残差。

将 `f_temp_plasma_ion_electron = 0` 设为独立双温模式。此时输入值 0 表示解除固定温比，实际温比由 Ti 和 Te 求得。若要求解 Ti，可用 `ixc = 8`。有相应自由变量时，约束 94 可指定 Ti 与 Te 的线性关系及常数偏移。当前离子和电子温度剖面仍共用形状，两通道共用输运约束时间。

## 相对论电子模型

以下各式取 $x=T_e/(511\,\mathrm{keV})$，$K_\nu$ 为第二类修正贝塞尔函数。换热与储能修正均在局部温度下计算。

### 离子与电子换热

默认模型对径向密度和温度剖面进行积分，使用全局库仑对数和经典的 $T_e^{-3/2}$ 温度依赖。`i_ie_exchange_model = 1` 将局部经典被积函数乘以

$$
R_{ie}(x)=\sqrt{\frac{\pi x}{2}}\,
\frac{1+2x+2x^2}{\exp(1/x)K_2(1/x)} .
$$

该式采用 [Stepney 与 Guilbert](https://doi.org/10.1093/mnras/204.4.1269) 的慢离子极限，保持质量加权有效电荷数不变。

`i_ie_coulomb_log_model = 1` 仅在换热积分中按局部参数计算 $\ln\Lambda_{ie}=31.3-\tfrac12\ln n_e+\ln(1000T_e)$，其中电子密度以 m⁻³ 计，温度以 keV 计。该选项沿用原经验公式。

### 电子储能与压力

`i_electron_thermal_energy_model = 1` 使用扣除静能的 MJ 电子动能。相对于经典内能密度 $3n_eT_e/2$，局部修正因子为

$$
F_e(x)=2+\frac{2}{3x}\left[\frac{K_1(1/x)}{K_2(1/x)}-1\right].
$$

体积积分时用 $n_eT_e$ 加权平均该因子。电子压力仍为 $n_eT_e$，计算压力和 β 时不乘储能修正因子。

| 输出变量 | 含义 |
| --- | --- |
| `e_electron_classical` | 经典电子储能，J |
| `e_electron_mj` | MJ 电子储能，J |
| `e_plasma_electrons_thermal` | 当前储能开关实际选用的电子热能，J |

### 输运损失

`i_relativistic_transport_model` 独立控制输运损失。模式 0 和 1 分别用经典电子储能和 MJ 电子储能除以输运时间。离子储能始终采用经典表达式。

模式 2 将两个通道的输运时间同时乘以

$$
G=\frac{W_i+W_{e,\mathrm{MJ}}}{W_i+W_{e,\mathrm{classical}}}.
$$

这样，固定剖面下的总输运损失与经典模型相同，电子和离子的损失份额按 MJ 电子储能重新分配。这些选项代表不同的输运闭合假设。仅凭平衡态内能无法唯一确定动力学热通量。

### 约束时间的功率口径

记 $P_{\mathrm{abs}}$ 为吸收加热功率，$P_{\mathrm{rad,sel}}$ 为 `i_rad_loss` 选取的辐射功率。

- `i_confinement_power_basis = 0` 沿用 PROCESS 的输运功率口径，以吸收功率减去所选辐射功率进行定标。
- `i_confinement_power_basis = 1` 以吸收功率进行定标，将含 H 因子的结果视为全局约束时间，再换算成输运时间，以免重复计入辐射。用户指定的约束时间也按此规则换算。

$$
\tau_{\mathrm{tr}}=\tau_{\mathrm{global}}\,
\frac{P_{\mathrm{abs}}}{P_{\mathrm{abs}}-P_{\mathrm{rad,sel}}}.
$$

**模式 1 要求吸收功率及扣除所选辐射后的余量均为正。** 求解器试探点越出该定义域时，计算也会停止。若需计入全部辐射，请用 `i_rad_loss = 0`。更换功率口径后应重新评估 H 因子。

| 输出变量 | 含义 |
| --- | --- |
| `p_scaling_absorbed_mw` | 扣除辐射前的吸收加热功率，MW |
| `p_plasma_loss_mw` | 实际传入定标公式的功率，MW |
| `t_energy_confinement` | 有效输运约束时间，s |
| `t_confinement_global` | 所选总热储能除以吸收加热功率，s。混用储能和输运模型时可能与全局定标时间不同 |

## α 粒子加热、提取与氦灰

`i_alpha_split_model = 0` 默认对氢硼使用 Stix 模型，对氘氚使用 Fenstermacher 模型。取 1 或 2 可分别显式选择这两个模型。五组初生能谱 `i_pb_alpha_spec = 1` 和相对论临界能修正 `i_alpha_rel_ec = 1` 默认关闭。两者用于 α 粒子慢化，主体离子与电子之间的换热由 `i_ie_exchange_model` 单独控制。

设 α 总功率为 $P$，沉积分数 `f_p_alpha_plasma_deposited` 为 $d$，提取分数 `f_alpha_extracted` 为 $f$。提取功率为 $dfP$，留给等离子体的加热功率为 $d(1-f)P$。分别核查 `p_alpha_extracted_mw` 与 `p_alpha_plasma_mw`。α 能量通道化会改变保留功率的分配。直接转换电功率 `p_plant_electric_alpha_mw` 使用效率 `eta_alpha_electric`，当前尚未单独计入转换器投资和自耗电。

热氦灰密度可通过 `f_nd_alpha_thermal_electron` 指定，或用 `ixc = 109` 迭代。α 源项为正时，程序用热氦灰密度除以 α 总产生率密度，得到 α 约束时间的诊断值。约束 62 限制其与能量约束时间之比的下限。若要给定该比值并自洽求解包含热化和排灰的粒子平衡，仍需扩展模型。

## 轫致辐射与同步辐射

**旧版混合模型（`i_brems_model = 0`）** 在含硼时显式加入硼离子与电子、电子与电子的相对论轫致辐射。`p_plasma_rad_boron11_mw` 和 `p_plasma_rad_ee_brem_mw` 已计入总辐射。氢、氦和其他有表物种使用混合冷却函数，其轫致贡献未单独拆出。当前模型未包含硼的线辐射和复合辐射。

**全物种模型（`i_brems_model = 1`）** 对每个有 ADAS 表的物种分别计算

$$
p_j=p_{ei,j}^{\mathrm{rel}}+
\max\left(p_{\mathrm{ADAS},j}-p_{ei,j}^{\mathrm{classical}},0\right).
$$

电子与离子的轫致修正因子为 $1+0.7936x+1.874x^2$。经典连续谱估算采用表中平均电荷数的平方，对部分电离杂质只能近似分离连续谱。硼-11 电荷数取 5。全等离子体的电子与电子轫致辐射只计算一次，无硼时也计入。核心辐射折减仅作用于表中扣除经典轫致后的残差。

`p_plasma_brems_mw` 表示显式计算的轫致功率，单位为 MW。旧模型只含硼离子与电子、电子与电子两项。**跨模型比较时，统一用总辐射减去同步辐射得到非同步辐射功率**，其中仍可能含线辐射和复合辐射。

`i_sync_rad_model = 1` 使用轴上环向磁场对 Trubnikov 同步辐射公式进行径向积分。反射系数影响逃逸功率，当前尚无独立的同步辐射或轫致辐射对外发电回收通道。

## 复现 EHL-3B 对照算例

在已安装本分支的环境中，从仓库根目录运行以下命令。一次运行生成三组对照。

```bash
python p11b/scripts/optimize_st_dualT.py --cases ref0a_ehl3b_forced4x ref0b_ehl3b_dualT ref0c_ehl3b_relativistic
```

| 算例 | 主要用途 |
| --- | --- |
| `ref0a_ehl3b_forced4x` | 固定 Ti/Te = 4，用约束 2 复现早期 ETSC 对照假设 |
| `ref0b_ehl3b_dualT` | 用约束 3、4 求解双温平衡，保留旧版物理模型 |
| `ref0c_ehl3b_relativistic` | 同样求解约束 3、4，开启前述五项相对论修正 |

脚本采用 ICRF 加热，直接运行随附的 EHL-3B 原始输入卡则采用 ECRH。三组对照均指定 25 s 输运时间，H 因子为 1。`i_confinement_time = 48` 才选择 Buxton NSTX 定标。旧版在指定时间时可能输出容易误解的模型 48 初始化提示，请以实际输入和结果核对。

在 `p11b/outputs/st_dualT_opt/` 中检查生成的输入卡、`OUT.DAT` 和 `st_dualT_opt_summary.json`。重点比较启用的约束、温度、辅助加热功率及两通道残差。JSON 中的 `Pnon_sync` 为非同步辐射，`Pbrem_explicit` 为显式轫致功率。旧字段 `Pbrem` 在旧模型下采用非同步辐射近似，在新模型下取显式轫致功率。

科学增益 `big_q_plasma` 的分母为注入的加热与电流驱动功率、束离子轨道损失功率及欧姆加热功率之和。评估工程净电还需另算厂用电和能量转换。使用中性束时应分别核查注入、穿透、轨道损失和沉积功率。主束的离子加热份额及穿透份额可能沿用默认值或共享值。

**解读结果前**，请检查温度截断、密度和 β 限值、自举电流限制、加热功率边界以及线圈几何。若分离面密度或功率非正而跳过 Wade 计算，输出的零热负荷仅为占位值。主反应中子份额取零不能据此确定屏蔽要求。求解收敛只说明所选约束得到了满足，随附算例仅用于模型对照，不能证明点火或工程可行性。
