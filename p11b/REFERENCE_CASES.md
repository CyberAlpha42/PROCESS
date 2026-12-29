# EHL-3B 双温对照复现指南

[English summary](#english-summary) · [示例与安装说明](README.md) · [物理模型](../documentation/source/physics-models/fusion_reactions/p11b_reactions.md)

这组算例回答一个问题。在相同的离子温度、密度和约束时间下，如果要求离子与电子各自满足功率平衡，维持该状态需要多少加热功率？

## 复现步骤

使用 `p11b-main` 分支，在仓库根目录按[安装说明](README.md#2-installation)配置环境。运行前记录提交号，并为每次比较选择独立的输出目录。

```bash
git -C . rev-parse --short HEAD
python p11b/scripts/optimize_st_dualT.py --cases ref0a_ehl3b_forced4x ref0b_ehl3b_dualT --out-dir p11b/outputs/ehl3b_pair
```

[脚本](scripts/optimize_st_dualT.py)从[基准卡](inputs/ehl3b_base.IN.DAT)生成两张输入卡。两组均使用 ICRF 离子加热、截面模型 2、反应率乘子 2、体积平均 Ti 约 46.67 keV 和指定的 25 s 能量约束时间。直接运行原卡使用 ECRH，不能替代这个配对实验。此命令只运行 PROCESS，无需安装 ETSC。

- **ref0a** 沿用早期 ETSC 的全局平衡假设。固定 Ti/Te = 4，使用约束 2 和迭代变量 11 求额外加热功率。
- **ref0b** 固定 Ti，使用约束 3、4 和迭代变量 4、11 求 Te 和额外离子加热功率。通道间换热在两个平衡式相加时抵消，无需重复加入约束 2。

## 参考结果与检查方法

2026-12-29 在 `p11b-main` 的 `b77aa8a2` 上复跑。物理代码与 `v3.4.2+p11b.1` 相同。以下为四舍五入后的对照值。打开输出目录中的 `st_dualT_opt_summary.json`，按 `cases` 下的完整算例名称读取各字段。

| 字段 | 含义 | ref0a | ref0b |
| --- | --- | ---: | ---: |
| `Ti_Te` | 离子与电子温度比 | 4.000 | 1.378 |
| `Pfus` | 聚变功率 MW | 120.554 | 120.554 |
| `Prad` | 总辐射 MW | 82.957 | 193.557 |
| `P_ie` | 离子传给电子的功率 MW | 2518.943 | 197.753 |
| `Pcd_prim` | 主系统电流驱动注入功率 MW | 14.840 | 2.811 |
| `Pextra` | 额外加热 MW | **−9.150** | 134.827 |
| `Pinj` | 总注入功率 MW | 5.690 | 137.638 |
| `Q` | PROCESS 等离子体增益 | 21.187 | 0.876 |
| `sqsumsq` | 约束残差范数 | 2.22 × 10⁻¹⁶ | 1.39 × 10⁻¹⁰ |

**先看变量边界，再解读 Q。** ref0a 的电流驱动注入已超过全局平衡要求的总注入功率。求解得到的额外加热为 −9.150 MW，低于生成卡的 `boundl(11) = 0.001` MW。脚本的 `feasible` 标志检查选定约束的违反程度，不能排除变量越界。该 Q 仅供比较全局平衡假设，不能作为可实现的加热点。

ref0b 中电子温度升高，离子向电子传递的功率下降，辐射增加。聚变功率近似不变，但所需注入功率显著提高。请在对应的 `.OUT.DAT` 中分别检查离子与电子残差，在 `.IN.DAT` 中核对实际启用的约束，并查看 `.process.log` 中的警告。该算例的环向归一化 β 约为 12.4，另有线圈工作电流和 TF/PF 几何碰撞提示。两组均未施加完整工程约束，不能由此论证点火或工程可行性。

## 相对论电子模型对照

在发布标签 `v3.4.2+p11b.1` 之后的开发分支上，显式选择第三个算例。

```shell
python p11b/scripts/optimize_st_dualT.py --cases ref0b_ehl3b_dualT ref0c_ehl3b_relativistic --out-dir p11b/outputs/ehl3b_rel
```

两组均求解约束 3、4，使用 25 s 输运时间和全局经验库仑对数。ref0c 同时开启相对论换热、电子储能、输运、全物种轫致及 α 临界能修正。ref0b 沿用旧版含硼混合辐射模型，出现部分修正警告符合预期。

| 算例 | Ti/Te | 非同步辐射 MW | 显式轫致 MW | 注入 MW | 科学 Q |
| --- | ---: | ---: | ---: | ---: | ---: |
| ref0b | 1.37828 | 162.029 | 128.380（仅 B 与 e–e） | 137.638 | 0.87588 |
| ref0c | 1.38308 | 167.138 | 167.055（全物种估算） | 147.275 | 0.81857 |

跨模型比较用 JSON 中的 `Pnon_sync`。单独核查显式轫致用 `Pbrem_explicit`。旧字段 `Pbrem` 在旧模型下沿用非同步辐射近似，在新模型下取显式轫致。两组均超过卡内 β 限值，结果只用于比较模型。

## English summary

Run the command above from the repository root after installing this branch. The two PROCESS cases share the same prescribed ion temperature, density, 25 s confinement time, reactivity multiplier of 2 and ICRF heating. The first reproduces the fixed temperature ratio used in the earlier ETSC comparison. The second solves separate ion and electron balances. Running the original input directly selects ECRH.

Compare the JSON fields in the table with the generated inputs, output reports and logs. **The fixed-ratio result violates the lower bound on extra heating.** Its reported gain of 21.187 requires −9.150 MW of extra heating, below the 0.001 MW lower bound. The script can report small constraint residuals even when a variable violates a bound. The dual-temperature case gives a gain of 0.876 and still carries beta and coil concerns. Neither case establishes plant feasibility.
