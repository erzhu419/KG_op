# Round-8 裁决：执行与账本签收；原动态主张未获确认；建议只推进一次有明确停止条件的 Path 2A

**我接受 phase1b_tracka_v2 作为执行合规、费用完整结算、主检验结论可复算的确认实验。**本轮没有发现足以否定整个批次、要求重跑 Phase 1B 的错误。

**但我不签署“全部材料完全可靠、无遗漏瑕疵”这个更强结论。**固定提交中仍有四项应当零重算补齐或纠正的材料问题。其中两项涉及你们正在用于战略判断的核心结果，不能仅靠 handoff 中的文字断言代替可复核数据。

**战略裁决：不建议直接采用 Path 1，以当前证据重构后立即投 OR。推荐一次独立预注册、边界明确的 Path 2A；但必须加入“同等统计质量风险下的全域停止”对照。**仅把 CFLP 调难到 NearestContext 无法在 30 秒内完成全局证明，仍不足以建立 YA 的独特贡献。如果这一次公平比较仍不能显示增量价值，应转 Path 2B，不再不断更换困难度寻找有利结果。

---

## 一、执行、账本与 Round-7 P2：通过，但明确签收范围

### 1.1 本轮实际核验的证据范围

我读取了固定提交 859d95741ba750b1f643cd210c90c71b996e4c3b 中的三份结果文件、handoff 和 Codex 审计报告，并对照了冻结的执行及统计代码。

三份 JSON 的 SHA-256 为：

| 文件 | SHA-256 |
| --- | --- |
| phase1b_tracka_confirmation_summary.json | b41df149b358ff10dbe9f4393105043ffa1f5fd891c6b4e00432b447db7e5af4 |
| phase1b_tracka_v2_diagnostics.json | cf0d67910420ccb443446e81ca41f598865a7477a5e76d384bd40d33a909588b |
| phase1b_tracka_v2_settled_ledger.json | 76d8e44bb14444fa629352e15c8db66c3e9b87e6e353e985ba720564918469e6 |

GitHub 提交差异支持本轮是结果、审计与工作流材料的更新，未改变核心执行源码和历史科学 manifest，也未涉及 Paper 1 文件。[固定提交对比](https://github.com/erzhu419/KG_op/compare/e6fb86103bc7ab548e0f7a3260b59ca261a3f933...859d95741ba750b1f643cd210c90c71b996e4c3b)

**审计边界必须写清楚：**我独立核验的是固定源码、已提交汇总、诊断、结算账及其中的统计充分量；没有重新逐条读取服务器上的全部 11,520 份 arm 原始 JSON 和全部 23 份原始 shard receipt。因此，“本轮独立重做了全部原始记录法医审计”不是准确表述。

### 1.2 执行完整性与时钟契约：支持签收

提交的汇总与诊断在以下项目上相互一致：

| 项目 | 核验结果 |
| --- | --- |
| 应有／实际 arm-run | 11,520 / 11,520 |
| 缺失记录 | 0 |
| budget_contract_failed | 0 |
| 无效的 30 秒服务结果 | 0 |
| execution_audit | 11,520 / 11,520 |
| 原模型可行性检查 | 11,520 / 11,520 |
| 适用的 $B_0$ 路径保护 | 4,608 / 4,608 |
| 适用的 scorer 不变性检查 | 6,912 / 6,912 |
| $B_0$ 最晚启动时间 | 23.294351 秒 |
| 相对 24 秒边界的最小余量 | 0.705649 秒 |

这些数据支持 Round-7A 的对称工程缓冲调整实现了预期作用。[确认汇总](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_confirmation_summary.json) [诊断文件](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v2_diagnostics.json)

不过，**必须保留 observed_wall_sec max = 31.46033s 的披露**。本轮通过的是“30 秒以内产生、可合法计入的解与证书状态”以及完整 $B_0$ 预算保护；不是操作系统层面保证每个进程在 30.000 秒前返回。handoff 对此已经作出了正确区分，不应在论文摘要或图注中再次简化成“所有运行严格在 30 秒内完成”。

### 1.3 费用与 P2：当前 cohort 正式关闭

我复核的费用分解如下：

| 项目 | core-hours |
| --- | --- |
| Stage 1A：源档案 | 7.29533558 |
| Stage 1B：目标参考求解 | 2.78301053 |
| Stage 2：拟合与校准 | 0.05027896 |
| Attempt-1 中止费用结转 | 9.10104525 |
| Stage 3 v2 | 92.13010114 |
| **全周期合计** | **111.35977146** |
| **130 小时上限剩余** | **18.64022854** |

即：

$$
10.12862507+9.10104525+92.13010114
=111.35977146.
$$

旧 Attempt-1 的失败和费用没有被删除，当前账本没有活动预留。23 个 receipt 路径中的 shard 范围可以重建为连续、不重叠的四个覆盖区间：

$$
[0,960),\quad [0,288),\quad [0,8),\quad [0,1152).
$$

**Round-7 P2 对本批次的费用对账问题可以关闭。**[结算账](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v2_settled_ledger.json)

这里有一个只需准确表述、无需再修实验的精度细节：按约定的八位小数费用相加，十进制差确为零；原始 JSON 中 2.7830105299999994 一类浮点尾数会产生约 $6\times10^{-16}$ 小时的表示差异。这不是漏费，也不影响预算裁决。但本轮源码没有修改通用舍入逻辑，所以应写“本批次对账关闭”，不能写成“已永久修复所有未来账本的通用精度问题”。

---

## 二、仍需补齐的四项材料问题：全部零重算，不要求重跑 Phase 1B

这些是**发表前的证据与表述修正项**。没有一项需要再次运行求解器。

| 项目 | 精确问题 | 最小修补 |
| --- | --- | --- |
| **R8-P1-1：实例规格错误** | handoff 第 143 行写成 15/45/64；冻结 manifest 明确是 **24 设施／48 客户／32 场景**，runner 也读取这些字段。 | 将 handoff、后续稿件和图表中的规格统一改为 **24/48/32**。 |
| **R8-P1-2：YA–NN 直接配对检验未完整封存** | handoff 报 SE=0.3504、`df=118.70`、双侧 p=0.4419；但 diagnostics 的额外比较中没有直接 YA–NN 对照，无法从现有字段独立重算该配对方差。 | 导出每个 regime 的 $n,\bar D,s_D^2$，或 144 个目标级配对差值，并附生成脚本及原数据绑定。 |
| **R8-P1-3：“全部 gap≤1%”缺精确计数** | diagnostics 只导出 rel_gap_Lref_mean 和 p95，没有最大值或 <=0.01 的计数。均值、95 分位及 2% 命中率都不能证明“全部在 1% 内”。 | 从现有记录导出各 cell 的 n_finite、`max_gap`、`count_gap_le_0p01` 和总分母。 |
| **R8-P1-4：八档案校准诊断未实际导出** | diagnostics 第 34–162 行的八个 archive receipt 均有 calibration:{}、`q_0_ya:null`、`q_0_y:null`；也没有封存 handoff 所称的两项 8/8 检查结果。 | 补八行真实校准阈值及模型指纹／检查结果，支持 q_YP <= q_YA、Q120 与 Q60 隔离等声明。 |

定位依据：[handoff](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/workflow/03_diagnosis/batch_009_round8_phase1b_tracka_confirmation/01_handoff.md)、[冻结 manifest](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_frozen_manifest.json)、[diagnostics 的 Stage 2 字段](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v2_diagnostics.json#L34-L162)、[额外比较部分](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v2_diagnostics.json#L1679)。

尤其需要注意：

$$
5.414260155-5.143955365
=0.270304790\text{ 秒}
$$

这个 YA–NN 均值差可以独立重算；**其配对标准误不能用“两个方法分别相对 Dynamic 的方差”拼出来，因为缺少协方差。**目前不能把 p=0.4419 标成“已由本轮独立复核”。

即使补出的 $p\approx0.44$ 完全正确，也只能支持“未检测到差异”，不能支持“已经证明等价”或“统计上完全打平”。

---

## 三、统计结论：主假设全部未拒绝，这一结论可靠

### 3.1 主检验独立重算通过

冻结代码先对每个目标的四个档案取平均，再进行目标级配对比较。令

$$
D_{fi}^{(b)}
=
\frac14\sum_{a=1}^{4}
\left(Y_{b,fia}-Y_{D,fia}\right),
\qquad
Y=\min(T_{\mathrm{stat},2\%},30).
$$

正值表示 Dynamic 更快。两个 regime 等权汇总：

$$
\widehat\Delta_b
=
\frac{\bar D_{P}^{(b)}+\bar D_{M}^{(b)}}{2},
\qquad
v_f=\frac{s_f^2}{4n_f},
$$

$$
T_b=\frac{\widehat\Delta_b}{\sqrt{v_P+v_M}},
\qquad
\nu=
\frac{(v_P+v_M)^2}
{v_P^2/(n_P-1)+v_M^2/(n_M-1)}.
$$

我用已提交的均值与样本方差重算得到：

| Dynamic 比较对象 | $\widehat\Delta_b$：秒，正值有利 Dynamic | 单侧 $p$ |
| --- | --- | --- |
| FullDom-Q120-LPComp | +0.565501 | 0.0850129 |
| NearestContext-LPComp | −1.194780 | 0.9963320 |
| YA-Cut-Only | −1.465085 | 0.9999952 |
| Monolithic-Static | +1.819697 | $4.95\times10^{-11}$ |
| EpochMatched-Static | +0.091980 | 0.1794714 |
| CutGen-Portfolio | −0.827496 | 0.9944257 |

与提交结果一致。[主检验充分量](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_confirmation_summary.json#L616-L778) [冻结统计代码](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2196-L2390)

因此：

$$
p_{H_1}=0.9963320077,\qquad
p_{H_2}=0.9999951691,\qquad
p_{H_3}=0.9944257179.
$$

三个 Holm 调整后 $p$ 值均为 1，三个家族均未达到预设确认条件。

**必须保留的结论是：原先预注册的三项 Dynamic 优越性主张均未获确认。**

### 3.2 三个不能扩大解释的地方

**第一，“未拒绝”不等于“被证伪”。**
handoff 的若干位置仍使用 falsification 或 honestly_falsified。应统一为：

> None of the three preregistered superiority hypotheses was confirmed.

也不能把 $p=0.1795$ 翻译成“Dynamic 与 EpochMatched 已被证明等价”。

**第二，当前主推断是条件于实现的档案。**
每个 regime 的 72 个目标先平均四个档案，这避免了把 11,520 条运行误当独立样本。但目标级标准误没有充分表达“未来重新抽取整个档案”的变异。

例如，在交叉模型

$$
D_{ai}=\mu+A_a+B_i+E_{ai}
$$

下，总体均值方差包含

$$
\operatorname{Var}(\bar D)
=
\frac{\sigma_A^2}{A}
+
\frac{\sigma_B^2}{n}
+
\frac{\sigma_E^2}{An}.
$$

仅对目标重抽样不能恢复第一项。因此，**8/8 档案方向一致是有价值的稳健性证据，但不是八次完全独立的确认试验。**不需要倒改本轮冻结分析；需要限制其推断范围。

**第三，YA 的强正结果属于探索性重定位。**
YA 明显优于 Cold 和 Y 是值得重视的发现，但不能事后把它替换成 Phase 1B 原本确认成功的主假设。反向的“Dynamic 显著更差”以及其他大量次要比较，也应与原 Holm 家族分开报告。

另外，源码中的 “Exact Welch–Satterthwaite test” 应理解为“精确按冻结公式执行”；Welch–Satterthwaite 本身并不是无分布假设的有限样本精确检验。这是措辞修正，不影响本轮未确认的结论。

---

## 四、当前数据实际证明了什么

### 4.1 结果格局确实对原叙事不利

以下均为两个 regime 等权汇总：

| 方法 | ID capped $T_{\mathrm{stat},2\%}$ 均值 | ID $T_{K,2\%}$ 均值 | OOD $T_{K,2\%}$ 均值 |
| --- | --- | --- | --- |
| Online-Cold | 12.154 s | 11.504 s | 12.017 s |
| Y-Cut-Only | 11.727 s | — | — |
| **YA-Cut-Only** | **5.144 s** | 2.287 s | 2.158 s |
| **NearestContext-LPComp** | **5.414 s** | **0.713 s** | **1.036 s** |
| FullDom-Q120-LPComp | 7.175 s | 1.955 s | 2.939 s |
| Dynamic-RstarQ | 6.609 s | 1.003 s | 1.322 s |

数据支持：YA 相对 Cold 和坐标 Y 有大幅收益；简单检索是必须正面面对的强基线；当前神经生成与动态耦合没有提供预设的增量价值。[确认汇总](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_confirmation_summary.json) [诊断文件](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v2_diagnostics.json)

但“YA 与 NN 构成已经确认的双服务 Pareto 前沿”仍然写得过满。YA 的 pooled 均值仅比 NN 低约 **4.99%**，其直接差异尚缺完整封存的配对推断；NN 在当前 ID 数据中同时提供了更强的全局证书。

更准确的表述是：

> YA 与 NN 是当前最有竞争力的两类策略；前者的聚合局部化收益明确，后者在发现时间与确定性全局认证上更强。YA 相对 NN 的独特部署价值尚未确认。

### 4.2 “NN 不需要交换性、100% 全局认证”必须拆成两个命题

**成立的命题：**只要原模型可行性与全域上下界有效，已交付的全局 2% 证书不依赖任务交换性。

**不能推出的命题：**NN 对未来任务总能在 30 秒内交付全局证书。

本批观测是：

- ID：**576/576** 全局交付；
- OOD：**575/576** 全局交付，其中 primary 是 287/288。

所以“100%”应限定为本批 ID 观测比例。[诊断文件](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v2_diagnostics.json)

同时，NN 的 $T_K=0.713$ 秒不是“0.713 秒完成全局认证”。源码明确在在线臂结束后，用独立参考下界计算：

$$
T_{K,0.02}
=
\inf\{t:U_t\le1.02L_{\mathrm{ref}}\}.
$$

这是**事后审核的发现时间**。当前应比较的是 NN 约 5.414 秒的认证服务与 YA 约 5.144 秒的统计质量服务；发现时间另列。[事后审核源码](https://github.com/erzhu419/KG_op/blob/23d74a8057858202526b7c5e568592ad88d28add/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L3170-L3193)

对于 gap 表述，如果

$$
0<L_{\mathrm{ref}}\le z^\star\le U,
$$

则

$$
\frac{U-z^\star}{z^\star}
\le
\frac{U-L_{\mathrm{ref}}}{L_{\mathrm{ref}}}.
$$

因此，通过基于 $L_{\mathrm{ref}}$ 的 1% 审核确实足以保证真实次优度不超过 1%。但目前还需补出前述精确计数，而且无需把 $L_{\mathrm{ref}}$ 称为“精确最优真值”。

### 4.3 两条机制解释应降为有根据的假说

**Epoch 调度解释很有说服力，但还不是完整因果分解。**

Dynamic 相对 Monolithic 的 1.820 秒优势，在 EpochMatched 对照下剩下约 0.092 秒。这支持“调度匹配消除了大部分原先可能归于反馈的差异”。不能据此宣称已经严格分解出“95% 的动态收益来自调度”。

**节点数不能单独证明对偶树饥饿。**

0.1 vs 29.4 与预算碎片化解释一致，但低节点数也可能来自根节点处理、presolve、提前认证等。动态臂的节点合计还包括 $B_0$ 工作。最好从已有 epoch audit 零重算导出：

- 建模、根节点与实际求解耗时；
- 各 epoch 的合法 bound 改善；
- 重启次数；
- 未交付运行的有效 MILP 时间。

在此之前，将 handoff 中的 “Law” 改成“当前族与预算下的机制观察”，并将“starved … caused”改成“与预算分割及重复启动造成的证明进展不足相一致”。

---

## 五、Path 1：OR 拒稿风险高，关键原因不是算法简单

**如果我是处理这篇 OR 投稿的审稿人，当前版本很容易形成一条实质性的拒稿意见：**

> 原先主打的动态双向机制未获得预注册确认；剩余方法相对坐标局部化和冷启动有优势，但相对强检索基线未展示清晰增量，且提供的证书更弱。现有理论和实验尚未证明所提出机制在什么结构下具有不可替代的价值。

这不是“NN 比神经网络简单，所以新论文不能发表”。问题在于：**简单基线目前承担了更多服务，而新机制没有清楚证明为何值得采用。**

当前 Path 1 有四个叠加风险：

1. 原 Dynamic 主叙事全部未获确认。
2. YA 的强优势来自相对 Cold/Y 的探索性重定位，而最强竞争者是 NN。
3. 两个经济 regime 仍来自同一个两阶段 CFLP 生成结构，无法支撑原“通用双向框架”的范围。
4. 若核心理论最后只是 split conformal 排序统计量、域嵌套与证书传递的直接组合，理论重量不足以弥补实证增量的不确定性。

已有文献也使重新包装的空间变窄：

- ConPaS 已研究通过预测部分整数变量来缩小搜索空间；其中 ConPaS 是 **Contrastive Predict-and-Search**，不是 Conformal。[proceedings.mlr.press](https://proceedings.mlr.press/v235/huang24f.html?utm_source=chatgpt.com)
- Clarke–Stellato 的层级 MIP 工作已经结合高层决策、低层优化与共形性能保证，并包含设施选址实验。[arxiv.org](https://arxiv.org/abs/2512.03547?utm_source=chatgpt.com)
- **最直接的新近竞争者是 ICML 2026 的 *Conformal Prediction for Early Stopping in Mixed Integer Optimization***：利用求解器状态校准提前停止，针对“找到好解早、证明最优晚”的情形，实验包含 CFLP-medium。它并非你们完全相同的两阶段族，但方法定位直接相关。[proceedings.mlr.press](https://proceedings.mlr.press/v306/clarke26a.html?utm_source=chatgpt.com)

因此，我不会说 Path 1 “必然一票拒稿”；我会说：**以当前证据直接投 OR，存在很强、很容易写清楚的拒稿理由，不值得把希望寄托在叙事重构上。**

仍应保留的核心资产是：YA 相对坐标几何的稳定大效应、集合级近优保留、服务分层、严格预算契约，以及这次完整的负面确认结果。应收缩的是未经确认的主张，不是删除这些证据。

---

## 六、推荐 Path 2A，但研究问题与对照必须升级

### 6.1 新问题应当这样写

> 在近优离散决策具有替代性、全域对偶证明成本较高的结构族中，集合级聚合局部化能否在相同质量容忍度与统计失效风险下，提供检索、坐标局部化和全域统计停止不能取得的稳定收益？一次不重启的检索暖启动是否进一步改善该收益？

这个问题能区分三种贡献：

- 聚合几何是否有独特价值；
- 检索与几何是否互补；
- 统计证书是否只是用较弱保证换取较短时间。

**只检验“NN 的确定性全局证明变慢，而 YA 的统计证书仍然快”，无法区分第三种解释。**

### 6.2 难度开发只允许一个有上限的步骤

建议先做一个**不超过 6 core-hours 的开发诊断**，最多四个预先声明的原生参数格，每格 12 个开发目标。例如：

$$
(I,J,S)\in\{(30,60,32),(36,72,32)\},
\qquad
\xi\in\{0.01,0.03\},
$$

其余经济参数先固定为一个既有 regime。这里给的是候选开发规格，不是已经证明有效的困难区。

选择依据应是原生结构和全域求解的 primal–dual 分离，**不能是 YA 相对 NN 的胜率**。可预先采用以下粗粒度开发门：

- 至少 9/12 个开发实例在 5 秒内出现通过离线 2% 审核的 incumbent；
- 至多 8/12 个实例在 30 秒内完成全域 2% 证明；
- 在预先固定的较长离线时限内，能够取得支持源见证与质量审核的合法界；
- 先选中一个生成分布，再冻结；确认阶段保留其全部新抽样实例。

这些是开发选择规则，不能作为显著性结论。若四格均不具备所需分离，停止这次开发，不继续增加第五、第六格。

**不要逐实例筛选“NN 30 秒失败”的测试集。**这种选择会直接使结论变成“在基线失败的条件下，新方法表现如何”，无法支持你们希望提出的正常部署价值。

### 6.3 以四臂因子设计为核心，保留三个必要对照

核心是：

| 搜索域 | 冷启动 | 相同冻结 NN 初始化策略 |
| --- | --- | --- |
| 全域 | Full-Cold | NN → Full |
| YA 域 | YA-Cold | NN → YA |

再加入：

1. **NN → Y**：隔离 aggregate 几何相对坐标几何的价值。
2. **NN → Full + 有效校准的统计停止**：匹配 $\eta=2\%$、$\delta=0.05$ 的服务风险。
3. **当前强 NN120 确定性全域基线**：当校准独立性使前述匹配臂只能用 NN60 时，不能把 NN120 从实验中删掉。

所有臂固定同一 30 秒完整在线时钟、单线程设置、可用信息与执行审计。NN→YA 只启动一次受限 MILP，不做 epoch 重启。

有两个实现细节必须提前冻结：

- 当前 NN 实际完成了平均 16 次 LP completion；$T_K=0.713$ 秒只是首次发现合格解的时间。**不能把它当成“整个检索准备阶段只需 0.7 秒”。**若新设 1 秒或 2 秒初始化上限，这是新策略，必须在 NN→Full 与 NN→YA 中对称使用。[NN 实现](https://github.com/erzhu419/KG_op/blob/23d74a8057858202526b7c5e568592ad88d28add/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L3004-L3147)
- NN 候选不一定属于 YA 域。候选不在域内时，预先规定拒收暖启动并继续 YA 冷启动，准备成本照计。不能在线调 $q$、投影或扩大域来使组合成功。

### 6.4 同风险停止基线必须真正有效

“给全域 MILP 加一个共形 gap 预测器”还不够。

如果反复在回调上查看点态预测区间，然后在第一次满足阈值时停止，**点态覆盖率不能自动变成任意停止有效性**。应校准整个预定停止规则，或使用一个对任意候选、任意时刻都有效的共同覆盖事件。

还要处理一个容易漏掉的检索泄漏：

> 如果统计停止的校准分数依赖 NN 搜索轨迹，calibration 任务不能查询包含自身已知解的 NN120 索引。

清楚的方案是：

- train60 固定检索索引、预测器和策略；
- cal60 在索引外运行同一策略并校准；
- test 查询相同的 train60 索引；
- 另保留 NN120 确定性全域臂。

也可以保留 NN120，再另外取得独立校准任务。仅删掉校准任务自己的最近邻，并不会自动恢复普通 split-conformal 证明。

这个限制针对**依赖搜索轨迹的校准**。若统计停止来自策略无关的合法下界事件

$$
\Pr\{L_{\mathrm{meta}}(C)\le z^\star(C)\}\ge1-\delta,
$$

那么在该事件上，任意合法 incumbent 满足

$$
U_t\le1.02L_{\mathrm{meta}}(C)
$$

即可支持质量结论，NN120 不会因为使用了校准来源来生成候选而自动破坏该事件。冻结 YA 域的集合保留保证同样具有这种策略无关性。

分别比较两个各自使用 $\delta=0.05$ 的实验臂，不需要按臂数平分覆盖风险。但若**一个部署臂**选择两种统计证书中最早到达者，则要联合校准，或明确分配

$$
\delta_{\mathrm{geo}}+\delta_{\mathrm{stop}}\le0.05.
$$

确定性全域证书不增加这一统计失效预算。

### 6.5 最危险的成本障碍在离线端

让全域对偶更难，也会让 YA 所需的合法近优源见证更难取得。**这是 Path 2A 的核心可行性门，不是实验做完再补的一张成本表。**

对于当前 $n_{\mathrm{cal}}=60,\delta=0.05$ 的 split conformal：

$$
k=\left\lceil61\times0.95\right\rceil=58.
$$

因此，只要 60 个校准分数中有至少 3 个因未取得合法见证而成为 $+\infty$，就有

$$
q_{(58)}=+\infty,
$$

局部化可能直接退化。

不能通过删除这些任务、放宽近优合法性要求或只保留易求来源来避免退化。新研究必须记录合法见证获得率、无限分数率、全域退化率及全部失败费用。

成本比较还要进一步公平：

- NN 的有效性不要求每个源解都带近优证书；
- YA 的集合保留构造可能需要这种证书；
- 因此应同时报告“已有共同档案为沉没成本”和“各方法独立构建所需档案”两种部署情境。

当前 $N_{\mathrm{BE}}=346/548$ 的算术正确，但它是共同费用约定下**相对 Cold** 的结果，不证明 YA 相对 NN 值得部署。[成本诊断](https://github.com/erzhu419/KG_op/blob/859d95741ba750b1f643cd210c90c71b996e4c3b/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v2_diagnostics.json)

若比较同一服务下的 YA 与 NN，真正相关的是

$$
N_{\mathrm{BE}}^{\mathrm{YA:NN}}
=
\left\lceil
\frac{\Delta C_{\mathrm{offline}}}
{\mathbb E[T_{\mathrm{NN}}]-\mathbb E[T_{\mathrm{YA}}]}
\right\rceil,
$$

且必须先有正的、可信的在线收益和可比较的交付服务。

以七臂、72 目标、四档案为例，仅在线名义时域就达到

$$
7\times72\times4\times30/3600=16.8
$$

core-hours，尚未计入新档案、参考求解、校准和进程开销。**旧项目剩余 18.6402 小时不能被当成足够完成新确认研究的现成预算。**

### 6.6 预先写死成功与停止解释

建议新确认仍以至少 72 个全新目标、至少四个独立档案为起点；具体样本量在开发阶段依据配对变异与预设最小效果确定后冻结，不中途看显著性加样。执行顺序随机化，并保留节点／时间批次信息。

预先限定三组问题：

| 新结果 | 允许得出的结论 |
| --- | --- |
| NN→YA 优于同风险 Full-stat-stop，且优于 NN→Y | 支持聚合局部化的独特价值。 |
| NN→YA 进一步优于 YA-Cold | 支持检索与几何的一次性互补。 |
| 只优于确定性全域证明，未优于同风险统计停止 | 支持服务风险取舍，不能作为几何创新的核心胜利。 |
| YA-Cold 已足够好，NN→YA 没有增量 | 保留几何方法，放弃组合互补主张。 |
| 强 NN 仍同速或更快，或离线成本／无限分数使 YA 无部署优势 | 转 Path 2B，停止继续调困难度寻找优势。 |

可以沿用“预先定义的比较家族＋Holm＋至少 10% 实际改善门槛”，但要明确每个新假设对应什么贡献。不能再用一个 omnibus “全都赢”或事后选择的最好比较代替识别。

---

## 七、OR 理论应收敛到什么位置

最有希望的理论方向是**替代性离散结构中的集合级聚合局部化**，而不是继续证明一个越来越复杂的动态调度器有效。

一个可研究的结构例子是：存在 $m$ 对可替代设施，近优解每对恰开一个。逐坐标覆盖可能允许全部

$$
2^{2m}=4^m
$$

个二进制组合；而成对约束

$$
y_{2k-1}+y_{2k}=1,\qquad k=1,\ldots,m
$$

只保留 $2^m$ 个组合，并可以保留近优集合。

但这只是一个**待发展为严谨结果的结构思路**，不能直接写成求解复杂度定理。需要证明：

- 条件确实来自问题经济结构，而非人为指定最优集合；
- 聚合行不是原模型已经隐含的冗余约束；
- 集合级校准如何在多重最优下保留合法近优见证；
- 排除组合数如何转化为可解释的松弛改善、证明成本或明确受限的搜索收益。

**“可选组合减少指数倍”不等于“B&B 时间改善指数倍”。**这一红线必须保留。

如果这些结构结论与 Path 2A 的同服务比较能够相互支持，OR 路线才有新的立足点。如果不能，Path 2B 应定位为范围更窄的计算方法、部署成本与负面机制诊断研究。继续换目标期刊不会自动解决贡献问题，但可以使论文的问题范围与证据强度匹配。

现有 Phase 1B 应完整保留为预注册失败与方法边界章节；它不能被新实验覆盖，也不应因主假设失败而被丢弃。

YAML

`round8_verdict: pass_with_reporting_fixes

audited_commit: "859d95741ba750b1f643cd210c90c71b996e4c3b"

phase1b_execution_and_ledger_verified: true
verification_scope:
  - frozen_execution_and_statistical_source
  - committed_confirmation_summary
  - committed_diagnostics
  - committed_settled_ledger
  - independently_recomputed_primary_tests_and_finite_breakeven_counts

raw_11520_arm_records_independently_reaudited: false

round7_p2_precision_closed: true
round7_p2_scope: current_cohort_cost_reconciliation

campaign_core_hours: 111.35977146
budget_cap_core_hours: 130.0
remaining_core_hours: 18.64022854

h1_h2_h3_honestly_not_rejected: true
dynamic_superiority_confirmed: false
phase1b_rerun_required: false

reporting_fixes_required:
  - correct_benchmark_dimensions_to_24_48_32
  - export_direct_YA_vs_NN_paired_sufficient_statistics
  - export_exact_YA_gap_le_1pct_counts_and_maxima
  - export_eight_archive_calibration_and_model_isolation_diagnostics

recommended_strategic_path: Path_2A_bounded_independent_same_risk_mechanism_study
or_referee_kill_risk_of_path1: high

required_path2a_controls:
  - strong_NearestContext_full_domain_baseline
  - same_risk_full_domain_statistical_stopping
  - YA_cold_start
  - single_solve_NearestContext_to_YA
  - coordinate_Y_geometry_ablation

restore_dynamic_or_neural_superiority_claims: false
select_confirmation_instances_by_NN_failure: false
repeat_difficulty_search_until_success: false

fallback_if_path2a_fails: Path_2B_narrower_computational_and_methodological_positioning

next_action: >
  Complete the four zero-recompute reporting corrections.
  Then preregister one bounded development gate and one independent
  Path 2A confirmation protocol, including matched statistical risk,
  calibration isolation, full offline costs, and explicit stop rules.`
