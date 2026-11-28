# 审查裁决：G0 尚不能正式签字；可以先启动原始 HiGHS 难度标定，九臂诊断须完成下列修补

**对固定提交 207204934274c33734d3e78a5a854b2da1c7ea74，我的裁决是：现有实现已打通主要工程链条，但“G0 契约全部关闭”这一结论不成立。源码中仍有可复现的证书授权、坐标对应、抽样分布和成本核算错误。**

具体放行范围如下：

| 工作 | 裁决 |
| --- | --- |
| 保留现有 12 设施 MILP、LP recourse、`setSolution` 接口与失败处理的有效证据 | **接受** |
| 原始完整域 HiGHS 的原生难度 pilot，不依赖学习剪枝及闭环成本账本 | **现在可以启动** |
| 将 G0 标记为“全部契约通过、缺陷清零” | **不接受** |
| 正式派发用于比较方法的 Phase 1A 九臂矩阵 | **完成下述有限修补后放行** |
| 因本轮发现而削掉三版石笋、四档 $M_{\mathrm{src}}$，或提前放弃 Track B/C | **没有依据** |

第三项问题的结论则相当明确：**“incumbent 池筛见证”与“短时分数 MIP＋合法 incumbent 保底”都可以保持集合保留保证；甚至不要求不同校准任务采用相同的见证计算预算。真正需要可交换的是冻结评分规则下的理想任务级集合分数，而不是计算得到的保守上界本身。** 这一点可以显著降低你们的离线成本，下面给出完整证明与实施纪律。

## 本次复核的证据范围

本次固定在[指定提交](https://github.com/erzhu419/KG_op/commit/207204934274c33734d3e78a5a854b2da1c7ea74)，核对了提交差异、现行源码、两个测试文件、六份规划文档、workflow 审计记录及 profiling 数据。提交新增的 49 个文件均位于 Bidirectional_Meta_Pruner/，没有修改 Paper 1。附件 JSON 与提交中的 JSON **字节一致**，SHA-256 为：

纯文本

`74d3864d5b386d62a433419f2dc89f2a43cdd46ee09abbd35d7144541c96c590`

我执行了语法检查及若干不需要求解器的确定性反例。**本审查环境没有 highspy、PyTorch 和 pytest，因此没有独立复跑你们报告的 29/29 测试，也没有重新测量 HiGHS 时间。** 以下严格区分源码证明、原始数据重算、确定性反例和建议参数。

---

# 一、G0 门禁：哪些已经成立，哪些仍须修补

## 1.1 已经成立的部分应保留

以下不是仅靠文档承诺，源码中已经存在相应实现：

- **共形校准的核心秩规则正确。** 小样本不足时返回 $+\infty$，未知见证不被删除；PAC 二项尾方向及 $n=59$ 门槛也正确。
- **混合联合分数正确地作用于同一个候选。** 二元、连续部分取单一联合最大值，多模式几何采用同一模式内的联合分数，再对模式取最小值。
- **正常默认见证路径方向正确。** 使用原问题有效下界构造近优内集，只提取分数 MIP 的 primal 候选，重新核验可行性和原目标值；没有把分数 MIP 的 dual bound 偷换成校准分数。
- **原 incumbent 的外部保底已经实现。** 它既被用于初始化见证 MIP，又被单独加入最终待核验候选列表；求解器是否接纳该 start，并不决定这条外部保底是否存在。
- **setSolution 验收确实比检查 API 返回值严格。** 实现同时核验原候选残差、HiGHS 对输入解的可行性判断及 MIP-start 日志。
- **三版生成器都是真实现。** L1 有回归与残差结构，L2-Analytic 有 GMM 拟合和条件 Gaussian 计算，L2-Neural 有 CFM 训练及 ODE 积分。它们不是接口占位符。上述实现见[校准模块](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalactite/calibration.py)、[Track A 实现](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py)及[生成器目录](https://github.com/erzhu419/KG_op/tree/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalagmite)。

这些成果足以支持继续开发。阻止正式签字的是以下具体路径。

## 1.2 必须修补的源码契约

### A. 证书必须绑定具体任务和具体集合；当前两处没有做到

#### A1. 见证入口没有核对下界属于当前实例

[find_epsilon_opt_witness](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L1244) 拒绝了 is_restricted_domain=True，但没有检查：

Python

```
truth_record.instance_hash == instance.instance_hash
truth_record.scenario_hash == instance.scenario_hash
```

这会直接破坏 P0-1。使用错误任务的过大下界后，独立 LP 复核最多证明

$$
x\in F_{\mathrm{current}},
\qquad
J_{\mathrm{current}}(x)\le L_{\mathrm{foreign}}+\varepsilon,
$$

不能证明当前任务的近优性。

最小逻辑例是：当前任务最优值为 $0$，某个合法候选目标值为 $10$，错误传入其他任务的 $L=100$，并设 $\varepsilon=0$。候选能够通过现有质量比较，却显然不是当前任务的零近优解。

**必须修改：**入口先核对两个哈希；不匹配直接报错。见证回执记录原问题下界来源、评分模型哈希和候选核验回执。补两个负例即可：错误实例、相同网络但错误场景。

#### A2. VerificationScope 的枚举大小不能代表集合包含关系

[VerificationResult.authorizes_hard_exclusion](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/core/interfaces.py#L245) 当前采用：

Python

```
FULL_POINT: 1
BINARY_CONFIGURATION: 2
REGION: 3
```

并按大小授权排除。这个数学关系是错的。

我执行了以下确定性反例：

$$
X=\{0,1\}\times[0,1],\qquad
F=\{(y,z):z\ge 0.5\}.
$$

正确证据只能证明

$$
D=\{(0,z):z\le0.25\}
$$

不可行。当前接口却允许用该 REGION 证据排除整个 $y=0$ 构型，随后把**真实可行点 $(0,1)$** 判为已排除。调用链位于 [MonotoneRegionTracker.try_add_hard_exclusion](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalactite/monotone_relaxation.py#L296)。

正确授权条件是：

$$
D_{\mathrm{requested}}\subseteq D_{\mathrm{certified}},
$$

并且两者属于同一任务。**同 scope 也必须匹配证据主体。**

现阶段最小修法：绑定任务与 subject；只支持有明确主体匹配的点证书和二元构型证书。未实现区域包含核验前，禁止 REGION 自动扩大授权。

### B. 多面体“单调外扩”检查能够接受实际缩域

[is_superset_domain](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalactite/monotone_relaxation.py#L139) 用 np.allclose 判断两个法向量矩阵相同，然后仅比较右端项。

已复现：

$$
X=[0,10^4]^2,
$$

$$
R_0=\{x:x_1+x_2\le10^4\},
$$

$$
R_1=\{x:(1+5\times10^{-10})x_1+
(1-5\times10^{-10})x_2\le10^4\}.
$$

程序认为 $R_1\supseteq R_0$，并允许外扩；但

$$
(10^4,0)\in R_0,\qquad (10^4,0)\notin R_1,
$$

新约束违反量约为 $5\times10^{-6}$，大于默认检查容差。

**最小修法：冻结 $A$，只允许放宽 $b$ 和变量 bounds。** 不用系数近似相等替代集合包含。确需修改法向量时，应核验

$$
\sup_{x\in R_{\mathrm{old}}}a_{\mathrm{new},j}^{\top}x
\le b_{\mathrm{new},j},
$$

或使用有效的保守误差补偿。

默认 box 路径不触发这个问题；可以暂时禁用变法向量路径，而不必先完成一般多面体包含求解器。

### C. 实际 Track A codec 与 L1 几何统计量发生坐标错位

这是已经进入本次 profiling 的问题。

[L1ParametricLaw.fit](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalagmite/l1_parametric_law.py#L523) 一旦收到自定义 encode_fn，就关闭 _equivariant_item_mode。但 [predict_marginal_stats](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalagmite/l1_parametric_law.py#L664) 只有在 item mode 下才逆置换坐标；custom-codec 路径直接把 canonical latent 当作 native 顺序。

两设施确定性复现：

| 对象 | 数值 |
| --- | --- |
| native 解 | $[1,0,8,4]$ |
| 连续上界 | $[10,20]$ |
| canonical 编码 | $[-2.9444,2.9444,0.2,0.8]$ |
| 正确解码预测中心 | 约 $[1,0,8,4]$ |
| 当前输出的二元位置概率 | $[0.05,0.95]$，顺序反了 |
| 当前输出的连续中心 | $[2,16]$，应为 $[8,4]$ |

本次 [profiling 的 score_spec](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/experiments/phase0_tracka_profiling.py#L325) 正是由这些统计量构造，E2E 测试也用它们生成 cut。

**影响判断必须准确：**如果校准分数和最终 cut 一致使用同一个错位规则，共形覆盖不因此自动失效；但等变性、几何质量、变量固定和见证成本的解释都会受影响。当前见证耗时不是“修正后预测中心”的成本估计。

**必须修改：**为 codec 提供明确的 native statistics 转换接口；对当前 canonical codec，逆置换位置参数、尺度，再使用对应 native bounds。任意自定义 codec 不支持统计量转换时，应拒绝该调用。增加“设施置换下 stats、score、cut membership 一起等变”的测试。

### D. Neural 在线适配使抽样律依赖 batch size，随后仍标成精确条件采样

[L2NeuralCFM._integrate_ode](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalagmite/l2_neural_cfm.py#L293) 用**当前生成批次均值**做在线适配。其实际变换为

$$
Z_i'=sZ_i+(1-\lambda-s)\bar Z_k+\lambda\mu.
$$

若底层 $Z_i$ 独立且方差为 $1$，则

$$
\operatorname{Var}(Z_i')
=
s^2+\frac{(1-\lambda)^2-s^2}{k}.
$$

例如 $\lambda=0.2,\ s^2=0.8$：

$$
\operatorname{Var}(Z_i'\mid k=1)=0.64,
\qquad
\operatorname{Var}(Z_i'\mid k=64)=0.7975.
$$

实际 loop 请求 sample(n=1)；base 路径生成一条，非全域 rejection 路径通常先生成 64 条。因此，**同一冻结在线状态下，两条路径连边际提议分布都不相同**，批内还产生了依赖，不能引用同一个 IID $Q$ 的普通拒绝采样结论。共享路由见 [apply_sampling_mode](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalagmite/l1_parametric_law.py#L161)。

最小修法是在更新状态时固定参考中心，采样时逐样本变换：

$$
Z_i'=s(Z_i-m_{\mathrm{ref}})+m_{\mathrm{adapted}},
$$

两个中心都不能由当前 batch 估计。然后测试**在线更新之后**的 singleton/batch 一致性及 rejection 路径。

本次 12 设施 profiling 没有“更新后再采样”，因此这条错误没有直接污染其现有生成记录。

### E. 成本账本有真实重复计费，也有漏计；二者不能抵消

涉及：

- [BudgetGuard.draw_learning_candidate](https://github.com/erzhu419/KG_op/blob/207204934c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/rendezvous/budget_guard.py)：外层已经计入 local draw 时间；
- [BidirectionalLoop.run](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/rendezvous/bidirectional_loop.py#L274)：又加入内部 generation cost；
- [record_evaluation](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/rendezvous/budget_guard.py#L454)：先增加一次 oracle，再累加已带一次 oracle 的 Track A verification ledger；
- loop 结束时，把整轮 elapsed 再加到已包含子调用 wall 的账本。

我用可控时钟注入“生成 2 秒＋验证 3 秒”，实际得到：

| 指标 | 应记录 | 当前记录 |
| --- | --- | --- |
| 生成时间 | 2 | **4** |
| 整轮 wall | 5 | **8** |
| verifier 调用 | 1 | **2** |

另一个方向，L1 在进入计时 router 前计算条件均值，L2A 在进入 router 前计算条件 GMM；这些费用没有进入其 SampleResult.wall_sec。Neural 的相应计算在计时范围内，造成模型间计时边界不一致。

还应修改 [_solve_milp_core](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L922)：默认 auto_compare_cold=True 可能额外执行一次冷求解，而返回的主计时从其后开始。当前 profiling 提供了 cold record，因此未触发该隐藏费用；Phase 1 的普通 warm API 调用却可能触发。

**必须统一为：**

1. 顶层 wall 在入口和出口测一次；
2. 可加总的分项使用互斥时间；
3. 包含子阶段的父计时明确标为 inclusive，不参与重复求和；
4. oracle 计数只有一个负责层；
5. 完整 sample 公共接口统一计时；
6. 自动 cold comparison 默认关闭，诊断时显式启用并收费。

### F. 两个“定理适用”布尔值过度承诺

- [low_rank_manifold_theorem_applicable](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalagmite/l2_neural_cfm.py#L147) 仅检查 space_mode=="latent_r"。它甚至在拟合前返回真，也不检查固定离散模式、rounding、紧致潜域或解码器正则性。当前 [Track A 测试](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/tests/test_tracka_highspy.py#L351) 反而断言这个过宽标签为真。
- [check_global_reachability](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/rendezvous/budget_guard.py#L303) 只要有任意 kernel 或 repair，就返回 nu_positive=True。但可行对角线上的常值 repair $(0,0)$ 无法到达 $(1,1)$ 附近的好解集。

最小修正是把“实现特征”与“理论前提”分开：

纯文本

`uses_latent_flow
feasible_kernel_supplied`

可以如实记录；真正的

纯文本

`covering_assumptions_satisfied
nu_good_set_positive`

需要明确的 adapter 契约和依据，没有依据就记 unknown/not_applicable。

### G. 正容差不能偷偷扩大质量集合

[audit_witness_set_score](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalactite/calibration.py#L310) 默认 tol=0 正确，但允许调用者传正 tol，并仍按原 $\varepsilon_{\mathrm{opt}}$ 返回“合法上界”。

反例：

$$
J(x)=x,\quad x\in[0,1],\quad L=0,\quad \varepsilon=0,\quad S(x)=1-x.
$$

真集合最小分数为 $1$。传入 $x=0.1,\ \mathrm{tol}=0.1$，程序返回 $\bar S=0.9$，从而违反 $\bar S\ge S^\star$。

**严格模式应拒绝正 slack；或者显式改变并报告质量对象**
$\varepsilon_{\mathrm{eff}}=\varepsilon+\mathrm{tol}$。同时拒绝 NaN 等非法参数。现有正常 tol=0 调用不因此被否定。

## 1.3 机制估计必须修：完整扫描最后一个 batch 仍有停止偏差

[apply_cut_sampling_strategy](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalactite/explicit_cuts.py#L1099) 的注释声称，扫描完整最后一批就消除了接受率停止偏差。这个结论不成立。

令请求接受数 $n=1$、batch size $16$、最多 $100$ 批、真实接受概率 $\rho=0.01$。程序中“接受总数／生成总数”的期望为

$$
\mathbb E[\widehat\rho]
=
\rho\sum_{j=1}^{100}
\frac{(1-\rho)^{16(j-1)}}{j}
=
0.02239554.
$$

真实值是 $0.01$。

这不破坏冻结 IID 提议下返回接受点的条件分布；它破坏的是把该运行比例当作无偏 $\rho$ 估计。截断后仅在成功运行上报告 Haldane 估计，也不能无条件称为 unbiased。

**建议直接采用固定样本数的独立机制诊断：**

$$
\widehat\rho
=
\frac1N\sum_{\ell=1}^{N}\mathbf1\{X_\ell\in R\},
\qquad X_\ell\stackrel{\mathrm{iid}}{\sim}Q.
$$

Phase 1A 可先取 $N=256$；在需要更精细机制估计的少数配置上取 $N=1024$。$\kappa$ 需要质量核验，不能因为估计 $\rho$ 便宜，就对全部配置无上限扩展昂贵验证。

此外，当前拒绝路由会丢弃多余接受样本。应按**实际生成费用／实际返回候选数**计算 $c_R$。只有在同一冻结模型和区域下复用剩余样本、或充分摊销时，才适合用 $c_G/\rho$ 近似实现成本。

## 1.4 可选分支的三个小修补

它们可以通过明确前置条件或暂时禁用相应路径关闭，不需要扩成新研究任务：

| 文件与问题 | 最小处理 |
| --- | --- |
| explicit_cuts.py：连续箱越界触发 full-domain fallback，却仍保留二元固定 | 统一恢复全部变量域，或直接返回 FullDomainCut |
| explicit_cuts.py：projection wrapper 吞掉 max_iter/failed，repair 后也不检查是否进入区域 | 保留失败状态、残差、重试及 fallback 记录；不计为成功入域 |
| track_a_2sp_cflp.py::repair_candidate：距离从 raw 起算，目标损失界却从 clipped input 起算 | 限定输入已在 box 内并断言，或把 clipping 损失纳入界，或显式标明参考点 |

这些路径见[几何实现](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/stalactite/explicit_cuts.py)和[repair 实现](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L375)。

## 1.5 Profiling 的正确解读与文档修订

重算[原始 JSON](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/experiments/phase0_tracka_12fac_profile.json)得到：

| 指标 | $S=8$ | $S=32$ |
| --- | --- | --- |
| 冷 MILP 均值 | 0.7507 s | 2.1515 s |
| 冷 MILP 范围 | **0.3581–1.4003 s** | **2.0390–2.3564 s** |
| B&B 节点 | 1、1、7 | 9、13、15 |
| 固定首阶段 LP 核验均值 | 0.00626 s | 0.02061 s |
| 见证流程均值 | 0.7101 s | 4.9047 s |
| 见证均值／冷求解均值 | 0.946× | **2.280×** |

需要纠正五点。

**第一，六次有效 warm-start 全部来自同一目标的 cold incumbent。** [profiling 源码](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/experiments/phase0_tracka_profiling.py#L355) 已明确写出。因此这是 oracle-start 接口测试，不能归因于 L1/L2。两次变慢实际为 **0.804×、0.876×**；最高加速 **1.456×** 的实例节点仍为 $15\to15$；节点 $9\to7$ 那例的加速为 **1.087×**。

**第二，现有见证并不是“必须完整求到最优”。** 源码已经设置 **10 秒 score-MIP cap**，另有 incumbent fallback。最大流程时间 **10.1335 秒** 包含建模、start 准备及独立核验，不意味着 solver 超过了自己的 10 秒上限。`verified` 只表示找到合法见证，不表示 score-optimal。

**第三，三生成器的九条流水线记录均为 $S=8$、每批四候选。** 按现有计时除以四，生成＋投影＋repair 的平均每候选费用约为 L1 **0.174 ms**、L2A **0.186 ms**、L2N **0.954 ms**；但 L1/L2A 的计时边界仍须按上文修正。这些值不是独立 sample(n=1) 的延迟。

**第四，源码能解释 92/648，但它们不是全部底层求解次数。**

$$
648
=
120_{\text{显式核验}}
+240_{\text{见证后验核验}}
+288_{\text{生成候选核验}}.
$$

warm-start 准备还执行了额外场景 LP。其时间包含在父流程 wall 中，但不在上述 verification-specific 计数里。应分开报告 candidate verification、MILP solve、场景 LP solve 和 warm-start preparation。

**第五，只有三个基础网络，每个配对运行 $S=8,32$。** 不能把它们当六个独立校准任务。

文档还应同步改正：

- README 的“保护整个近优集合”改成“**至少保留一个预定质量的近优解**”。
- 区分真正的集合最小分数与任意见证上界：前者不依赖任意最优标签选择，后者可以随找到哪个见证而变化。
- Theorem 1′ 补充最小值可达和可测条件；针对本 Track A，可用紧致首阶段域、闭近优集及适当连续性满足。
- 将“29/29 通过”解释为已有用例通过，删除“因此覆盖全部契约”的推论。
- handoff 表格直接从 JSON 生成，避免旧范围和极值残留。

**正式关闭 G0 不需要更多大实验。需要的是上述反例被正确拒绝或正确处理，以及修正后的少量真实调用链回归。**

---

# 二、Track A Phase 1A：如何提高原生难度，同时控制集群费用

## 2.1 先修正两个难度设计认知

### 当前 high_demand 不是独立的容量压力偏移

[generate_track_a_instance](https://github.com/erzhu419/KG_op/blob/207204934274c33734d3e78a5a854b2da1c7ea74/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L120) 先放大需求，再依据放大后的需求同比例生成容量。因此 balanced/high_demand/low_demand 的容量／需求比几乎不变。

**真正的 demand-stress slice 应先冻结网络和容量，再放大需求：**

$$
d_{js}^{\mathrm{OOD}}=1.25\,d_{js}^{\mathrm{ID}},
\qquad K_i,\bar e_i,F_i,G_i,c_{ij}\ \text{保持冻结}.
$$

这才是在检验供需压力偏移。

### 增加场景数主要增大 LP，不必然增加组合难度

推荐首档仍是：

$$
I=24,\qquad J=48,\qquad S=32.
$$

但应准确报告：

- 24 个二元开厂变量；
- 24 个连续扩容变量；
- extensive form 总列数 **38,448**；
- 总行数 **2,328**。

生成器面对的是 48 维首阶段决策。几万维 extensive form 不能被描述成几万维离散搜索。

若合理经济参数下 24 设施仍普遍容易，下一步优先比较 **36/48 设施、保持 $S=32$**，而不是直接把场景扩成 128/512。

## 2.2 建议的首轮原生 pilot：8 个族级参数单元 × 6 个独立实例

以下是**可执行起点，不是对难度的预言**：

| 参数 | 建议 |
| --- | --- |
| 设施／客户／场景 | $24/48/32$ |
| 区域结构 | 6 个区域，每区 8 客户、4 设施 |
| 设施结构 | 每区两个近替代设施对 |
| 总基容量比 | $\gamma\in\{1.15,1.35\}$ |
| 最大扩容 | $\bar e_i=0.20K_i$ |
| 固定费用乘数 | $\lambda_F\in\{1,2.5\}$ |
| 成对扰动强度 | $\xi\in\{0.03,0.12\}$ |
| 运输成本 | 保留现有 $12+42\times\mathrm{distance}\times\mathrm{congestion}$ 结构 |
| 未满足需求罚金 | 首轮保留 160 |
| 每单元实例数 | 6 |
| cold solver cap | 60 s |

这里

$$
\gamma
=
\frac{\sum_i K_i}
{\sum_s p_s\sum_jd_{js}}
$$

应按**最终有限场景需求**精确归一化。当前代码中的 1.55 不是实际实现的 $\gamma$。

成对扰动也必须定义清楚：先生成一对设施的共同区域位置及容量原型，再对位置、容量和费用作小幅、非完全一致的扰动。位置扰动以区域半径为尺度，容量与费用使用相对扰动。避免完全重复设施，也避免人为构造一个在所有客户、所有费用维度都被另一设施支配的选项。

三个二水平因素形成 $2^3=8$ 个单元。**紧容量可能使“几乎全开”成为明显解，从而更容易。** 因而不能把“紧”直接当作“难”。

## 2.3 Pilot 按求解结构选择族，不按新算法胜负挑任务

首轮主要运行完整域 cold HiGHS，记录：

$$
T_{\mathrm{first\ incumbent}},\quad
T_{2\%},\quad T_{1\%},\quad T_{\mathrm{gap}\le10^{-4}},
$$

以及 root bound、gap–time 曲线、节点数、LP 迭代量、峰值 RSS、开厂比例、扩容利用率和未满足需求量。

可将以下作为预算友好的**族选择目标**：

- cold 求解时间中位数约 **5–30 秒**；
- 六例中大多数能在 60 秒内达到设定数值 gap；
- 获得 2% 近优解本身仍需要可测的搜索时间；
- 不普遍退化为全开、全关或单一明显支配模式。

**50–500 个节点只能作为辅助诊断，不能作为单实例准入条件。** 一个昂贵根节点与大量廉价节点对应不同瓶颈。MIPLIB 的官方选择原则也同时考虑合理难度、可解性、数值稳定和结构／性能多样性。[miplib.zib.de](https://miplib.zib.de/Selection_Methodology.html?utm_source=chatgpt.com)

还必须区分：

> 如果优质 incumbent 在 0.1 秒就找到，而剩余 20 秒都用于证明最优性，生成器的任务与全局证书加速的任务不同。

受限域求解返回一个好 primal，可以用于原问题上界；其 restricted dual 仍不能作为原问题下界。主表应分别报告**同质量到达时间**与**同原问题证书级别时间**。

完成 pilot 后冻结整个任务生成分布，再独立生成 train、cal 和开发目标。不得按难度、见证成功与否或方法表现删换校准任务。

## 2.4 当前模型有完全补救；应明确其科学作用

现有未满足需求变量允许付罚金补救。因此，首阶段只要满足二元、bounds 和

$$
0\le e_i\le\bar e_i y_i,
$$

recourse 基本总是可行。这个模型适合检验：

- 近优集合保留；
- 二元变量固定；
- 好解质量；
- 受限搜索与 warm-start 的计算互补。

它对“发现未知复杂可行域”的说服力有限。

可以在后续单列有限外包侧栏，例如

$$
\sum_j u_{js}\le0.10\sum_jd_{js},
$$

必要时加入预先定义的区域服务弧，使 recourse 可行性不只依赖总容量。**首轮难度 pilot 不必同时引入这些结构。** 先确认当前主模型是否存在可利用的质量搜索难度。

## 2.5 完整域＋同生成器 warm-start 应提前进入 Phase 1A

文档把这个控制放在 Phase 1B；对 Track A，我建议提前做一个小规模版本：

$$
\text{完整域 HiGHS＋同一生成器、同一 repair、同一候选筛选成本}.
$$

否则无法区分：

- 收益来自较好的初始 incumbent；
- 收益来自统计区域；
- 收益来自二者交互。

保留九个核心臂，同时在 $M_{\mathrm{src}}\in\{20,120\}$ 的 ID 开发目标上，加入三种生成器对应的 full-domain warm 对照即可。无需立即展开完整确认析因。

所有在线时间必须从公共入口开始，包含特征处理、候选生成、repair、start 准备、模型构造和核验。HiGHS 提供 threads、`time_limit`、`random_seed` 及 MIP gap 等选项，但 solver time limit 本身不等于整个算法的总预算。[HiGHS Documentation](https://ergo-code.github.io/HiGHS/dev/options/definitions/?utm_source=chatgpt.com)

## 2.6 一份可封顶的 Track A 预算

修补完成后，可采用：

- 2 个独立外层源档案；
- 每档案最多 120 个源任务；
- 四档 $M_{\mathrm{src}}$；
- 16 个目标／slice，3 个预设 slice，共 48 个开发目标；
- 9 核心臂；
- 在线总预算 120 秒。

| 工作包 | 预算上限 |
| --- | --- |
| 48 个难度 pilot，60 s／例及少量诊断 | 约 1–2 core-hours |
| 源标签：$2\times120\times120$ s | 8 core-hours |
| 目标参考：$48\times600$ s | 8 core-hours |
| 三模型拟合：$2\times4\times3\times300$ s | 2 core-hours |
| 见证及敏感性诊断总额度 | ≤5 core-hours |
| 九臂主矩阵：$2\times4\times9\times48\times120$ s | 115.2 core-hours |
| 两档 $M$、16 个 ID 目标的三种 full-domain warm 对照 | 6.4 core-hours |

**Track A 总封顶建议 180 core-hours，包含余量。** 对不依赖档案或 $M$ 的 baseline 去重。这个额度不包括 Track B/C，也不改变它们按计划开展的要求。

集群先以每节点 16 个单线程 worker 开始，测实际 RSS 后再增加并发：

$$
w_{\mathrm{node}}
\le
\min\left\{
w_{\mathrm{free\ physical\ cores}},
\left\lfloor
\frac{0.7\,\mathrm{RAM}_{\mathrm{node}}}
{\mathrm{RSS}_{\mathrm{high}}}
\right\rfloor
\right\}.
$$

继续使用 scheduleurm、`node001–node006`、`vram=0`，worker 内不再并行展开场景。现有 WSL 时间不宜直接换算为集群吞吐承诺。

---

# 三、离线集合见证成本治理：精确保证、合法适应性与建议参数

## 3.1 两种见证方案的共同法律基础

对任务 $i$，设原问题有效上下界为

$$
L_i\le v_i^\star\le U_i.
$$

定义

$$
X_\varepsilon(C_i)
=
\{x\in F_i:J_i(x)\le v_i^\star+\varepsilon_i\},
$$

$$
K_i(\varepsilon_i)
=
\{x\in F_i:J_i(x)\le L_i+\varepsilon_i\}
\subseteq X_\varepsilon(C_i).
$$

对冻结评分函数 $S$，定义理想分数

$$
s_i^\star
=
\min_{x\in X_\varepsilon(C_i)}S(C_i,x).
$$

任何经过核验的 $x_i\in K_i$ 都产生合法上界

$$
\bar s_i=S(C_i,x_i)\ge s_i^\star.
$$

因此，**不需要把分数 MIP 求到最优**。需要的是任务对应正确、下界有效、候选合法、原目标达标、评分重新计算正确。

### 方案 P：原 MILP incumbent 池

令

$$
\mathcal W_i
=
\left\{
x\in\mathrm{Pool}_i:
x\text{ 经核验可行},
\ J_i(x)\le L_i+\varepsilon_i
\right\}.
$$

取

$$
\bar s_i^{P}
=
\begin{cases}
\min_{x\in\mathcal W_i}S(C_i,x),&\mathcal W_i\ne\varnothing,\\
+\infty,&\mathcal W_i=\varnothing.
\end{cases}
$$

### 方案 H：短时分数 MIP＋外部保底

令短时求解得到的合法候选分数为 $\bar s_i^{\mathrm{short}}$，无合法候选则为 $+\infty$。定义

$$
\bar s_i^{H}
=
\min\{\bar s_i^{P},\bar s_i^{\mathrm{short}}\}.
$$

于是逐任务都有

$$
s_i^\star
\le
\bar s_i^{H}
\le
\bar s_i^{P}.
$$

**原 incumbent 不是自动合格保底。** 必须满足

$$
U_i\le L_i+\varepsilon_i,
$$

并通过与当前任务对应的可行性核验。

## 3.2 最关键的修正：代理分数不必可交换

建议直接替换 02_problem_formulation_and_theory.md 中集合见证模式的假设表述。

> 条件于独立训练信息，冻结可测评分函数 $S(C,x)$、目标质量集 $X_\varepsilon(C)$ 和嵌套区域 $R_q(C)=\{x:S(C,x)\le q\}$。假设理想最小分数可测且最小值可达，并且校准任务与未来任务产生的理想分数 $s^\star(C)$ 可交换。对固定的 $n$ 个校准任务，任何计算程序只要逐项返回 $\bar s_i\ge s_i^\star$，包括 $+\infty$，即可使用这些上界构造保守共形阈值。上界计算程序可以不一致，也可以依赖全部校准计算结果。

证明很短。

取

$$
k=\left\lceil(n+1)(1-\delta_{\mathrm{cut}})\right\rceil.
$$

由于次序统计量对每个坐标单调，

$$
\hat q=\bar s_{(k)}
\ge
q^\star=s^\star_{(k)}.
$$

所以对每个目标任务，

$$
R_{\hat q}(C)\supseteq R_{q^\star}(C).
$$

理想分数的共形秩保证给出

$$
\Pr\{s^\star(C_{\mathrm{new}})\le q^\star\}
\ge1-\delta_{\mathrm{cut}},
$$

从而

$$
\boxed{
\Pr\left\{
R_{\hat q}(C_{\mathrm{new}})
\cap X_\varepsilon(C_{\mathrm{new}})
\ne\varnothing
\right\}
\ge1-\delta_{\mathrm{cut}}.
}
$$

当 $k=n+1$ 时按约定取 $+\infty$。

**因此，目标任务不需要再运行同款见证 MIP；不同校准任务也不需要使用同一个时间上限。** 现文档要求代理 $\bar s_i$ 连同目标代理一起可交换，是一种足够但过强的条件。

这项放宽针对**集合上界模式**。若改成对某个参考算法输出点做点标签覆盖，仍须满足该标签生成规则相应的交换性要求。

### PAC 版本同样成立

若理想分数条件 IID，选择

$$
\Pr\{\operatorname{Bin}(n,1-\delta_{\mathrm{cut}})\ge k\}
\le\beta_{\mathrm{cal}},
$$

理想阈值获得 PAC 容忍保证。由于实际区域逐路径包含理想区域，保守上界阈值继承同一保证。

这个证明没有为小 $M$ 的 EB 规则自动建立无分布保证。**EB 仍须保持 model_based 标签，其模型假设和经验表现另行审计。**

## 3.3 哪些数据依赖合法，哪些会破坏保证

### 以下操作可以合法进行

前提始终是：同一个冻结 $S$、同一个质量集、同一批固定校准任务、逐项上界合法。

| 操作 | 为什么合法 |
| --- | --- |
| 所有任务固定 2 秒 score-MIP cap | 每个输出仍是合法上界 |
| 按任务采用 $\tau_i=\min(5,\max(0.5,0.25t_i^{\mathrm{cold}}))$ | 上界支配不要求预算一致 |
| 查看全部校准上界后，把预算集中到影响分位数的任务 | 每个被改进的分数仍不低于同一个 $s_i^\star$ |
| 对 pool、短 MIP、较长 MIP 的合法见证取最小分数 | 最小值仍是理想分数上界 |
| 在几个见证预算方案中选最小的校准阈值 | 每个方案的阈值均不小于同一个理想阈值 |
| 预算耗尽后停止细化；未成功任务保留 $+\infty$ | 没有减少校准样本，也没有制造偏小分数 |

这里的合法性来自**逐路径集合包含**，不是来自“见证算法看起来差不多”。

### 以下操作仍然不合法，或需要新的校准证明

- 用校准结果重新拟合 $S$ 的中心、尺度、模式数、潜秩或 $a_b,a_c$，再沿用原保证。
- 在不同评分模型或几何族中挑最窄区域，却继续使用单规则的 $\delta_{\mathrm{cut}}$。
- 为难任务临时增大 $\varepsilon_i$，但论文仍报告原质量门槛。
- 删除 $+\infty$、超时或难任务，补 seed 凑齐“成功校准集”。
- 根据分数结果选择有利的校准子集，或自适应停止样本量 $n$ 后仍套固定 $n$ 秩公式。
- 使用 score-MIP dual lower bound、错误任务下界或 restricted-domain 下界。
- 从不同候选分别取最小二元分数和最小连续分数，再拼成一个不存在的“联合见证”。

**性能确认还需额外纪律：**即使某种见证方案的覆盖仍有效，也不能在独立确认目标上挑出最快策略后，把同一批目标继续当未触碰确认集。统计覆盖与实验选择偏差是两件事。

## 3.4 建议的 Phase 1A 见证配置

我建议默认比较如下两种，而不是把完整长时 score-MIP 当必需步骤。

| 项目 | Pool-only | Pool＋Short-MIP |
| --- | --- | --- |
| 原求解 incumbent 池 | 同一份 | 同一份 |
| 池上限 | 最后 32 个去重 improving incumbents，强制保留最终 incumbent | 相同 |
| 新增 score-MIP | 无 | **2.0 秒 solver cap／任务** |
| 质量、残差及 score 核验 | 完整 | 完整 |
| 未找到合格见证 | $+\infty$ | $+\infty$ |
| 最终选择 | 池内最低合法 score | 池与短 MIP 的最低合法 score |

在独立开发子集上增加 **0.5 秒、5 秒**两个敏感性档位。每个 60-task 校准批次、每个冻结 score model，可先设 **180 秒总见证治理预算**，包含池处理、建模、核验与 score solve；预算耗尽就保留已有上界。

HiGHS 官方支持 improving feasible solution callback，也支持普通 MIP solution callback，可以在原求解过程中保存候选，而不需要假定存在一个未经核验的高级 solution-pool API。锁定 1.16.0 后应记录实际 callback 设置返回值。[GitHub](https://github.com/ERGO-Code/HiGHS/blob/master/docs/src/callbacks.md?utm_source=chatgpt.com)

注意两个现实限制：

1. **改善原目标的 incumbent 池未必包含多种近优模式。** 最终 $K_i$ 内可能只有一两个候选；短分数 MIP 的价值正是寻找原目标相近、score 更小的替代见证。
2. “零新增 MIP 求解”仍有存储、评分和核验成本。如果保留了经核验的完整 recourse primal，其原目标值已经是固定首阶段最优 recourse 成本的上界，可以用于保守质量判定；若只保存首阶段向量且缺乏可复用证据，则需重新核验 LP。

### 优先改进真正影响阈值的任务

你们四档 $M$ 对应的严格校准结构是：

| $M_{\mathrm{src}}$ | $n_{\mathrm{cal}}$ | 95% marginal 的 $k$ | 有限阈值最多容忍的 $+\infty$ 数 |
| --- | --- | --- | --- |
| 8 | 4 | $n+1$ | 必然全域 |
| 20 | 10 | $n+1$ | 必然全域 |
| 50 | 25 | 25 | 0 |
| 120 | 60 | 58 | 2 |
| 120，95%–95% PAC | 60 | 60 | 0 |

因此：

- $M=8,20$ 的**严格共形分支**，昂贵精修 score 也无法改变全域阈值；该分支无需做这笔无效计算。
- $n=25$ 时，一个 $+\infty$ 就足以让阈值全域化。
- $n=60,k=58$ 时，两个 $+\infty$ 尚可被容忍，第三个就会阻断有限阈值。
- PAC $k=60$ 需要全部有限上界才能得到有限阈值。

这比给每个校准任务机械地花 0.5*cold_time 更有价值。完成上界支配证明后，你们可以合法地把预算分配给**阻断有限阈值或实际控制阈值的任务**。

不同 $M$ 可以复用同一原始 incumbent 池；**若评分模型改变，必须重新计算分数**，不能复用旧的 $\bar s_i$ 数值。

## 3.5 把当前“2%”质量定义写准确

当前 profiling 使用

$$
\varepsilon_i=0.02U_i,
\qquad
J_i(x)\le L_i+0.02U_i.
$$

这是一种合法的、依赖参考上界的绝对容差定义，但不应直接写成“相对真实最优值严格 2%”。

对于当前正成本 CFLP，更清楚的相对质量定义是

$$
X_r(C)=\{x:J(x)\le(1+r)v^\star(C)\}.
$$

采用内集

$$
K_r(C)=\{x:J(x)\le(1+r)L(C)\}
\subseteq X_r(C).
$$

建议主档 $r=0.02$，敏感性档 $r=0.01,0.005$。此时原 incumbent 能保底的条件为

$$
U_i\le(1+r)L_i.
$$

若坚持绝对容差，也可以在接触校准集前冻结一个公开尺度 $a(C)$，定义

$$
\varepsilon(C)=r\,a(C).
$$

关键是质量对象预先明确，数值安全余量进入保守核验，不悄悄扩大宣称的质量集合。

## 3.6 判断额外见证计算是否值得，必须看阈值与在线回报

每个任务至少记录：

纯文本

`instance_hash, scenario_hash, score_model_hash
full_lower_bound, declared_quality_rule
pool_size, eligible_pool_size
fallback_score, pool_score, short_mip_score, final_score
score_mip_status, requested_cap, solve_sec
preparation_sec, verification_sec
witness_hash, verification_receipt`

主要比较量应包括：

$$
\Delta s_i=\bar s_i^{P}-\bar s_i^{H},
\qquad
\Delta q=\hat q_P-\hat q_H,
$$

以及有限阈值比例、变量固定率、在线同质量耗时和失败率。对 $\infty\to$有限的变化单独分类，不做无意义的无穷数相减。

额外见证计算的回本目标数可写为

$$
N_{\mathrm{BE}}^{W}
=
\frac{T_{\mathrm{off}}^{H}-T_{\mathrm{off}}^{P}}
{\overline T_{\mathrm{on}}^{P}-\overline T_{\mathrm{on}}^{H}},
$$

仅在分母为正时解释；否则记为不回本。

**Phase 1A 要回答的不是“能否把每个 score MIP 求得更精确”，而是“额外见证费用是否确实收紧了有用的区域，并节省了更多在线求解成本”。**

---

## 本轮建议的执行顺序

1. **立即开展独立的完整域 HiGHS 原生难度 pilot**，采用上述 48 实例上限；这部分不依赖存在问题的学习几何和闭环账本。
2. **关闭任务／证据绑定、单调包含、codec 坐标、Neural 在线抽样律和成本账本缺口。** 可选分支未修好时明确禁用。
3. **把理论适用标签与实际证据绑定，修正停止接受率的统计口径。**
4. **补充针对上述反例的少量确定性回归**，并在锁版 highspy 1.16.0 环境输出测试命令、退出码、commit/config hash。
5. **只重做受修补影响的 score、见证与计时微验证。** 已有效的 cold MILP、固定首阶段 LP 和 oracle-start 接口证据继续保留。
6. 随后正式放行 **有 180 core-hours 上限的 Track A Phase 1A 开发矩阵**，同步比较 pool-only 与 2 秒 hybrid 见证方案。

**你们已经具备继续做研究的工程基础；当前还缺的是让“代码实际执行的对象”与“文档声称保证的对象”逐项一致。完成这组有限修补，就可以进入诊断阶段，无须再扩大一轮理论愿望清单。**
