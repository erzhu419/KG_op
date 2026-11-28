# Round 2 源码复核裁决

**审查版本：`7d12f6ceea30fbd9448bd73580b8c638c1f682d7`，对比基线：`20720493`。**

先给三项裁决：

| 审查事项 | 裁决 |
| --- | --- |
| **G0 正式签字** | **暂不对当前提交签署无条件 PASS。** 上一轮主要问题已经实质修复，但新增见证缓存存在一个可复现的证据对象错配漏洞。修复该处并补确定性回归测试后，当前 Track A 默认路径可以结束 G0；无需重跑现有 48 实例。 |
| **Phase 1A 原生族锁定** | **选择 B：先做一次有明确预算上限的 18 实例配对扩容小扫。** 同时保留现有饱和族作为以离散开启决策为主的对照。不能把平均利用率落入 [0.30,0.75] 单独当成成功标准。 |
| **见证方案与早置对照臂** | **确认 Pool-only 与 Pool+2.0s Short-MIP 并列比较；确认提前加入三种生成器的 Full-Domain + Warm-Start。** 将预算集中到校准分位数附近的任务，在本轮上界支配定理的条件下是合法的，不必强制每个任务使用相同见证预算。 |

还有一个直接影响第二项裁决的问题：**当前 T_2pct=10.32s 是求解器上下界差距达到 2% 的时间，不是首次找到 2% 近优解的时间。** 因此，目前还不能据此断言石笋有约十秒的“好解发现窗口”。

---

## 一、核查依据与证据边界

我核对了固定提交的变更、相关实际调用链、测试代码和两份 JSON，并独立重算了主要汇总数字：

- 本轮 **30 个变更文件均在 Bidirectional_Meta_Pruner/ 内**。
- 两份实验 JSON 的 SHA-256 均与 Handoff 一致。
- 48 实例汇总中的各 cell 中位数可以从逐实例记录重算得到。
- 本地实际执行 test_g0_contracts.py：**26 项通过，另 1 项在导入未安装的 torch 时中断**。当前审查环境也没有 highspy，因此我没有把提交方的 **38/38** 写成自己在同一锁版环境独立复跑的结果。新增漏洞的复现采用实际函数逻辑和解析验证器，直接检验缓存契约，不依赖重新运行优化批次。

以下源码定位均以这一固定提交为准：[提交差异](https://github.com/erzhu419/KG_op/compare/207204934274c33734d3e78a5a854b2da1c7ea74...7d12f6ceea30fbd9448bd73580b8c638c1f682d7)。

---

# 二、G0：主要修复成立，但当前提交还差一个实际路径上的修正

## 2.1 上一轮问题的关闭情况

| 上一轮问题 | 本轮源码级结论 |
| --- | --- |
| **A1：错配实例/场景下界；相对质量集口径错误** | 已修。见证入口同时检查 instance/scenario hash，拒绝受限域 TruthRecord，并实际使用 $J(x)\le(1+r)L$。新增缓存问题另列于下节。 |
| **A2：验证范围按枚举秩自动拓宽；证据与对象未绑定** | 授权端已修。REGION 默认不授权，必须显式证明包含；点与构型 payload 要求有限值和精确匹配；禁止调用者覆盖不一致的域 hash。 |
| **B：`allclose(A)` 错认多面体外扩** | 已修为 array_equal(A)，上一轮法向扰动反例被拒绝。 |
| **C：L1 规范坐标统计量误作原生设施坐标** | 已修。自定义编码要求显式 stats_to_native_fn，Track A 按逆排列和原生尺度恢复。 |
| **D：CFM 在线更新依赖当前 batch 均值** | 已修。更新时固定上下文相关的参考中心，逐样本映射不再依赖采样 batch 大小。 |
| **E：重复计时、重复 oracle 计数、隐含 cold solve** | 主要默认路径已修。生成耗时单一归属、run wall 统一赋值、已有 verifier oracle 不再重复加一，`auto_compare_cold=False`。 |
| **F：低秩覆盖与全域可达性声明过强** | 已修。区分 latent flow 与定理适用条件；有 repair 不再自动推出好解集合的正命中概率。 |
| **G：正容差绕过严格近优质量界** | 默认严格路径已修。拒绝正 tol 和非有限参数；非严格模式记录有效容差。 |
| **§1.3–§1.4、§2.1** | 固定样本数区域质量估计、连续坍塌恢复全部 binary 集、局部投影失败回执、raw-input repair 距离、冻结网络的需求压力构造均已有实际修复。部分诊断回执仍未贯通到最终 run 结果，见 §2.4。 |
| **§3.2–§3.5：见证上界、预算与交换性** | 本轮文档中的上界支配定理正确；Pool/Short-MIP 构造方向正确；预算允许不均匀分配的理论依据成立。 |

核心实现依据包括：[验证授权接口](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/core/interfaces.py#L256)、[单调域与证据授权](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/stalactite/monotone_relaxation.py#L139)、[见证入口与相对质量规则](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L1317)、[修订后的上界支配定理](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/02_problem_formulation_and_theory.md#L44)。

**这些修复可以签认，不需要重新证明已经关闭的旧反例。**

## 2.2 签字前必须修：见证缓存会用候选 A 的验证回执认证候选 B

### 精确位置

文件：`src/benchmarks/track_a_2sp_cflp.py`。

- **第 70 行**：`_sha256_arrays` 在哈希前将浮点数组舍入到小数点后 12 位。
- **第 1545–1551 行**：用这个舍入后的哈希缓存 VerificationResult。
- **第 1567 行**：对当前新候选计算分数。
- **第 1573–1582 行**：保存缓存中的旧验证回执，却返回当前新候选。

源码：[舍入哈希](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L65)、[见证缓存与返回路径](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L1543)。

当前逻辑相当于：

Python

`cand_key = _sha256_arrays(cand)
if cand_key in verified_cache:
    ver = verified_cache[cand_key]`

**两个不同的浮点向量可以获得同一个键。缓存命中后没有再次检查验证回执的主体是否就是当前候选。**

### 可复现反例

取单设施问题，原 incumbent 与 pool 候选分别为

$$
A=(1,0),\qquad B=(1,4\times10^{-13}).
$$

令真实最优值与有效下界为 $v^\star=L=1$，质量参数 $r=0$。在开启设施的这一段上，设

$$
J(1,u)=1+10^9u,
\qquad S(1,u)=-u.
$$

则：

$$
J(A)=1,\qquad J(B)=1.0004>1;
$$

$$
S(A)=0,\qquad S(B)=-4\times10^{-13}.
$$

两个向量经 12 位小数舍入后相同。沿当前 Pool-only 路径执行，出现：

纯文本

`same_cache_key = True
actual_verification_calls = 1
returned_status = "verified"
returned_x = [1.0, 4e-13]
returned_objective = 1.0
actual_objective = 1.0004
quality_upper = 1.0
certificate = A 的证书`

结果同时违反了两项契约：

1. 返回的 $B$ 不属于声明的质量内集；
2. 返回分数低于真实集合最小分数，因而不再是合法的保守上界。

这是舍入造成的确定性别名。公共函数明确支持 $r=0$，其余正 $r$ 路径中的安全余量不能替代证据主体一致性。

### 最小修改

**验证缓存只允许对完全相同的候选复用回执。** 两种实现都可以：

- 使用未经舍入的数组形状和原始字节作为键；
- 保留哈希桶，但命中后要求 np.array_equal(cached_x, cand) 且两个向量均有限。

例如核心键可以改成：

Python

`cand_arr = np.ascontiguousarray(cand, dtype=np.float64)
cand_key = (cand_arr.shape, cand_arr.tobytes())`

同时修改缓存键类型，拒绝非有限候选，并让回归测试断言：

- 两个近邻但不同的候选分别验证；
- 不合格的 $B$ 不会替换合格的 $A$；
- 返回见证与回执中的主体一致。

**这是本轮阻止当前默认路径无条件签字的实质问题。** 没有证据显示现有六条 profiling 记录触发了它，更没有理由因此重跑 48 个 cold pilot。

## 2.3 另外两个可复现漏洞：当前未启用路径，必须明确限制使用范围

这两项都应记录，不能继续写“全部公开接口已经无条件闭环”。但它们不在当前 Track A 默认执行链上，不应据此推倒已完成实验。

| 位置 | 可复现问题 | 处理要求 |
| --- | --- | --- |
| src/stalactite/monotone_relaxation.py:374–376 | FULL_POINT hard-cut 查询仍按 $10^{-9}$ 邻域匹配。若 $\mathcal F=\{x:x\ge0\}$，对 $-5\times10^{-10}$ 的合法不可行点证书会使可行点 $0$ 也被查询为 excluded。 | 精确点证书必须精确匹配；排除邻域需要邻域级证书。当前仅测试调用此查询函数，启用实际消费逻辑前必须修。 |
| src/stalactite/monotone_relaxation.py:78–91 | 域外扩比较只检查维数/边界，未绑定变量类型和坐标语义。连续域 $[0,1]$ 可被另一 context 的二元域 $\{0,1\}$ 错认为外扩。 | 任意域替换前检查相同任务、变量类型和坐标语义。当前 widen_threshold、full fallback 复用原 context，默认路径未触发。 |

源码：[FULL_POINT 查询](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/stalactite/monotone_relaxation.py#L362)、[域包含判断](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/stalactite/monotone_relaxation.py#L78)。

建议顺手在同一修复提交关闭这两处。若暂缓，Phase 1A 配置必须明确不启用相应路径。

## 2.4 “接口已有”与“正式实验已贯通”仍需分开

还有三项是 **Phase 1A 诊断实现要求**：

1. **投影失败回执尚未贯通最终 run。**
bidirectional_loop.py:164–178 读取 SampleResult 后只保留候选、语义和时间，没有传递 sr.metadata。因此局部 wrapper 的失败回执已修，不代表最终结果已经保存全部失败信息。使用相关采样模式时，应向最终 JSON 传递失败数、状态与 residual。[源码](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/rendezvous/bidirectional_loop.py#L154)
2. **固定 $N$ 的 estimate_region_mass 目前主要由测试调用。**
正式机制实验必须接入它，按文档使用 $N=256$、关键格 $N=1024$，不要重新读取停时接受比例充当无偏 $\widehat\rho$。
3. **实际单样本成本应取完整调用耗时。**
三个模型已经覆盖外层 wall_sec，但内部 effective_cost_per_returned_sample metadata 未同步覆盖。正式计算应使用
  $$
\widehat c_R=
\frac{\text{完整 sample 调用 wall time}}{\text{实际返回样本数}},
$$
  并单列失败、额外 repair 与子求解成本。

这些属于实验测量接线，不需要增加一轮科学性能 G0。

---

# 三、Track A 原生族：选择 B，但先修正难度指标的含义

## 3.1 48 实例的基础结果成立

逐实例重算支持以下结论：

- 48/48 在 mip_rel_gap=1e-4 的容差标准下返回 optimal；
- 最大最终 gap 为约 $9.994\times10^{-5}$；
- 最长 solve_wall_sec 为 29.396 秒；
- 构模加求解的逐 worker 时间总和为 749.952 秒，即 **0.20832 worker-core-hours**；
- 两个主候选 cell 的汇总数字成立。

| Cell | 求解中位数 / 最大值 | 当前代码的 $T_{\mathrm{gap},2\%}$ 中位数 | 节点中位数 | 开启率中位数 | 聚合扩容利用率 |
| --- | --- | --- | --- | --- | --- |
| g1p35_lF2p5_xi0p03 | 18.84 / 25.43 s | 10.32 s | 61.5 | 0.750 | 六例均记录为 1.000 |
| g1p35_lF2p5_xi0p12 | 15.66 / 21.11 s | 7.88 s | 52.0 | 0.729 | 六例均记录为 1.000 |

证据：[固定版本 48 实例汇总](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/phase1a_tracka_pilot_48_summary.json)。

**24/48/32 已经具备值得开展诊断的整数搜索难度和可控成本。** 这里的 optimal 应始终附带求解容差，不应重新表述成全部零 gap 的数学精确最优。

## 3.2 必须纠正：`T_2pct` 不等于首次找到 2% 近优解

experiments/run_tracka_pilot_shard.py:211–218 实际计算：

$$
T_{\mathrm{gap},r}
=
\inf\left\{
t:\frac{U_t-L_t}{|U_t|}\le r
\right\}.
$$

但第 767 行将其解释为首次找到近优解的搜索时间。这会混淆：

- **发现好解的耗时**；
- **把下界推进到足以证明好解的耗时**。

候选可能在一秒时就很好，后面的十秒主要用于改善下界。当前 summary 无法排除这种情况。[指标实现](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/run_tracka_pilot_shard.py#L185)、[错误解释位置](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/run_tracka_pilot_shard.py#L764)。

还有一个较小但精确的口径差异：

$$
\frac{U-L}{U}\le0.02
\quad\Longrightarrow\quad
U\le\frac{L}{0.98}\approx1.020408L,
$$

并不等价于项目采用的 $U\le1.02L$。

### 建议保留三个不同指标

$$
\boxed{
T_{\mathrm{gap},r}
=
\inf\{t:(U_t-L_t)/|U_t|\le r\}
}
$$

$$
\boxed{
T_{\mathrm{cert},r}
=
\inf\{t:U_t\le(1+r)L_t\}
}
$$

$$
\boxed{
T_{K_r}
=
\inf\{t:U_t\le(1+r)L_{\mathrm{ref}}\}
}
$$

其中 $L_{\mathrm{ref}}$ 是独立全问题参考求解所得的有效下界。第三个指标用于事后、同质量门槛的发现速度比较；**不能把这个参考下界偷偷提供给被比较算法使用。**

若希望报告相对于未知真最优值的首次命中时间，令

$$
H(b)=\inf\{t:U_t\le b\},
$$

则由 $L_{\mathrm{ref}}\le v^\star\le U_{\mathrm{ref}}$ 得到：

$$
H((1+r)U_{\mathrm{ref}})
\le
T_{\mathrm{true},r}
\le
H((1+r)L_{\mathrm{ref}}).
$$

### 本次不用重新求解

当前上传的 summary 没有 incumbent 时间序列，不能仅凭它补算。但 runner 已在集群 raw JSON 保存：

- incumbent 的目标值、时间和第一阶段向量；
- gap-time curve；
- 最终第一阶段解。

本批 pool 最大只有 8 个，没有因 32 个上限截断。两个主候选 cell 的 12 例没有重复 hash 覆盖问题，可以从已有 raw 恢复**记录到的首次达标时间**。[raw 输出位置](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/run_tracka_pilot_shard.py#L488)

后续应将首次命中时间作为独立标量保存，不依赖“最近 32 个 incumbent 池”重建。当前同 hash 回调会覆盖较早时间，见 :254–259；这对更长运行尤其不合适。

另外，当前：

$$
\texttt{root\_gap}
=
\frac{U_{\mathrm{final}}-L_{\mathrm{root}}}{|U_{\mathrm{final}}|}
$$

应改名为 root_bound_gap_to_final_incumbent。它不是同一时刻的 root primal–dual gap；`initial_lp_dual_bound` 在 48 条记录中全为零，也不宜声称是实际 root LP 松弛最优值。[源码](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/run_tracka_pilot_shard.py#L424)

## 3.3 扩容饱和是重要信号，但 Handoff 的推论过强

当前记录的是：

$$
R_E=
\frac{\sum_i e_i}
     {\sum_{i:y_i=1}\bar e_i}.
$$

这是一个实例的聚合利用率。表中的 min/median/max 是六个实例间的统计量，并非每个设施的利用率统计。[定义位置](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/run_tracka_pilot_shard.py#L380)

在精确可行且精确 $R_E=1$ 时，非负 slack 总和为零，确实可以推出每个开启设施都达到扩容上限。因此，你们发现的饱和现象有实质意义。

但当前证据支持的是：

> **返回的容差最优 incumbent 显示很强的数值近饱和现象。**

它尚未证明：

- 所有最优解都饱和；
- 所有 $K_{0.02}$ 中的近优解都饱和；
- 连续盒对集合级近优保留完全没有作用。

例如局部目标若为

$$
J(e)=J(\bar e)+a(\bar e-e),\qquad a>0,
$$

最优解位于上限，但近优集合仍包含

$$
\left[\max\{0,\bar e-\varepsilon/a\},\bar e\right].
$$

**最优点饱和与近优集合具有连续宽度可以同时成立。**

反过来，平均利用率为 0.5 也不能证明存在内点决策：一半设施零扩容、另一半满扩容就能产生这个平均值。因此，B 小扫必须记录开启设施上

$$
r_i=\frac{e_i}{\bar e_i}
$$

的分布。建议同时报告：

$$
f_{\mathrm{low}}=\frac{\#\{i:y_i=1,r_i\le0.05\}}{\#\{i:y_i=1\}},
$$

$$
f_{\mathrm{int}}=\frac{\#\{i:y_i=1,0.05<r_i<0.95\}}{\#\{i:y_i=1\}},
$$

$$
f_{\mathrm{high}}=\frac{\#\{i:y_i=1,r_i\ge0.95\}}{\#\{i:y_i=1\}}.
$$

另用声明的数值容差报告真正贴近零/上限的比例，避免把“距离端点至少 5%”与求解器数值可行性混为一谈。

## 3.4 饱和的正确经济解释是容量影子价格

固定开启决策 $y$，令场景 $s$ 的容量约束非负对偶价格为 $\nu_{is}$，定义预期容量边际价值

$$
\mu_i=\sum_s p_s\nu_{is}.
$$

若扩容单位成本为 $g_i$，则存在与最优解相容的对偶解，使开启设施满足：

$$
\begin{cases}
\mu_i\le g_i, & e_i=0,\\
\mu_i=g_i, & 0<e_i<\bar e_i,\\
\mu_i\ge g_i, & e_i=\bar e_i.
\end{cases}
$$

在分段线性折点，应理解为适当的次梯度/KKT 条件。

固定成本 $F_i$ 通过改变开启组合影响这些影子价格；**固定 $y$ 后，它不直接出现在扩容的边际最优性条件中。** 因而 Handoff 中比较 $F_i/K_i$ 与扩容价格的解释可以作为启发，不能作为“必然饱和”的推导。

当前源码实际为：

$$
F_i=\lambda_F(95+1.85K_i\,\mathrm{noise}_i),
$$

扩容价格也带 tier 和成对扰动，并非严格限制在 [2.6,4.1]。[价格构造](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/benchmarks/track_a_pilot_generator.py#L326)、[容量与固定成本](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/benchmarks/track_a_pilot_generator.py#L379)

## 3.5 我建议采用的 B 小扫规格

| 项目 | 具体建议 |
| --- | --- |
| 规模 | $I=24,J=48,S=32$ |
| 固定结构参数 | $\gamma=1.35,\lambda_F=2.5,\xi=0.03$ |
| 扩容上限 | $\bar e_i=0.40K_i$ |
| 扩容价格 | $g_i^{\mathrm{new}}=\lambda_Eg_i^{\mathrm{base}}$，$\lambda_E\in\{2.5,4.0,5.5\}$ |
| 任务数 | **6 个新的开发基础 seed × 3 个倍率 = 18 个任务** |
| 配对纪律 | 同一基础 seed 的三个倍率保持网络、需求场景、容量、固定成本等完全相同 |
| 求解配置 | threads=1，`time_limit=60s`，`mip_rel_gap=1e-4` |
| 预算 | 名义 MIP 时间上限 $18\times60=1080$ worker 秒，即 **0.30 core-hours**；含构模与必要 LP 诊断建议预留约 **0.5 core-hours** |
| 保留规则 | 18 条结果全部保留，包括零扩容、饱和、容易实例和超时实例 |

**这里的 $\lambda_E$ 是倍率。** 不能把单位成本直接设成 2.5、4、5.5。高倍率可能使扩容转为零，也可能增加开启数量，不能预先保证出现 [0.30,0.75]。

选族建议按以下顺序：

1. 模型与回执有效，求解成本可控；优先中位求解约 5–30 秒、至少 5/6 在 60 秒内闭合的 cell。
2. 开启率优先在约 0.60–0.85，避免再次接近全开。
3. 若希望主张连续决策具有非平凡作用，优先多个任务均出现显著内点比例的 cell；例如开发筛选时预设至少 4/6 任务满足 $f_{\mathrm{int}}\ge0.20$。
4. 平均利用率 [0.30,0.75] 只作辅助指标。
5. 若主打“更快找到近优解”，应检查真正的 $T_{K_{0.02}}$。可把中位数至少约 3 秒作为偏好；若好解本来很早出现，就应把研究重点明确为证明、局部化或完整求解成本。
6. 根据这些结构指标冻结参数族，**不根据 Bi-Pruner 是否获胜选族，也不按求解后的难度逐个删实例。**

本轮只做这一次有界小扫。若所有 cell 仍呈端点结构，应接受这一结果，转向离散模式与连续完成的研究定位，不应不断调参直到连续生成器显得必要。

### 小扫前必须修的运行标识问题

当前 runner 存在两个会影响续跑的具体风险：

- run_tracka_pilot_shard.py:581–588 仅凭 inst_XX.json 存在就跳过；aggregate 在 :715–716 主要只检查 instance ID。
- cluster_env_setup_and_pilot.py:400–436 虽接受新的 remote_run_dir，汇总输出和下载目标仍使用固定常量路径。

应给 B 使用新的不可变 run ID，包含完整参数、seed、source commit 和 manifest hash；恢复运行时核验这些信息。汇总文件名也必须跟随 run ID，避免覆盖原 48 实例证据。[续跑逻辑](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/run_tracka_pilot_shard.py#L581)、[汇总路径](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/cluster_env_setup_and_pilot.py#L400)

本次 48 实例没有跳过既存结果，未发现混入旧配置的证据。这是下一批必须处理的运行治理问题。

---

# 四、见证构造：两种方案都保留，自适应预算的理论许可明确成立

## 4.1 先更正 Handoff 中不对应固定 JSON 的数字

以下为固定提交的实际六条记录：

| 实例 | Pool-only 秒 | Pool 分数 | Pool+Short-MIP 秒 | 最终分数 | Score-MIP 状态 |
| --- | --- | --- | --- | --- | --- |
| inst00_s08 | 0.0263 | 13.3333 | 1.2874 | 2.0811 | Optimal |
| inst00_s32 | 0.0778 | 13.3333 | **2.3503** | **5.2730** | TimeLimit |
| inst01_s08 | 0.0227 | 12.5785 | 0.1254 | 0.5005 | Optimal |
| inst01_s32 | 0.0719 | 12.7747 | 0.3378 | 0.8893 | Optimal |
| inst02_s08 | 0.0216 | 10.5353 | 1.5344 | 6.0368 | Optimal |
| inst02_s32 | 0.0742 | 13.3333 | 2.2701 | 6.5406 | TimeLimit |

数据源：[12 设施 profiling JSON](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/phase0_tracka_12fac_profile.json)。

需要修正：

- 全脚本时间是 **35.4795 秒**，不是 34.4 秒。
- inst00_s32 最终分数是 **5.2730**，不是 5.518。
- 固定旧提交的 $S=32$ 平均见证耗时为 **4.9047 秒**；新值为 **1.6527 秒**。Handoff 的“6.12 → 1.65”不受指定旧 JSON 支持。
- 这两个版本同时改变了坐标映射、质量规则、pool、时限和计时，不能把差异解释成某一个改动的因果加速。
- Pool 本身仅在 **1/6** 例优于最终 incumbent fallback，其余五例相同；主要分数改善来自 Short-MIP。
- g1p35_lF1p0_xi0p12 的聚合利用率范围实际是 **0.733179–1.000000**，中位数 0.815702，并非 0.733–0.866。
- README、02 等文件的标题/版本说明仍有 v1.2.1，与 Handoff 所称同步至 v1.2.2 不一致，应统一版本标识。

六条最终见证记录均满足所记录的 $J(x)\le1.02L$，最大验证残差约 $2.13\times10^{-14}$，没有使用 score-MIP dual bound 代替见证。**两条 score-MIP 超时不妨碍这些合法 primal 见证作为上界使用。**

## 4.2 本轮上界支配定理正确，不应重新施加“相同见证预算”的限制

冻结训练得到的评分函数 $S$、质量参数 $r$、区域族和校准任务数 $n$。定义真实质量集

$$
X_r(C)=\{x\in\mathcal F(C):J(x;C)\le(1+r)v^\star(C)\},
$$

以及理想集合分数

$$
S_i^\star=\min_{x\in X_r(C_i)}S(C_i,x).
$$

对有效全域下界 $L_i\ge0$，

$$
K_r(C_i)=
\{x\in\mathcal F(C_i):J(x;C_i)\le(1+r)L_i\}
\subseteq X_r(C_i).
$$

于是任意合法见证 $x_i\in K_r(C_i)$ 都给出

$$
\overline S_i=S(C_i,x_i)\ge S_i^\star.
$$

没有找到见证时置 $\overline S_i=+\infty$，仍满足该不等式。

令

$$
k=\left\lceil(n+1)(1-\delta_{\mathrm{cut}})\right\rceil.
$$

逐项支配推出次序统计量支配：

$$
\boxed{\overline S_{(k)}\ge S_{(k)}^\star}.
$$

因此：

$$
R_{\overline S_{(k)}}(C)\supseteq R_{S_{(k)}^\star}(C).
$$

**保证所需要的是理想分数的交换性，而不是数值见证上界彼此交换。** 本轮文档对此已经写对。[定理文本](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/02_problem_formulation_and_theory.md#L53)

因此以下做法合法：

- 不同任务给不同见证预算；
- 部分任务 Pool-only，部分追加 Short-MIP；
- 查看全部校准上界后，再精修控制分位数的任务；
- 对多个合法见证取最小分数；
- 随时停止精修，保留已有合法上界；
- 目标任务不运行同款见证 MIP。

必须继续禁止：

- 看校准结果后改变 $S$、尺度、模式数、$r$ 或几何定义，再沿用原单规则保证；
- 删除超时或无见证任务；
- 将 score-MIP 下界作为分数上界；
- 使用错任务、错场景或受限域下界；
- 根据中间结果改变校准样本数，却继续套固定 $n$ 公式；
- 把该结论推广成 OOD 条件覆盖或小样本 EB 的分布无关保证。

当前缓存漏洞正好破坏了逐项支配前提，所以应先修实现，再使用这一正确理论。

## 4.3 Phase 1A 的具体见证协议

建议保留两个主配置：

$$
\overline S_i^{P}
=
\min_{x\in\mathcal W_i^{P}}S(C_i,x),
$$

$$
\overline S_i^{H}
=
\min\left\{
\overline S_i^{P},
\overline S_i^{\mathrm{short}}
\right\}.
$$

其中所有候选都必须独立核验属于 $K_r(C_i)$，空集合的最小值约定为 $+\infty$。

具体设置：

- 主质量参数：**$r=0.02$**。
- Short-MIP 的 **solver time limit 为 2.0 秒**。
- 保留原 incumbent fallback；只有满足 $U_i\le(1+r)L_i$ 时才能作为合格见证。
- Pool 与 Hybrid 使用同一源档案、同一 pool、同一冻结 score 和同一质量界。
- Hybrid 保留所有已经核验的候选，确保追加计算不会丢掉更好的旧见证。
- 2.0s 只限制求解器阶段；构模、warm-start 准备和 LP 核验都计入实际见证成本。当前已有 2.3503 秒的实例，不能将整个接口标成“最多两秒”。

文档中的每 60-task 批次 **180 秒**治理上限可以保留，但应定义为见证工作的累计预算口径。先完成全部任务的 Pool 筛选，再用剩余预算分配 Short-MIP；预算耗尽时保留原上界，不能删任务。

### 自适应精修建议

在固定的 60 个校准任务上：

1. 全部先得到 Pool 上界。
2. 计算当前第 $k$ 阶统计量。
3. 优先处理阻止阈值有限化的 +inf。
4. 然后精修决定当前阈值的任务，每次只更新为“旧、新合法见证分数的最小值”。
5. 到总预算上限停止。

这里是分配**计算预算**，没有改变校准对象；本轮定理允许这种适应性。

## 4.4 必须看校准阈值和实际剪枝，不能以单任务分数倍数代替效果

按既定一半训练、一半校准，在 $\delta_{\mathrm{cut}}=0.05$ 下：

| $M_{\mathrm{src}}$ | $n=M_{\mathrm{cal}}$ | 边际共形秩 $k$ | 有限阈值条件 |
| --- | --- | --- | --- |
| 8 | 4 | 5 | 严格版本必须回退 $+\infty$ |
| 20 | 10 | 11 | 严格版本必须回退 $+\infty$ |
| 50 | 25 | 25 | 最大值；不能有 unknown |
| 120 | 60 | 58 | 可容许至多两个 $+\infty$ |
| 120，95%–95% PAC | 60 | 60 | 最大值；不能有 unknown |

小 $M$ 的 EB 可以继续，但必须保持 model_based 标记。

当前 profiling 使用 $a_b=1$，二元阈值为

$$
q_b=a_b\widehat q=\widehat q.
$$

如果最终 $\widehat q\ge1$，二元部分不会固定任何变量。因而把分数从 13 降到 5，虽然是明显改善，**仍可能完全没有开启变量固定效果**。

Phase 1A 至少同时报告：

- $\widehat q$、`unknown` 数量；
- binary fixing fraction；
- 连续区间缩减及触及原域边界的比例；
- 固定 $N$ 的 $\widehat\rho$；
- 合法好解保留与实际求解时间；
- witness 额外成本及回本任务数。

六条 profiling 记录支持合法见证构造的可执行性和实例级分数改善，尚未构成共形剪枝收益的实验。

## 4.5 回本计算必须使用实际在线节约

定义：

$$
\Delta C_W=C_W^{H}-C_W^{P},
\qquad
\Delta T_{\mathrm{online}}
=
\mathbb E[T_{\mathrm{online}}^{P}]
-
\mathbb E[T_{\mathrm{online}}^{H}].
$$

则：

$$
N_{\mathrm{BE}}^{W}=
\begin{cases}
\left\lceil
\dfrac{\Delta C_W}{\Delta T_{\mathrm{online}}}
\right\rceil,
&\Delta T_{\mathrm{online}}>0,\\[6pt]
+\infty,
&\Delta T_{\mathrm{online}}\le0.
\end{cases}
$$

共同源档案成本可以在这个**边际比较**中抵消，但完整方法的总回本仍要计入档案获取、训练和校准。

另外，当前 verification_sec 已包含在 offline_witness_sec 内；两者不能横向相加作为总 wall。当前 profiling 同时运行 P/H 两种对照，其诊断总成本也不能当成部署任意一种策略都要支付的成本。[成本回执实现](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L1584)

---

# 五、提前加入 Full-Domain + Stalagmite Warm-Start：必须做，而且还缺一个结构性对照

## 5.1 提前加入的决定正确

原生 ID 上应尽早形成以下可解释比较：

| 配置 | 主要回答的问题 |
| --- | --- |
| Full-domain cold HiGHS | 完整域求解基线成本 |
| Cut-only | 区域本身是否帮助求解 |
| Full-domain + learned warm-start | 生成器提供初始 incumbent 的价值 |
| Cut + learned warm-start / Bi-Pruner | 在已有同生成器 warm-start 后，局部化与闭环是否还有残余收益 |

按当前计划，在 $M_{\mathrm{src}}\in\{20,120\}$ 的 ID 目标上加入 **L1、L2-Analytic、L2-Neural 三种完整域 warm-start**，是合理的成本控制方式，无需立即扩展到所有 OOD 格子。[Phase 1A 计划](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/03_research_plan_and_experiments.md#L45)

公平实现要求：

- 使用相同源训练模型、候选预算和 repair/recourse 处理；
- 通过共同随机数配对候选生成；
- 计入生成、筛选、repair、recourse completion、MIP-start 处理及求解全部时间；
- 若 Bi-Pruner 还使用条件拒绝、在线生成更新或恢复机制，分别记录这些贡献，不能全部归入“剪枝收益”；
- 受限域的 dual bound 始终不作为原问题全局下界。

当前 profiling 的有效 warm-start 仍使用：

Python

`warmstart_x = cold_truth.primal_solution`

这是接口和 solver-loading 检查，尚不是 learned warm-start 的收益证据。[当前 profiling 调用](https://github.com/erzhu419/KG_op/blob/7d12f6ceea30fbd9448bd73580b8c638c1f682d7/Bidirectional_Meta_Pruner/experiments/phase0_tracka_profiling.py#L393)

## 5.2 必须增加一个小规模结构性对照：生成 $y$，再用 LP 完成 $e$

对于当前 Track A，固定二元开启决策 $\widetilde y$ 后，问题

$$
\min_{0\le e_i\le\bar e_i\widetilde y_i}
\left\{
\sum_i g_i e_i
+
\sum_s p_s Q_s(K\widetilde y+e)
\right\}
$$

仍然是一个 LP。

因此必须比较：

> **生成完整 $(y,e)$**
> 与
> **只取生成的 $y$，再联合优化扩容 $e$ 和所有场景 recourse。**

这项对照直接回答：**学习连续扩容是否比一个可控的 LP completion 更有价值？**

如果 LP completion 很便宜、质量又更好，即使小扫造出了很多内点扩容变量，也不能据此证明学习连续 $e$ 是必要贡献。

不必立即将它扩成全 $M$ × 全 OOD 实验；先在原生 ID 开发任务上对相同生成 $y$ 做配对比较即可。但要区分：

- **验证 LP**：固定 $y,e$，评价 recourse；
- **完成 LP**：固定 $y$，优化 $e$ 与 recourse。

后者是子求解，必须计费，不能包装成免费验证。

---

# 六、本轮可以执行的收尾清单

按先后顺序，剩余工作已经可以收敛为具体事项：

1. **修复见证缓存的精确对象匹配，增加一个确定性回归例。**
同提交优先关闭 FULL_POINT 邻域匹配和跨 context 域替换两处窄接口问题；未修之前明确禁用对应路径。
2. **在锁版完整环境运行契约测试。**
这是对新增缓存修复的验证，不要求重跑 12 设施 profiling 或 48 实例 pilot。
3. **将 Handoff 数字、版本标签和指标名称与固定 JSON/源码同步。**
从既有 raw 补出两个主候选 cell 的首次质量达标时间和逐设施扩容分布。现有 T_2pct 数据保留，改为准确名称。
4. **为 B 小扫补参数与运行标识，再执行固定的 18 个配对开发任务。**
给 lambda_E、扩容上限比例、新 manifest 和汇总路径明确身份，预算按约 0.30 名义 solver core-hours、约 0.5 总预留治理。
5. **冻结原生族后启动 Phase 1A。**
保留 P/H 见证对照、三种完整域 learned warm-start，并在原生 ID 上加入固定 $y$ 的 LP completion 对照；将固定 $N$ 质量估计、失败回执和完整成本接入正式结果。

**G0 的核心数学方向可以保留，主要工程修复也已经成立。当前不能签字的原因已经收敛到一个实际见证路径上的证据错配问题；原生族暂不冻结的原因，则是发现时间口径尚未区分、连续决策价值尚未被识别。** 修复前者、完成一次有界的后者诊断，就应继续推进 Phase 1A，而不是再开启一轮无边界的前置审查。
