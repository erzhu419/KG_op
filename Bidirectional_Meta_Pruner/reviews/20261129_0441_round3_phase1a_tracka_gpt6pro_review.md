# Round-3 Verdict：`needs_targeted_fix`

**G0 可以正式签收。本轮 Phase 1A 数据可以保留，足以支持有价值的机制诊断；但当前材料还不能支持“已经验证双向在线闭环及抗 OOD 退火有效”，也不能直接进入按现有口径撰写结论的 Phase 1B。**

我没有发现需要推翻整批实验、重做整个研究设计的 P0。现在的问题集中在几个可定位、可修复的地方：**候选流配对没有真正实现、回本比较混合了不同证书服务、identical-$q$ 保护尚未进入聚合代码，以及首次发现时间、整批完成时间和认证时间的表述混用。**

对四项决策的直接裁决如下。

| 决策项 | 裁决 | 放行边界 |
| --- | --- | --- |
| G0 最终收口 | **pass** | 上轮 exact witness binding、精确点排除、跨 context 外扩检查、回执与成本字段同步，可以关闭 |
| phase1a_tracka_v1 | **接受为开发诊断和静态组合消融** | 当前数据流未发现训练／校准／目标真值泄漏；不能据此宣称在线反馈、OOD 退火或全局证明加速已得到验证 |
| Track A 定向升级 | **批准一次不超过 3 core-hours 的有界试验** | 先隔离“删除连续分数”和“增加聚合几何”的作用；不把换分类器、换生成器、换几何同时捆成一个结果 |
| Phase 1B | **完成下述定向修正后放行** | 新确认集、冻结方法、真实候选流配对、包括 Cold 在内的随机化执行、同服务口径统计 |
| Track B/C | **批准并行启动，但分级投入** | B 优先完成完整前作残余检验；C 先过参数化与上下文价值微门禁，再扩展全模型／全档案规模 |

---

## 一、审查依据与 G0 正式签收

本次以 361dbbdb09de2b923761d11a15f66711d86214be 为审查终点，以 **8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8 为实际科学运行代码版本**。提交链核对显示，`8a71e4eb` 之后新增的是结果与文档；本轮比较范围内的改动均位于 Bidirectional_Meta_Pruner/。

三份 JSON 的字节数和 SHA-256 均与 Handoff 一致。**44/44 测试通过依赖你们提交的锁定环境回执；我独立完成的是固定源码检查、JSON 重算，以及若干不涉及科学批次的确定性契约反例核验，没有把它表述为独立重跑了全部 44 项测试。**

以下代码位置均相对于 Bidirectional_Meta_Pruner/，链接固定到实际运行源码提交。

### 1.1 上轮阻断项已经有实质关闭

| 上轮问题 | 本轮核查结论 | 源码位置 |
| --- | --- | --- |
| 相近浮点候选共享 witness cache，借用他点验证证据 | 已改为原始 float64 字节键，并再次检查候选、缓存点和 verifier subject 精确相等；旧 $4\times10^{-13}$ 反例不再成立 | [src/benchmarks/track_a_2sp_cflp.py:1543](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L1543) |
| FULL_POINT 用近似相等扩大排除范围 | 已使用有限性检查和 np.array_equal；存储 $-5\times10^{-10}$ 不再排除 $0$ | [src/stalactite/monotone_relaxation.py:369](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/stalactite/monotone_relaxation.py#L369) |
| 跨变量类型／跨任务误判域外扩 | 已绑定维数、变量类型、实例 hash、坐标语义；对应反例被拒绝 | [src/stalactite/monotone_relaxation.py:78](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/stalactite/monotone_relaxation.py#L78) |
| 失败投影／拒绝耗尽回执未到最终 loop 输出 | 回执能跨空样本 fallback 传播到最终 metadata | [src/rendezvous/bidirectional_loop.py:154](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/rendezvous/bidirectional_loop.py#L154) |
| 每个返回样本成本未包含完整外层耗时 | 已按外层 wall_sec / n_returned 同步；零返回为 $+\infty$ | [src/stalagmite/l1_parametric_law.py:862](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/stalagmite/l1_parametric_law.py#L862) |

**因此，正式签收 G0。新增 Phase 1A 适配器中的问题应作为下面的定向修正处理，不应继续用已经关闭的旧反例阻挡项目。**

### 1.2 防泄漏、真实 warm start 和 LP Completion 计费总体成立

这几项是本轮确实做对了的：

- **训练／校准隔离：**模型拟合、OOF 标尺、最近邻先验均来自训练子集；校准任务单独装载；分数和尺度先冻结，再构造校准见证。主要路径在运行器 841、913、934、955 行。
- **目标 $L_{\mathrm{ref}}$：**当前追踪到的用途是事后命中、gap 和保留审计。`solve_milp_with_discovery` 的接口本身不接收 $L_{\mathrm{ref}}$，候选按独立验证后的目标值选择。
- **warm start：**Full-Domain 使用实际生成并验证的候选，Bi 使用域内候选；已经区别于早期接口测试中的 self-incumbent。
- **证书字段：**成功的受限域分支将 dual_bound=None，另列 restricted_dual_bound。没有发现把受限域下界直接冒充原问题全局下界的当前执行路径。
- **§5.2：**LPComp 确实复用了相同 repaired $y$，对每个 unique $y$ 做一次补全，费用记在 subsolve_sec，而非免费 verifier。原始 arm 的验证结果没有被用于选择这些 $y$，因此 LPComp 不重复承担那部分未使用的验证费用是合理的。

依据见[运行器](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py)、[Phase 1A 适配器](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/benchmarks/track_a_phase1a_adapter.py)。

这里能签的是**已检查数据流中的隔离成立**。`all_governance_ok=true` 证明不了整个研究生命周期的“无条件零泄漏”：本轮结果已经参与下一版几何选择，旧 calibration 和 ID 结果从此属于开发证据。

---

## 二、P0／P1 清单：哪些必须在下一轮前修改

### P0：本轮未发现需要作废整个 cohort 的问题

但你们拟议的新方案有两条会直接破坏理论保证的红线：

1. **不能把经验性的 pair/cardinality 规律当成原 MILP 的全局有效不等式。**
2. **不能分别校准几个“各保留一个近优解”的区域，再直接相交。**

第二条即使每个区域的失败概率都是零，也可能出错。后文给出反例和可直接采用的构造。

### P1-1：Full-Domain 与 Bi 的“相同初始候选流”契约没有实现

这是实际源码问题。

当前 Full-Domain 使用 Gen-Only 的 sample(n=16, mode="base") 缓存；Bi 虽然使用同 seed，但 rejection 路径按 **64 个一批**抽原始候选。

L1 先批量抽低秩噪声，再抽对角噪声；L2-Analytic 先抽 mixture labels，再抽 Gaussian noise；L2-Neural 的 latent 与 stochastic binary decoding 也受批量消费顺序影响。**同 seed 加上不同 batch size，不保证前 16 个候选相同。**

位置：

- [run_phase1a_tracka_cluster.py:2270](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py#L2270)
- 同文件 2607、2665 行；
- [l1_parametric_law.py:166](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/stalagmite/l1_parametric_law.py#L166)，以及 822 行。

我用原 sampling router 和同类两段 RNG 消费结构做了确定性检查：即使区域接受所有点，base 与 rejection 返回的 16 行也可以 **0/16 相同**。

**修正要求：**

- 以 (target_id, model_id, replicate, proposal_index) 定义原始 proposal；
- 或预生成共享原始候选流，各 arm 对同一流执行各自筛选；
- 保存 proposal_id 和 raw_candidate_hash；
- 增加 batch=16／64 的前缀一致性契约检查。

现有方法各自的表现仍可报告，但 Full-Domain 与 Bi 的差值不能解释成“在相同初始 proposals 上，仅由区域或反馈带来的增益”。**LPComp 与 Raw 的同 $y$ 配对不受此问题影响。**

### P1-2：identical-$q$ 保护必须现在修正，且不能只比较标量差

你们主动指出顺序执行噪声是正确的。但聚合器目前仍计算出了那些有限的 witness break-even 值：

[run_phase1a_tracka_cluster.py:3526](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py#L3526)。

建议中的

Python

`abs(q_ref - q_pool) <= 1e-12`

不够严谨：

- 极小的 $q$ 差异可能跨过一个二元允许集边界；
- 不同 $q$ 可能经物理 bounds clipping 后得到相同域；
- $+\infty-(+\infty)$ 会得到 NaN；
- 当前 JSON 把浮点值保留到 8 位，无法仅凭打印值证明真实阈值 bit-identical。

**应比较实际导出的域表示。**最低限度保存：

纯文本

`domain_signature =
    context/coordinate semantics
  + exact binary allowed sets
  + actual clipped continuous bounds
  + canonical aggregate constraint rows`

对于完整算法等价，还要核对生成器状态、候选流和求解器设置。相同签名足以判定当前表示相同；无需为了这项保护去解决一般多面体等价性问题。

当 refined 与 Pool 的实际算法相同、refinement 只增加离线成本时，应输出：

$$
N_{\mathrm{BE}}^W=+\infty,
\qquad
\texttt{reason = equivalent\_localization}.
$$

原始运行时间保留，作为噪声诊断。**不能把 177、443 等有限回本数留在机器可读 summary 中，只在 Handoff 脚注承诺以后修。**

这项可以从现有回执重新聚合完成。保留原始 JSON 哈希，另生成带 aggregation_commit 的修正版。

### P1-3：当前 break-even 的“同质量”条件混合了不同服务

聚合器的 qual_dom 实际条件是：

$$
\text{hit rate 不下降}
\quad\text{且}\quad
\operatorname{median}(\mathrm{gap})
\le
\operatorname{median}(\mathrm{gap}_{\mathrm{Cold}})+0.005.
$$

见 [run_phase1a_tracka_cluster.py:3480](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py#L3480)。

它没有比较 certificate scope，也不是统一的 $K_{0.02}$ 条件。结果是：

- restricted-only 方法可以与 global-proof Cold 计算同一个 wall break-even；
- LPComp 虽然 16/16 命中 $K_{0.02}$，仍可能因 median gap 大于 Cold 加 0.005 被判 Not dom.；
- Handoff 将后者解释为“没有 dual certificate”，与代码实际判断原因不一致。

必须拆成：

$$
N_{\mathrm{BE}}^{K},\qquad
N_{\mathrm{BE}}^{R},\qquad
N_{\mathrm{BE}}^{\mathrm{global}},
$$

分别对应同质量发现、同受限域求解服务、同全局证书服务。后文给出推荐口径。

### P1-4：当前 Bi 执行的是静态组合，在线更新没有产生后续决策

在：

[run_phase1a_tracka_cluster.py:1726](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py#L1726)

中，`update_online(...)` 后立即 reset_online(...)，之后没有再次生成。

当前主要执行链是：

$$
\text{一次条件生成}
\rightarrow
\text{验证}
\rightarrow
\text{warm-started restricted MILP}.
$$

因此，本轮支持的是**固定区域与条件生成的角色互补**，尚未测到在线反馈的因果作用。

还有一个小成本缺口：`pre_solve_total_sec` 在 update/reset 前冻结；L2N 的 update 包含 flow integration，该耗时未进入对应 arm ledger。若它只是审计诊断，应移出算法；若保留为算法动作，应收费。

### P1-5：LPComp 数值验收和失败路径预算需要补齐

这几项没有证据显示已经污染本批结果，但不应带入下一轮：

| 位置 | 问题 | 修改 |
| --- | --- | --- |
| [track_a_phase1a_adapter.py:535](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/benchmarks/track_a_phase1a_adapter.py#L535) | 算出了残差，optimal 分支却直接返回 status_ok=True | 要求解向量、目标和残差均有限，并通过声明容差；先检查 finite，再做 clipping／`max` |
| 同文件 399 行 | optional restricted completion 中，关闭设施会把正的 e_lb 改成零 | 不能静默放松调用者的域；不一致时返回不可行／契约错误 |
| run_phase1a_tracka_cluster.py:1758、1774 | restricted 失败后可以再获得完整一份 time_limit | 建立 arm 级统一 deadline，fallback 只使用剩余预算 |
| 同文件 1899 行 | 返回 primal 可来自域外 best-any，但同时携带 restricted 字段 | 保留已有 solver primal，并补 returned_subject_hash/in_R/source；restricted gap 必须绑定域内 solver incumbent |

这不是要求再造一套测试平台。几个数值失败、subject binding 和剩余预算反例即可覆盖实际风险。

### P1-6：Adaptive 的保证是“有效上界”，不是“一般必然等于 Uniform”

当前策略在第 $k$ 个 pivot 已被 refined 后停止：

[track_a_phase1a_adapter.py:1096](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/benchmarks/track_a_phase1a_adapter.py#L1096)。

反例：

$$
n=3,\quad k=2,\quad
\overline s^{P}=(1,2,3),\quad
\overline s^{H}=(1,2,0).
$$

Adaptive 精修当前 pivot 后仍为 2，于是停止，返回 $q=2$；Uniform 精修全部后得到 $q=1$。

**覆盖有效性不受影响；一般的 Uniform-equivalence 不成立。**本批五个配置的相同 $q$ 是经验结果，应这样报告。

另外，Uniform 的 180 秒是启动下一次调用前检查的**软预算**。本批 M120 实际为 **183.1004 秒、49/60 次 Short-MIP**。费用没有隐藏，但应称为“budget-capped uniform refinement”，不能称为全部 60 项精修或硬 180 秒总时限。

---

## 三、这批结果究竟证明了什么

以下数值来自对[固定 Phase 1A summary](https://github.com/erzhu419/KG_op/blob/361dbbdb09de2b923761d11a15f66711d86214be/Bidirectional_Meta_Pruner/experiments/phase1a_tracka_summary.json)的重算。

### 3.1 15.1×／78.8× 可以保留，但必须说明是“边际中位数之比”

单位均为秒。

| 方法 | Mixed M50：$T_K$ 中位数／均值 | Primary M120：$T_K$ 中位数／均值 |
| --- | --- | --- |
| Cold HiGHS | 4.770 / 5.270 | 7.693 / 7.775 |
| Full-Domain Warm-Start L2N | 0.341 / 2.523 | 0.212 / 2.967 |
| Bi-Pruner L2N | 0.315 / 1.950 | 0.098 / 1.467 |
| Gen-Only-LPComp L2N | 0.269 / 0.393 | 0.217 / 0.435 |

由此得到：

- Cold／Bi 的边际中位数比确实为 **15.14×、78.77×**；
- 平均发现时间比为 **2.70×、5.30×**；
- Mixed 上，Full-Domain Warm-Start／Bi 的中位数比只有 **1.083×**；
- 两族上，LPComp 的平均发现时间都明显低于当前 Bi。

因此，目前最强的发现证据是：

> 学习生成的好 incumbent 大幅提前了质量命中；LP completion 显著提高了给定二元模式的质量和可靠性。

目前没有足够证据证明：

> 双向闭环在发现端点上已经超过强生成单腿及静态组合。

后者正是你们 G3 尚待完成的内容。

### 3.2 “100% 在 0.22–0.27 秒完成”需要改写

当前 LPComp 处理完整 $K=16$ 批次，使用离线 $L_{\mathrm{ref}}$ 记录首次命中，但不会在首次命中时停止。

正确表述是：

> 在三个相关 cell 中，完整 16 候选批次均在 16/16 targets 上发现 $K_{0.02}$ 解；离线首次命中时间中位数为 0.217–0.269 秒，完整批次时间中位数为 2.010–2.176 秒。

它既不表示每个 target 都在 0.27 秒前成功，也不表示算法在该时刻已经知道自己达到全局 2% 标准。

同理，固定同一个可行 $y$，最优 LP completion 保证的是：

$$
J(y,e_{\mathrm{LP}})\le J(y,e_{\mathrm{raw}}),
$$

属于**目标值弱支配**。它不保证严格改善，也不保证时间支配。例如 M20 L2N 的首次命中中位数增加了，但命中率改善了。这是值得量化的质量—成本交换。

### 3.3 $-39.7\%$ 节点下降成立，集合级保留的意义也成立

Mixed 中：

$$
183.75\longrightarrow110.8125
$$

对应 **39.6939% 的平均节点下降**。Pool 到 Adaptive 的总节点差为：

$$
16(126-110.8125)=243=198+45.
$$

但具体改善集中在哪几个目标、额外 fixing 如何对应这些节点，需要逐目标精简回执才能独立核实；不能从 aggregate 反推统计显著性。

更值得保留的是：

- cold optimum in $R$：87.5%；
- 原 pool 中有 $K_{0.02}$ 点落在 $R$：93.75%；
- 实际 restricted solve 找到域内 $K_{0.02}$ 点：16/16。

**这是集合级近优保留优于保护某个任意代表最优解的实际证据。**不要为了收缩叙事把这一点砍掉。

### 3.4 OOD 结果应改称 solver backstop，不能称已验证退火恢复

当前 OOD M120：

$$
\text{binary fixing}=0,\quad
\text{continuous width ratio}=1,\quad
\widehat\rho=1,
$$

且 fallback rate 为零，节点与 Cold 相同。初始区域已经基本退化为全域，没有发生“错误局部化—触发外扩—恢复”的可归因过程。

此外，L2N 的 OOD 首次命中：

- Cold：中位数 $0.789$ 秒，均值 $1.190$ 秒；
- Bi：中位数 $1.609$ 秒，均值 $1.903$ 秒。

所以“总完成时间只增加约几个百分点”不能替代“发现时间非劣”。

**这批结果证明后续 solver 能救回坏生成先验；没有证明退火机制有效。**OOD 下也不能仅凭 FINITE_SAMPLE 标签继续声称 ID 交换性覆盖。

### 3.5 Pilot 与成本证据的两个边界

Pilot 的四种时间在 12/12 上相同，支持“存在延迟获得好 incumbent 的窗口”。但 root_bound_gap_to_final_incumbent 不是时刻零已经持有的界，不能据此说前 8–10 秒“纯粹”消耗在 primal discovery，完全没有 LP、cuts 或对偶工作。

计算量方面，218／5／144 可以重建；Stage 1 的 **1.32598 core-hours** 也可独立重算。当前 summary 缺少 Stage 2／3 实际执行 unit 的总计时，所以 **6.5057 core-hours 尚需要一份简短执行账本补足**。不能把各算法的独立部署成本直接相加，因为本次 campaign 复用了 Cold、生成结果和 Short-MIP cache。

只需导出既存回执的 stage、unit_count、sum_actual_worker_wall_sec，无需重跑。

---

## 四、Track A 升级：批准，但先攻克已经证实的病因

### 4.1 已经能够严格定位：连续分数把二元阈值推过了 1

当前分数是：

$$
S(C,y,e)
=
\max\left\{
\frac{\max_j|y_j-p_j(C)|}{a_b},
\frac{\max_j |e_j-\mu_j(C)|/\sigma_j(C)}{a_c}
\right\}.
$$

见 [track_a_2sp_cflp.py:1295](https://github.com/erzhu419/KG_op/blob/8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8/Bidirectional_Meta_Pruner/src/benchmarks/track_a_2sp_cflp.py#L1295)。

由于 $p_j\in[0,1]$、$y_j\in\{0,1\}$：

$$
\max_j|y_j-p_j|\le1.
$$

而 Primary M120：

$$
a_b\widehat q=1.0338893349>1.
$$

因此：

$$
\widehat q>\frac1{a_b}.
$$

**控制该分位数的见证不可能仅由 binary block 产生，必然涉及 continuous block。**

这比“近替代对使概率靠近 0.5，所以单盒失效”的解释更确定。后者仍是待检验机制；Mixed 具有相同 $\xi=0.03$，且两者还混杂了经济参数和档案规模。

一个合理但尚未证实的推测是：Primary 中 $e\approx\bar e y$，连续回归把开关导致的 $0/\bar e$ 两峰再次计为连续残差，从而重复惩罚了二元模式不确定性。下一次应导出临界校准任务的：

纯文本

`binary_score, continuous_score, controlling_coordinate,
witness_y, witness_e`

来验证这个解释。

### 4.2 二元定位加 LP completion 有严格的保留逻辑

假定正目标值、合法全局下界，以及固定 $y$ 后 LP 可行且最优值可达到。定义：

$$
V_C(y)
=
\min_e\{J_C(y,e):(y,e)\in\mathcal F(C)\},
$$

其中 $J_C$ 包含最优 recourse。

令：

$$
X_r(C)=
\{(y,e)\in\mathcal F(C):J_C(y,e)\le(1+r)v^\star(C)\},
$$

$$
Y_r(C)=\operatorname{proj}_yX_r(C)
=
\{y:V_C(y)\le(1+r)v^\star(C)\}.
$$

对训练后冻结的二元分数 $S_y(C,y)$，定义：

$$
s_y^\star(C)
=
\min_{y\in Y_r(C)}S_y(C,y).
$$

任意经过核验的联合见证：

$$
(y_i,e_i)\in
K_r(C_i)
=
\{(y,e)\in\mathcal F(C_i):
J_{C_i}(y,e)\le(1+r)L_i\}
$$

都给出：

$$
\overline s_i=S_y(C_i,y_i)\ge s_y^\star(C_i).
$$

取：

$$
k=\left\lceil(n_{\mathrm{cal}}+1)(1-\delta_{\mathrm{cut}})\right\rceil,
\qquad
\widehat q=\operatorname{OS}_k(\overline s_1,\ldots,\overline s_n),
$$

在 $k>n$ 时设为 $+\infty$。由于次序统计量的逐坐标单调性：

$$
\widehat q
\ge
\operatorname{OS}_k(s_y^\star(C_1),\ldots,s_y^\star(C_n)).
$$

于是，在冻结分数和任务交换性前提下：

$$
\Pr\{Y_r(C_{\mathrm{new}})\cap R_y(C_{\mathrm{new}})
\neq\varnothing\}
\ge1-\delta_{\mathrm{cut}}.
$$

这也解释了为什么**校准任务间可以自适应分配 witness 计算预算**：需要的是每一个最终分数都保持合法上界，并不要求这些计算出来的代理上界彼此独立。预算选择不能改变分数定义、删除难任务，或让未核验数值冒充见证。

对保留下来的好 $y^\dagger$，完整 LP completion 满足：

$$
V_C(y^\dagger)
\le
J_C(y^\dagger,e^\dagger)
\le
(1+r)v^\star(C).
$$

但必须守住两点：

1. 新域应为
  $$
\widetilde R(C)=
\{(y,e)\in\mathcal F(C):y\in R_y(C)\}.
$$
  **不能删除 continuous score 后，又保留未经新校准的旧 $e$-box。**
2. 存在一个保留的好 $y$，不等于生成器一定抽中它。保留、发现和认证仍是不同事件。

### 4.3 Pair／总开度必须在同一个见证上联合校准

反例非常简单：

$$
Y_r=\{(1,0),(0,1)\},
$$

$$
R_1=\{y:y_1=1\},
\qquad
R_2=\{y:y_2=1\}.
$$

两个区域分别以概率 1 保留一个近优解，但：

$$
Y_r\cap R_1\cap R_2=\varnothing.
$$

**给各区域分配 $\delta$ 再做 union bound 也救不了这个反例，因为它们保护的不是同一个见证。**

正确顺序是：

$$
\boxed{
s^\star(C)
=
\min_{(y,e)\in X_r(C)}
\max\{
S_{\mathrm{ind}}(C,y),
S_{\mathrm{pair}}(C,y),
S_{\mathrm{total}}(C,y)
\}.
}
$$

先在同一个见证上取 max，再对见证取 min，最后只校准一个阈值。

一个可直接实现的构造是：

$$
\mu_p(C)=\sum_{j\in p}p_j(C),
\qquad
\mu_T(C)=\sum_jp_j(C),
$$

$$
S_{\mathrm{pair}}
=
\max_{p\in\mathcal P(C)}
\frac{\left|\sum_{j\in p}y_j-\mu_p(C)\right|}{s_P},
$$

$$
S_{\mathrm{total}}
=
\frac{\left|\sum_jy_j-\mu_T(C)\right|}{s_T}.
$$

其中 $s_P,s_T>0$ 在训练 OOF 数据上冻结，例如固定 90% residual quantile 加预注册正下限。对应区域使用：

$$
\mu_p-\widehat q s_P
\le
\sum_{j\in p}y_j
\le
\mu_p+\widehat q s_P,
$$

$$
\mu_T-\widehat q s_T
\le
\sum_jy_j
\le
\mu_T+\widehat q s_T.
$$

是否出现 pair 至少开一个、恰好开一个，以及总开度区间，由统一校准结果决定。

当前模型具有 unmet-demand slack，**全闭设施仍可通过付出短缺成本保持物理可行**。所以 $y_{2p}+y_{2p+1}\ge1$ 不能直接叫 globally valid cut。

还要补三项纪律：

- pair 集合来自公开实例结构和语义映射，不能依赖未公开生成标签或偶然数组相邻关系；
- 外扩必须同步放宽所有 aggregate rows；$q\to\infty$ 时要真正移除全部学习限制；
- **零单变量 fixing 不再等于零剪枝。**约束 $y_1+y_2=1$ 不固定任何单变量，但删除了一半组合模式。升级后的门禁不能继续只盯 fixing fraction。

### 4.4 我批准的唯一一个有界试验规格

**预算：最多 3 core-hours；保留既定两族，不再调 benchmark 参数。**

| 配置 | 几何 | 目的 |
| --- | --- | --- |
| J | 当前 joint $y,e$ score | 参照 |
| Y | 相同 predictor，仅 binary score | 单独识别 continuous-tail 膨胀 |
| YA | 相同 predictor，binary＋pair＋total 联合 score | 预指定升级候选 |

生成器先使用**现有冻结 L2-Neural 的 $y$ 边际**，丢弃其生成的 $e$，统一做计费 LP completion。暂不重新训练纯离散 CFM。

建议六个诊断臂：

1. 在线 Cold；
2. J Cut-Only；
3. Y Cut-Only；
4. YA Cut-Only；
5. Full-Domain＋同款 $Q_y$＋LPComp warm start；
6. YA＋同款 $Q_y$＋LPComp warm start。

具体参数：

- 原生维数维持 $24/48/32$；
- Primary 用 $60$ 个新 calibration tasks，Mixed 用 $25$ 个；
- 每族 $8$ 个新开发 targets，作为有界筛查；
- reference 单任务上限 60 秒，诊断 arm 共用 30 秒端到端 deadline；
- $K=16$，Short-MIP solver allowance 2 秒，其构建、验证和清理时间全部计入；
- 单线程，固定候选流，随机化 arm 顺序；
- 总预算耗尽时保留未完成项为 unknown／删失，不筛掉任务。

当前已看过的 calibration 和 ID 也可以用于低成本开发检查，但不能继续用它们宣称新选定分数的外推覆盖。

**Logistic／MLP 的裁决：**Logistic 是合理的下一项 classifier 替换；MLP 暂缓。第一轮不要把它们与删除连续分数、增加聚合几何同时更换。概率预测质量和 conformal 有效性是两回事，校准保证并不要求先把 classifier 换得更复杂。

升级进入确认阶段的开发门槛建议为：

- 见证与域语义全部通过；
- YA 确实改变组合域，而非只改变打印阈值；
- 在预指定主族上，相对强同服务基线出现约 **20% 的配对 capped-mean 成本改善**，且另一族没有明显质量损失或严重成本退化；
- 见证、域处理和 LP completion 开销不吃掉在线收益。

这只是筛查阈值，不是 $n=8$ 的显著性证明。若这一轮没有净收益，停止继续雕刻 Track A 参数。

---

## 五、Track A 证书叙事与 Phase 1B 统计协议

### 5.1 三种服务必须分列

| 层级 | 能证明什么 | 不能宣称什么 |
| --- | --- | --- |
| 事后 $T_{K_{0.02}}$ | 根据离线全局 $L_{\mathrm{ref}}$，何时首次产生足够好的可行解 | 算法当时已经知道自己达到 2% |
| 受限域证书＋校准保留 | 在 ID 假设与声明风险下，得到统计意义的全局近优质量保证 | 获得原问题确定性全局 dual bound |
| 全域 primal／dual certificate | 在声明数值容差下满足全局 gap／质量关系 | 可以与更弱服务不加区分地合并统计 |

当前 Mixed 的 $-39.7\%$ 节点结果应称为：

> 在具有集合级近优保留证据的局部化区域内，求解工作量下降。

这有意义，但没有解决原问题全局证明。

### 5.2 可以建立统计全局质量保证，但要正确组合两种误差

设保留事件给出：

$$
v_R^\star\le(1+r_{\mathrm{cut}})v^\star.
$$

受限域 solver 的 gap 使用 incumbent 作分母：

$$
\frac{U_R-L_R}{U_R}\le\epsilon_R<1.
$$

则：

$$
U_R
\le
\frac{v_R^\star}{1-\epsilon_R}
\le
\frac{1+r_{\mathrm{cut}}}{1-\epsilon_R}v^\star.
$$

所以，在校准保留概率下，有：

$$
\boxed{
r_{\mathrm{total}}
=
\frac{1+r_{\mathrm{cut}}}{1-\epsilon_R}-1.
}
$$

当前 $r_{\mathrm{cut}}=0.02$、$\epsilon_R=10^{-4}$ 对应：

$$
r_{\mathrm{total}}\approx2.0102\%.
$$

如果预注册总质量为 2%，并选择 $r_{\mathrm{cut}}=1\%$，则应要求：

$$
\epsilon_R
\le
1-\frac{1.01}{1.02}
=
0.00980392.
$$

上述推导要求正目标、合法界，并单独处理数值容差。它不把 restricted bound 变成 global bound。

这也暴露了当前比较的重要缺口：Mixed Cold 的 **全局 2% 认证时间中位数约为 5.194 秒**，当前 Bi 受限域求解完成约为 **21.168 秒**。拿后者与 Cold 求到 $10^{-4}$ 的 26.161 秒比较，不能回答“谁更早知道解已足够好”。

Phase 1B 应同时记录：

$$
T_K,\qquad
T_{\mathrm{stat\text{-}quality}},\qquad
T_{\mathrm{global\text{-}cert}}.
$$

### 5.3 回本公式必须绑定服务契约

对预先声明的服务 $\mathcal C$，定义：

$$
N_{\mathrm{BE}}^{\mathcal C}
=
\left\lceil
\frac{\Delta C_{\mathrm{offline}}}
{\mathbb E[C_{\mathrm{base}}^{\mathcal C}]
-
 \mathbb E[C_{\mathrm{new}}^{\mathcal C}]}
\right\rceil,
$$

前提是质量、风险、成功率要求满足，且分母为正。

至少分列：

- $N_{\mathrm{BE}}^{K}$：同一 $K_r$ 和发现预算；
- $N_{\mathrm{BE}}^{R}$：同一限制域求解服务；
- $N_{\mathrm{BE}}^{\mathrm{global}}$：同一全局证书服务；
- 若采用上述组合保证，再独立定义统计质量服务。

本轮 Mixed 的 witness break-even $=5$ 可以保留为**开发点估计**，不能当已确认经济性。它需要随机化后的配对节约及不确定性区间。

### 5.4 Phase 1B 的具体执行设计

**独立样本单位。**144 是 target×configuration 单元。当前只有 16 Primary ID、对应的 16 paired OOD、16 Mixed ID，共 32 个独立基础网络。1776 arm observations 不等于 1776 个独立目标。

**样本量。**建议两个确认族各取 **72 个新 targets**，并至少做 **4 组独立外层档案重抽**。共享 targets 的跨模型／跨档案结果要按目标及档案结构分析，不能机械累加样本量；4 个档案主要用于检查稳定性，不足以精确估计整个档案分布的尾部风险。

关于覆盖，必须区分两个目标：

- 检查结果与名义风险一致；
- 经验上证明实际失败率严格低于 5%。

例如：

16/16\text{ 成功的单侧95%下界}=0.05^{1/16}=0.8293,60/60\text{ 成功的单侧95%下界}=0.9513.

两个 family 各按 $\alpha=0.025$ 处理，零失败需要至少 72 个任务才能给出相应下界。**但不能把“72 个必须零失败”当作一个名义 5% 方法应轻松通过的门禁。**

若真要有功效地证明失败率低于 5%，需要预设余量。以固定模型下 iid targets、单族检验水平 0.025 为例：

- 真实失败率若为 1%，$n=142$、至多 2 次失败的拒绝域，功效约 82.9%；
- 真实失败率若为 2%，约需 $n=312$、至多 8 次失败，功效约 82.3%。

这说明 $n\ge60$ 是确认设计起点，不是万能样本量。

**性能主端点。**建议主分析采用：

$$
Y_{a,i}(\tau)=\min\{T_{K,a,i},\tau\},
$$

其中未命中记为 $\tau$，并单列命中率。主 horizon 可设 30 秒，60 秒作为预注册敏感性分析。主要效应是同目标配对均值差；中位数比和配对 log-ratio作为补充。

**随机化必须包括在线 Cold。**当前 Cold 复用了 Stage 1 记录，而 learned arms 在 Stage 3 顺序执行。Phase 1B 要在同目标 block 中重新执行在线 Cold，并对所有比较臂随机化或平衡顺序。离线 $L/U_{\mathrm{ref}}$ 仍独立保留用于评分。

**主要比较不宜膨胀。**预注册三个核心检验即可：

1. YA＋$Q_y$＋LPComp vs Full-Domain＋相同 $Q_y$＋LPComp；
2. YA＋$Q_y$＋LPComp vs YA Cut-Only；
3. 真正动态版本 vs 静态 YA＋$Q_y$ 组合。

对这一固定检验族做 Holm 校正。外部强基线另列，不拿几十个次要比较挑最漂亮的结果。

**OOD 门禁。**保留当前 demand stress 作为 easy-backstop 切片，再增加一个初始区域确实有约束力的预注册偏移。可预设发现 RMST 开销上界 10%、成功率非劣界 5 个百分点，并要求区间支持；不能用 $p>0.05$ 宣称非劣。

单调外扩只能继承初始 ID 保留事件；OOD 没有交换性时，应依赖受保护 $B_0$ 与真实全域恢复记录，而非继续套 ID coverage 标签。

---

## 六、Track B／C：批准并行，但优先级不同

### 6.1 建议的资源顺序

| 工作 | 第一阶段预算建议 | 首要目标 |
| --- | --- | --- |
| Track A 定向几何试验 | ≤3 core-hours | 回答连续分数污染与聚合几何净价值 |
| Track B 原型与残余检验 | ≤10 core-hours | 判断完整前作之后是否仍有新增价值 |
| Track C 可行性微门禁 | ≤2 core-hours | 确认参数化、可行域和上下文价值可测 |
| Track C 完整开发诊断 | 微门禁通过后再放 ≤8 core-hours | 检验通用生成与局部化在无廉价 LP 消元结构下的作用 |

这些是建议的停止上限，不是对运行完成时间的承诺。既定 L1/L2-Analytic/L2-Neural 和 $M_{\mathrm{src}}\in\{8,20,50,120\}$ 诊断范围保留；可先用 M20／M120 做接线与机制检查，再补 M8／M50。

### 6.2 Track B：最高优先级是超过真实 Paper 1

你们 [03 研究计划](https://github.com/erzhu419/KG_op/blob/361dbbdb09de2b923761d11a15f66711d86214be/Bidirectional_Meta_Pruner/03_research_plan_and_experiments.md) 已经正确列出了排除范围和完整前作基线。执行时需要落实到以下程度。

**实例隔离：**使用实例／网络配置／场景生成协议 hash 排除 Paper 1 暴露池。不能只给同一已反复调试的实例换一个随机种子，就称独立确认。新源档案也必须独立。

**强基线完整：**

- 同 $\psi$ 的 CA-TS；
- 完整 warm Cascade KG；
- 其在线拟合、Mallows 收缩、模板退出和方差回退；
- matched Model B 二项似然；
- 相同总源档案预算，以及相同训练子集两个公平视角。

**残余表必须保留：**

$$
\text{完整前作},\quad
\text{前作}+R,\quad
\text{前作}+Q,\quad
\text{前作}+\text{静态}(R,Q),\quad
\text{前作}+\text{联合更新}(R,Q).
$$

如果提升只存在于削弱前作后的 Static-Prior 对照，Track B 没有独立发表价值。

**认证纪律：**

- 自适应选候选后，终端认证使用适当独立样本或条件有效检验；
- 所有方法共用验证风险账本；
- NOT_CERTIFIED 不能转成 INFEASIBLE；
- $\delta_{\mathrm{cut}}$、$\delta_{\mathrm{verify}}$ 和源见证误差分别报告；
- 若要宣称联合成功概率 95%，必须分配总体风险，不能把两个各 5% 的失败预算直接称为联合 95%。

**没有全局真值时：**冻结 reference algorithm、budget 和质量集合，明确叫 reference-quality retention。不能把有限预算模拟搜索所得解集称为真正的全局 $\varepsilon$-最优集。

建议先做 8 个 ID＋8 个预注册 OOD 开发目标。开发门禁是：在相同信息、风险和预算下，相对 **较强的完整 CA-TS／warm KG** 出现约 20% 的 capped-time 改善，或预先指定的认证质量改善，且完整成本仍有优势。

若没有残余收益，保留负结果并停止扩大 B；不能削弱 $\psi$ 或前作适应模块来制造胜出。

### 6.3 Track C：先选一个上下文确实改变好解位置的族

我建议从 **参数化 constrained rover trajectory** 入手。SCBO 的原始研究及补充材料提供了高维 constrained BO 和 60 维 rover/B-spline 轨迹基准，可作为公开结构起点。[proceedings.mlr.press](https://proceedings.mlr.press/v130/eriksson21a.html?utm_source=chatgpt.com)

具体建议：

- 上下文包含起终点、障碍布局、代价场和任务限制；
- 首轮只锁定一个原生维数；
- 如果固定 30 个二维控制点中的首末点，实际自由维数是 56，应诚实报告；
- 已知端点约束通过显式参数化处理，避免让随机采样面对零测度等式可行集；
- 优化器不访问内部梯度或隐藏最优解；
- 没有真全局最优时返回 NOT_AVAILABLE，使用冻结参考质量和可行性指标。

初始微门禁可以用 8 个开发任务、每任务 200 次联合 objective/constraint 查询，先检查 Sobol／SCBO 是否全败或全胜、上下文是否真正改变优解。通过后再冻结较大的统一查询预算，例如 500 次，并把模型拟合 CPU 时间纳入总成本。

强对照至少包括：

- Sobol／随机搜索；
- 最近上下文解＋相同 repair；
- 无上下文生成器；
- SCBO；
- 完整静态组合与实际动态组合。

**shuffled-context 负对照应这样做：**

1. 在训练阶段打乱 context—solution 对应关系，重新拟合；
2. 用该冻结坏模型重新校准；
3. 在真实目标任务上测试，oracle 仍属于真实任务；
4. 保持预算、模型容量和上下文边际分布一致。

仅在测试时塞入错误 context，是刻意构造的 OOD；除非校准也采用相同扰动机制，否则不能要求它保持名义共形覆盖。

若 contextual 与 shuffled／unconditional 表现相同，就没有上下文迁移证据。该结果应触发收缩主张，而不是再加几个随机种子继续寻找差异。

---

## 七、OR 战略裁决：保留什么，停止宣称什么

**值得继续投入的核心有三个：**

1. 集合级见证比保护单个代表最优解更符合组合优化的多解结构；
2. witness 上界支配允许计算预算自适应分配，同时保持保留保证；
3. 当前失败已经定位到可检验的结构原因：连续块污染二元阈值，以及单坐标几何表达不了组合替代关系。

**当前尚未跨过的 OR 门槛也很明确：**

- 还没有证明真实在线双向更新超过静态组合；
- 还没有证明 OOD 退火在有害局部化之后发挥作用；
- 还没有证明在完整前作和 LPComp 等强结构性基线之后仍有足够残余价值；
- 还没有把成本改善统一到可比较的质量与证书服务。

这尤其重要，因为“预测整数变量、固定或缩减 MILP 后搜索”已经是 ConPaS 等工作的明确主题；二元生成加 LP completion 本身不足以构成新的 OR 主贡献。[proceedings.mlr.press](https://proceedings.mlr.press/v235/huang24f.html?utm_source=chatgpt.com)

同样，2026 年 Clarke–Stellato 的工作已经直接研究用 conformal prediction 控制混合整数优化的提前停止与质量保证。你们需要清楚区别**近优集合局部化、见证计算治理、结构性组合几何和闭环增量价值**，不能把一个标准的误差组合不等式作为整篇论文的新理论中心。[arxiv.org](https://arxiv.org/abs/2602.01476?utm_source=chatgpt.com)

**下一个提交应完成的工作已经足够具体：**

1. 修复候选流配对、域签名保护、证书对应的 break-even、LPComp 数值 gate 和统一 deadline；
2. 从现有回执导出精简逐目标表与实际执行成本，发布修正后的派生 summary，保留原始科学数据；
3. 将本轮叙事改为“静态局部化与条件生成的开发诊断”，准确报告 LPComp 首次命中与完整批次时间；
4. 执行一次 ≤3 core-hours 的二元／聚合几何试验；
5. 同时推进 B 的完整前作残余检验和 C 的小规模上下文门禁；
6. 上述结果与方法冻结后，再进入新 calibration、新 test 和随机化执行的 Phase 1B。

**本轮不需要 needs_redesign。但它已经明确告诉你们：继续增加神经网络复杂度或 benchmark 表格，不能替代对“联合机制究竟增加了什么”的直接证明。**
