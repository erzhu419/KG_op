# Round-6 Verdict：`needs_targeted_fix`

**R5-1、R5-2 正式签收为 RESOLVED；R5-3 为 PARTIAL。我目前不签发对 89cc1797 / f231abee 这一精确快照的 Phase 1B 启动授权。**

本轮限定审计范围内，**未发现剩余 P0；确认了 3 项执行阻断 P1**，全部位于新运行器的结果保存、异常计费与调度结算连接处。原子预算内状态恢复、完整六秒 $B_0$ 预约、十臂映射、档案权限隔离、随机顺序、OOD 标记和冻结检验协议均已通过核查。

这次需要补的是有限的执行连接，不涉及新的科学方向、几何筛选或集群预实验。

## 一、审计对象与证据边界

我按不可变提交核查了代码及回执，确认以下绑定关系：

| 项目 | 本轮核查结果 |
| --- | --- |
| 执行源码 | 89cc17972cf0cd04427e75ee0a19833f5d3f3455 |
| 回执及 handoff | f231abee58cc4a4764e76ce17266459860ba1001 |
| 6A → 6B | 仅启动绑定回执和 handoff 变化，相关执行源码一致 |
| 12 个核心模块 | 文件 SHA-256 全部与回执一致 |
| 启动回执 | 25,152 B；文件哈希 bd05fe821f7ea976d5fc4cdfcbc56cc67022417c8988ebb6e983f7b9fe691ce9 |
| 历史科学 manifest | 57,548 B；文件哈希仍为 c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5 |
| 科学 manifest 内容哈希 | 仍为 3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b |
| Paper 1 隔离 | 本轮提交变更限定于 Bidirectional_Meta_Pruner/ |

依据为固定提交中的[启动绑定回执](https://github.com/erzhu419/KG_op/blob/f231abee58cc4a4764e76ce17266459860ba1001/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_launch_binding.json)及[历史科学 manifest](https://github.com/erzhu419/KG_op/blob/f231abee58cc4a4764e76ce17266459860ba1001/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_frozen_manifest.json)。

**验证边界：**作者报告的 114/114 pytest PASSED 我保留为作者测试证据，本轮没有完整重跑该测试集或真实 HiGHS 集群求解。我独立完成了源码核查、文件哈希核对、队列与统计函数重算，以及针对执行边界的原函数 AST 模拟时钟和故障注入复验。**本轮没有新增科学集群计算。**

---

## 二、R5-1、R5-2、R5-3 的正式状态

| 检查项 | 状态 | 正式裁决 |
| --- | --- | --- |
| **R5-1：完整预算内 solver snapshot** | **RESOLVED** | 两个旧反例均关闭；迟到 primal、dual、subject、optimal 状态没有再进入合法在线状态 |
| **R5-2：完整六秒 $B_0$ 与统一截止时刻** | **RESOLVED** | 四个保护臂使用严格预约检查；预约失败撤销服务信用；迟到候选拒收 |
| **R5-3：可审计十臂运行器、实时预算门禁与启动绑定** | **PARTIAL** | 科学执行和绑定通过；证书证据落盘、失败回执接入门禁、异常成本结算仍有缺口 |

### 2.1 R5-1：正式关闭

当前实现按预算内快照恢复完整状态，包含 subject、primal、dual 及其可用时刻；迟到返回时重新计算 gap，并限制 optimal 的保留条件。关键实现位于 [track_a_phase1a_adapter.py:1648–1797](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/src/benchmarks/track_a_phase1a_adapter.py#L1648-L1797)。

我对原函数进行的确定性复验结果如下：

| 场景 | 实际返回 |
| --- | --- |
| 预算内 $A,\ U=100,\ L=99.5$；迟到 $B\ne A,\ U=100,\ L=99.8$ | 返回 **A、100、99.5、gap $=0.005$、`time_limit`**；pool 中没有 B；合法预算内证书保留 |
| 预算内 $A,\ U=100,\ L=80$；迟到 $B,\ U=L=90,\ \text{optimal}$ | 返回 **A、100、80、gap $=0.2$、`time_limit`**；不产生 statistical/global certificate |
| 预算内已经证明 $U=100,\ L=99.995$，之后 teardown 迟到 | 保留预算内的合法最优性结果，拒绝迟到 subject 替换 |

下游动态协议也检查 bound 和反馈候选的可用时刻；跳过后续 epoch 不再仅依赖未经时间约束的 status == "optimal"。见 [tracka_dynamic_protocol.py:1914–2018](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L1914-L2018)。

**R5-1 不需要再追加科学验证。**

### 2.2 R5-2：正式关闭

当前预约条件是严格的

$$
t_{B_0,\mathrm{start}}+6.0\le D_{\mathrm{arm}},
$$

学习工作截止为固定的

$$
D_{\mathrm{learn,work}}
=
D_{\mathrm{learn}}-0.50
=
t_{\mathrm{arm},0}+23.50.
$$

原函数定点复验确认：

- 24.2s 才进入 $B_0$：预约失败，不调用补救 solver，不保留交付信用。
- 23.9s 进入 $B_0$：获得完整六秒，截止为 29.9s。
- 超过截止时刻一个 ULP 的候选或预约：严格拒绝。
- 30s 后到达的更优候选：不能替换合法的预算内输出。
- 四个保护臂均使用上述边界。

关键实现见 [tracka_dynamic_protocol.py:1172–1309](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L1172-L1309)。新运行器还在 budget_contract_failed 时统一撤销 statistical/global 服务信用，见 [run_phase1b_tracka_cluster.py:1778–1808](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L1778-L1808)。

**R5-2 不需要再追加科学验证。**

### 2.3 R5-3 已经通过的部分

以下内容可以正式保留为已关闭项：

| 子项 | 核查结论 |
| --- | --- |
| 十臂实际调用 | 十个 canonical arm 均有实际执行分支 |
| train60 / cal60 / Q120 隔离 | 60/60 bundle 与 Q120 独立 artifact；Q120 不进入校准型臂 |
| 队列 | $2\times4\times72\times2\times10=11{,}520$ 个唯一 arm-run key；输出路径无碰撞 |
| 随机顺序 | 1,152 个 block；`Online-Cold` 在全部十个位置出现，直方图与回执一致 |
| 外生创新流 | 各臂独立实例化 stream，匹配外生创新种子 |
| ID/OOD | OOD 或未知 slice 不能显式提升为 exchangeable ID；OOD statistical service 标记为不适用 |
| 主检验 | 冻结的单侧 Welch–Satterthwaite → IUT → 三项 Holm 实现一致；bootstrap 仅用于次级 CI |
| 绑定与预算 primitive | 12 模块哈希一致；130h 上限校验及 flock 事务保护存在 |

独立重算得到的两个 canonical 哈希与回执完全一致：

纯文本

`keys:
0985b824adbfe1cd5472148bf931250da3c4e92aab93763b529ec82fbe36dbf0

plan:
499779483aa5d44785efada726a9a53ae2acc7cd205af9e03179973a8a1092bb`

这些通过项的源码依据包括 [artifact loader:808–863](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L808-L863)、[十臂调用:1631–1776](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L1631-L1776)、[冻结检验:1906–2160](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L1906-L2160)。

---

## 三、剩余的 3 项执行阻断 P1

## R6-P1-1：保存了证书结论，却丢弃了已经生成的证书证据

**精确位置：**

- [experiments/run_phase1b_tracka_cluster.py:1837–1896](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L1837-L1896)：`execute_single_phase1b_arm` 手工构造精简返回字典。
- [同文件:2717–2734](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2717-L2734)：该精简字典作为 arm 结果直接落盘。
- 另写的 block receipt 只保留数量、顺序和耗时，没有补存证书证据。

动态协议已经在内存中生成：

- bound_ledger_audit；
- epoch_summaries；
- stat_cert_epoch、`stat_cert_bound_scope`；
- output_t_available_rel_sec；
- incumbent_events。

其中 bound_ledger_audit 已包含域签名、epoch、bound scope、$U,L,t_{\mathrm{cert}}$ 和失效记录，见 [tracka_dynamic_protocol.py:860–905](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L860-L905)；这些字段确实由在线臂返回，见 [同文件:2130–2194](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L2130-L2194)。

**但新 wrapper 没有把它们保存下来。**Cold、Q60/Q120、Cut 的 achieved_primal_U / achieved_dual_L / actual_gap / bound_scope 也被同一个投影丢弃。

### 可复现结果

对精确源码的 wrapper 与 block 写入路径注入一条已有格式的动态证书：

$$
\mathrm{epoch}=1,\quad R=\texttt{R\_E1},\quad
U=100,\quad L=99.5,\quad t_{\mathrm{cert}}=12.
$$

实际保存结果为：

| 字段 | 是否保存 |
| --- | --- |
| T_stat_2pct = 12.0 | 是 |
| delivered_stat_2pct = true | 是 |
| 证书所用 $L=99.5$ | 否 |
| 域签名 R_E1 | 否 |
| bound_ledger_audit | 否 |
| 证书 epoch / scope | 否 |
| 输出可用时刻与 incumbent 时间事件 | 否 |

**这会使确认批次结束后无法凭落盘结果复核：该交付使用了哪个域、哪个 epoch、哪对上下界，以及何时成立。**尤其是依赖限时 solver 和在线反馈的动态路径，不能仅凭静态种子零重算恢复。

该缺陷影响运行后审计能力；它本身不证明当前内存中的证书计算错误。

### 最小修补要求

在 per-arm JSON 中增加一个紧凑的 execution_audit，直接保存已有的、可 JSON 化的证据：

纯文本

`bound_ledger_audit
epoch_summaries                 # 或其 epoch / 域签名 / q 的紧凑子集
domain_signature_hash
achieved_primal_U
achieved_dual_L
actual_gap
bound_scope
stat_cert_epoch
stat_cert_bound_scope
output_t_available_rel_sec
incumbent_events`

按臂适用性保存；无需序列化 bound_ledger、`region_tracker` 等 Python 对象。

**验收只需一个落盘往返测试：**给真实 wrapper 注入已知证书，经过真实 block 写入函数，再读回 JSON，验证 $U,L,\mathrm{scope},\mathrm{epoch},\mathrm{domain},t_{\mathrm{cert}}$ 保留。该测试不需要科学求解。

---

## R6-P1-2：worker 失败事件尚未接入 admission gate

**精确位置：**

- [experiments/dispatch_phase1b_tracka.py:296–301](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L296-L301)：只检查 ledger 中的 budget_contract_failures_seen。
- [同文件:369–409](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L369-L409)：该计数依赖 settle_reservation 的调用参数更新。
- [同文件:803–814、852–859](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L803-L859)：CLI 人工传入失败数，默认值为 0。
- [同文件:731–799](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L731-L799)：新 submit 不读取 worker 回执，也不强制此前批次已核验结算。

因此，当前实现成立的是：

> **失败数已经人工登记到 ledger 后，拒绝新 admission。**

handoff §3.4 所声称的“任何 budget_contract_failed 事件立即停止进一步 admission”，尚未由实际执行链实现。

### 我执行的确定性反例

使用原始 Phase1BAdmissionGate：

1. 预留一个批次。
2. 创建真实格式的失败回执，含 n_budget_contract_failed = 1。
3. 尝试新 admission。
4. 再以 status="failed_health_gate" 结算旧批次，但不另行传入失败数。
5. 再次申请新 reservation。

实际结果：

JSON

`{
  "worker_receipt_n_budget_contract_failed": 1,
  "new_admission_before_receipt_ingestion": true,
  "after_manual_failed_status_settle": {
    "admitted_next": "stage3_b",
    "budget_contract_failures_seen": 0
  }
}`

现有测试直接向 settle_reservation 注入 n_budget_contract_failures=1，证明了 gate 的内部条件分支，未覆盖 worker receipt → gate 的连接。见 [test_round6_phase1b_runner_and_binding.py:443–457](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/tests/test_round6_phase1b_runner_and_binding.py#L443-L457)。

### 最小修补要求

任选一个明确实现：

1. **强制 receipt barrier：**新批次 admission 前，完成上一批次回执核验；从回执读取失败数和费用。证据不完整时保留 reservation，拒绝越过该 barrier。
2. **持久化 failure latch：**worker 发现 budget failure 后写入 run-scoped latch；每次 admission 在锁内读取，发现失败立即拒绝。

检查针对**下一次 admission**，无需追溯取消已获准的任务。

**验收：**先产生含失败标记的真实格式 worker receipt，再调用真实 submit/admission 路径；必须在 scheduler 调用前拒绝。测试不能手动把失败数注入 gate 来代替这条连接。

---

## R6-P1-3：异常路径仍将已消耗工作记为零，130h 汇总未使用完整结算口径

**精确位置：**

- [experiments/run_phase1b_tracka_cluster.py:2272–2284](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2272-L2284)：Stage 1 archive 异常返回 0.0 耗时。
- [同文件:2333–2345](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2333-L2345)：target-reference 异常路径同样返回零。
- [同文件:2779–2795](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2779-L2795)：Stage 3 block 异常返回 (idx, 0.0, 0, error)，连已经发生的 budget-failure 数也可能随异常路径归零。
- [同文件:2871–2889、2983–3012](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2871-L3012)：总成本及 within_130_core_hour_cap 使用已保存 item/arm 的耗时之和，没有与完整调度结算 ledger 对账。

### 我执行的确定性反例

抽取原始 cmd_stage3_eval_shard，令一个 worker 模拟消耗 12.0s 后抛出异常。实际产生：

JSON

`{
  "status": "failed_health_gate",
  "n_failures": 1,
  "sum_arm_observed_wall_sec": 0.0,
  "sum_arm_core_hours": 0.0,
  "shard_wall_sec": 12.0
}`

这里需要准确区分：**`shard_wall_sec` 还在，计时并非全部丢失；但用于累计的 sum_arm_core_hours 将失败工作记成了零。**当前自动汇总又没有消费完整 shard／调度费用，因此不能据此确认“失败费用始终保留、130h 门禁已经完整闭环”。

### 最小修补要求

- 在 worker 入口记录时间，异常路径保留实际消耗与已知失败状态；用 finally 或等价结构形成失败回执。
- 结算时选择一个明确且完整的口径：实际 worker 占用时间之和，或调度器分配核数乘占用 wall 的保守口径。启动、teardown 和失败工作均应进入费用；避免与成功 arm 耗时重复计费。
- within_130_core_hour_cap 应来自完整结算账，或经过与该账一致性核验后给出。现有成功结果耗时之和可以保留，但应标为计算子总额。
- 回执缺失时保留 reservation；不能用零费用释放预算。

对应预算不变量应保持为：

$$
H_{\mathrm{settled}}
+
H_{\mathrm{outstanding}}
+
H_{\mathrm{new}}
+
H_{\mathrm{remaining\ buffer}}
\le 130.0,
$$

其中 $H_{\mathrm{settled}}$ 必须包含失败和超时工作的实际计费。

**验收：**注入“单 worker 已消耗 12 秒后失败”，确认累计费用至少保留该 $12/3600$ core-hours，异常记录不被删除，随后 admission 使用更新后的账。

---

## 四、关闭本轮的最小、有限清单

这三项可合并为一次小型“回执保存与结算连接”修补。下一次签字只需要以下证据：

| 必须完成 | 充分验收证据 |
| --- | --- |
| 保存已有证书、域、epoch 和时间证据 | 一次真实 wrapper → block 写入 → JSON 读回的确定性测试 |
| 将 worker 失败接入 admission | 一次真实格式失败回执 → 新 admission 在 scheduler 调用前被拒绝的测试 |
| 异常成本进入完整结算账 | 一次消耗 12 秒后失败的模拟测试，费用不归零，结算与预算检查一致 |
| 更新执行绑定 | 新代码提交、新模块哈希、新 launch-binding；历史科学 manifest 哈希保持不变 |

**R5-1、R5-2 的签收保持有效。**YA、十臂、1,104 个新种子、72 个目标、四个外层档案、主动 OOD、冻结检验和 130h 上限均可按原方案保留。上述修补无需重新筛选，也无需新增 Track A/B/C 科学计算。

我与 Tier-1“零剩余 P0/P1”的分歧，具体限于上述三条跨模块执行路径。当前测试通过情况与这些反例可以同时成立，因为已有测试主要验证了内部函数条件，尚未覆盖全部保存与结算连接。

## 五、Dual-Model Convergence

YAML

`round: 6

audited_code_commit: 89cc17972cf0cd04427e75ee0a19833f5d3f3455
audited_receipt_commit: f231abee58cc4a4764e76ce17266459860ba1001

R5_1: RESOLVED
R5_2: RESOLVED
R5_3: PARTIAL

remaining_P0: 0
remaining_execution_blocking_P1: 3

verdict: needs_targeted_fix
phase1b_launch_authorized: false

new_direction_proposed: false
disagreement_status: unresolved
goal_achieved: false`

disagreement_status: unresolved 指上述可复现的保存、失败传播与费用结算缺口；`goal_achieved: false` 指本轮尚未达到对该精确执行快照签发 phase1b_go 的条件。
