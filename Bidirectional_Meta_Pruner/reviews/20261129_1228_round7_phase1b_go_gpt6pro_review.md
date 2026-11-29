# Round-7 最终裁决：`phase1b_go`

**正式签字放行：`phase1b_launch_authorized: true`。**

固定执行快照 **c97c89ae** 与绑定回执提交 **0819d090** 已满足 Round 6 §4 的启动验收要求。**`R6-P1-1`、`R6-P1-2`、`R6-P1-3` 全部关闭，整体 R5-3 正式转为 RESOLVED。**可以按已冻结的科学 manifest，在 **node001–node006** 启动 **总预算不超过 130.0 core-hours** 的 Track A Phase 1B 确认批次。

本轮审计范围内，**剩余 P0 为 0，执行阻断 P1 为 0**。另发现一项可在汇总阶段零科学重算修正的账本舍入问题，归为 **非阻断 P2**，不作为启动前置条件。

---

## 一、逐项签收结果

| 检查项 | 最终状态 | 签收依据 |
| --- | --- | --- |
| **R6-P1-1：证书证据落盘** | **RESOLVED** | 真实 wrapper → block writer → JSON 读回路径保留域、epoch、上下界、证书时间和输出可用时间 |
| **R6-P1-2：失败回执接入 admission** | **RESOLVED** | 逐臂即时 latch、异常后失败保留、远端回执同步、锁内 ingestion 和 scheduler 调用前拒绝均已接通 |
| **R6-P1-3：异常费用与完整结算** | **RESOLVED** | 四类 worker 的异常耗时进入 billable receipt；真实 receipt-driven settlement 扣费；最终汇总要求完整结算与阶段覆盖 |
| **整体 R5-3** | **RESOLVED** | 十臂科学执行、启动绑定、审计证据、失败传播和费用结算已形成完整执行链 |
| **此前 R5-1 / R5-2** | **维持 RESOLVED** | 对应核心模块字节未变，不重新开启已签收事项 |

### 固定快照与绑定核验

我通过 GitHub 固定提交取得本轮变更文件，核对了 Git blob 标识及文件 SHA-256，并确认：

- **7A → 7B 仅变更启动绑定回执和 handoff，执行源码一致。**
- 12 个核心模块与更新回执 **12/12 一致**。
- 相比 Round 6，仅两个核心模块发生变化：
  - run_phase1b_tracka_cluster.py：`51dc8bdcbe8165f719af80075243d66bb0b6a2aa2046f152f99b52e6b97e8b5e`
  - dispatch_phase1b_tracka.py：`bcce01c6aae79ee31b460743ac0443321f1c1b01438e1aa210ee79637a940bb5`
- 其余十个核心模块及历史科学 manifest 均保持字节一致。
- 本轮提交变更限定于 Bidirectional_Meta_Pruner/。

绑定校验结果如下，均与[固定提交中的 launch-binding](https://github.com/erzhu419/KG_op/blob/0819d09088171e6bb05f04e0a19382b2fde7a188/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_launch_binding.json)一致：

| 对象 | 独立核验值 |
| --- | --- |
| Launch-binding 文件 SHA-256 | a95a73bd9255d31ef5e875297964174ea94c132ea47bf354dab04bdff67fb5b9 |
| Launch-binding body SHA-256 | 0812275cc13c95adbc5be9bb6850974bb7ce5fe06f4bd6a43e4d1f579cda1537 |
| 12 模块组合 SHA-256 | 3908f661ab952253ea63a2ec996382a60b46898a3e8874dde98fc669870be5de |
| 历史科学 manifest 文件 SHA-256 | c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5 |

---

## 二、三条旧反例的实际关闭证据

### 2.1 R6-P1-1：证书结论与支撑证据现在一起落盘

新 wrapper 构造 execution_audit，将其纳入实际返回记录；block writer 写入的就是包含该字段的记录。关键连接位于：

- [run_phase1b_tracka_cluster.py:1859–1925](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L1859-L1925)：构造并保留审计字段。
- [同文件:1931–2189](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L1931-L2189)：epoch 投影、上下界、域及独立的 stat/global provenance。
- [同文件:3157–3174](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3157-L3174)：真实 wrapper 调用与 arm JSON 写入。

我使用精确源码原函数进行确定性往返复验，仅替换在线求解和最小实例／artifact 构造。**Dynamic、Cold、Cut 三臂均通过真实序列化与严格 JSON 读回。**

上一轮的动态证书反例：

$$
\mathrm{epoch}=1,\quad
R=\texttt{R\_E1},\quad
U=100,\quad L=99.5,\quad
\mathrm{gap}=0.005,\quad
t_{\mathrm{cert}}=12
$$

现在读回后仍完整保留。此外，输出可用时间 11.8s、incumbent 时间事件、旧域失效记录，以及真实 epoch 中的 milp_primal_U / milp_dual_L / milp_actual_gap / milp_bound_scope 均未丢失。

两个必要负例也通过：

| 负例 | 实际结果 |
| --- | --- |
| 只有 global certificate | 不生成虚假的 statistical provenance；stat 时间保持不可用 |
| budget_contract_failed=True | 撤销两类交付信用，同时保留原始历史审计证据及撤销标记 |

**签收：已有证书证据的保存缺口已经关闭。无需追加完整生成轨迹或新的科学测试。**

### 2.2 R6-P1-2：失败现在能够沿实际调度路径阻止新 admission

本轮已实现完整连接：

1. arm 返回 budget failure，**继续下一臂之前即写入 latch**。
2. 后续臂异常时，`finally` 保存 partial block receipt，并保留先前失败数。
3. dispatcher 默认入口先取得远端回执。
4. 实际 admission 在 ledger 锁内执行 reload → ingestion → 检查。
5. 拒绝发生在调用 scheduler 之前。

源码依据为 [runner:3175–3229](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3175-L3229)、[dispatcher:345–549](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L345-L549)及[默认生产入口:1160–1175](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L1160-L1175)。

独立复验覆盖了实际入口，而不只是直接修改 gate 内部计数：

| 场景 | 实际结果 |
| --- | --- |
| 第一臂 budget failure，第二臂随即抛出异常 | 第二臂开始前 latch 已存在；block 和 shard 均保留失败数 |
| 上述真实 worker 回执进入 submit-stage3 | admission 被拒绝；**scheduler 调用数为 0** |
| 仅以 status="failed_health_gate" 结算，未显式传失败数 | 后续 admission 被拒绝 |
| 默认 CLI 经模拟 SSH/rsync 取得远端失败 latch | admission 被拒绝；scheduler 调用数为 0 |
| 远端目录存在，但 rsync 返回 23 | 同步失败后拒绝继续；scheduler 调用数为 0 |

其中远端同步的关闭式失败处理见 [dispatch_phase1b_tracka.py:932–983](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L932-L983)。

**签收：上一轮“失败已发生，但 gate 仍需人工注入失败数才知道”的缺口已经关闭。**

### 2.3 R6-P1-3：失败费用进入实际结算，并影响后续预算

四类 worker 均保留实际异常耗时。计费采用：

$$
H_s
=
\frac{
\max\!\left(
W_{\mathrm{completed}}+W_{\mathrm{failed}},
\,m_sT_s
\right)
}{3600},
$$

其中 $m_s$ 为该 shard 的计费 worker 数，$T_s$ 为 shard wall time。取最大值避免将已经包含于 shard 占用时间的成功工作重复相加。Stage 3 的 partial block 通过专用异常携带回执，先前发生的 budget failure 不再因后续异常清零。见 [run_phase1b_tracka_cluster.py:3234–3365](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3234-L3365)。

独立注入“工作开始后 12 秒异常”，再使用真实 dispatcher 类进行回执结算：

| Worker 类型 | 保留并结算的失败费用 | 之后申请 129.999h | 之后申请 129.99h |
| --- | --- | --- | --- |
| Stage 1 archive | $12/3600=0.0033333333$h | 拒绝 | 接受 |
| Stage 1 target reference | 同上 | 拒绝 | 接受 |
| Stage 2 fit/cal | 同上 | 拒绝 | 接受 |
| Stage 3 evaluation | 同上 | 拒绝 | 接受 |

这确认了**失败费用不仅写在回执里，还真正扣除了下一次 admission 的可用余额**。

结算函数也已检查 receipt 存在性、stage、强制区间、区间重叠、覆盖数量及跨 reservation 复用；检查失败时保留 active reservation。见 [dispatch_phase1b_tracka.py:599–780](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L599-L780)。

最终 aggregate 的隔离复验结果：

| 汇总输入 | 130h 对账门禁 | 总 health gate |
| --- | --- | --- |
| 四阶段回执完整，费用足额且全部结算 | 通过 | 通过 |
| 确认运行缺 admission ledger | 不通过 | 不通过 |
| ledger 费用低于 shard billable | 不通过 | 不通过 |
| 存在未结算 active reservation | 不通过 | 不通过 |
| 用错位区间代替应覆盖区间 | 不通过 | 不通过 |

对应实现见 [run_phase1b_tracka_cluster.py:3432–3535](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3432-L3535)及[最终 gate:3629–3686](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3629-L3686)。

**签收：上一轮异常计时归零和仅凭成功结果子总额声明预算合规的缺口已经关闭。**

---

## 三、一项非阻断 P2：账本舍入可能让健康批次误报对账失败

这一项应记录，但**不需要为它推迟科学批次，也不需要修改本次执行快照后重新申请启动签字**。

### 精确问题

[dispatch_phase1b_tracka.py:329](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L329) 将累计费用持久化为：

Python

`"spent_core_hours": round(self.spent_core_hours, 8)`

而 [run_phase1b_tracka_cluster.py:3518](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3518) 用：

Python

`ledger_spent_ch + 1e-9 >= shard_billable_ch`

进行对账。累计持久化精度与对账容差不一致。

我独立复现了四次正常结算、每次 3 秒的例子：

纯文本

`原始逐笔费用之和：0.0033333333333333335 h
保存的累计费用：  0.00333332 h
差值：           0.000048 秒
对账条件：       false`

**影响是最终 health flag 可能出现舍入引起的假阴性。**原始 shard 费用和 settled_receipts[*].actual_spent_core_hours 都保留了完整值，科学数据与证书证据没有丢失。

### 处理意见

在最终费用汇总时，以原始逐笔 actual_spent_core_hours 重新求和，并与 shard 账核验；保留原 ledger，将精度修正记录为派生对账结果。后续维护时，可以让计算账本保留完整浮点值，仅在展示层舍入。

**不要用宽松容差掩盖真实超额，也不要因这个舍入误报重新运行任何科学实例。**该项属于可零重算恢复的汇总精度问题，因此不升级为执行阻断 P1。

---

## 四、本次签字的执行范围

本次授权对应以下已冻结对象：

| 项目 | 放行范围 |
| --- | --- |
| 执行代码 | c97c89aec9c8b219f75b972a8cdf49ff79d8e689 |
| 绑定回执 | 0819d09088171e6bb05f04e0a19382b2fde7a188 中的 phase1b_tracka_launch_binding.json |
| 科学协议 | 原 phase1b_tracka_frozen_manifest.json |
| 确认战场 | Track A |
| 运行规模 | 原冻结的 11,520 个 arm-run |
| 集群 | node001–node006 |
| 资源约束 | CPU-only、`vram=0`、单线程 worker、总预算 $\le 130.0$ core-hours |
| 执行路径 | 已绑定的 dispatcher、worker receipt/latch、receipt-driven settlement 和 ledger-reconciled aggregate |

正式批次沿已核验的默认远端回执同步与回执结算路径执行，最终 aggregate 使用对应 admission ledger。这是本次签字对象中已经存在的执行契约。

**验证边界也明确保留：**`118/118 pytest PASSED` 是作者提供的完整测试报告；本轮没有在本环境完整重跑 pytest 或实际集群求解。我独立完成的是 GitHub 固定源码、哈希、真实函数路径的确定性故障注入、落盘往返和结算对账复验。上述证据足以关闭 Round 6 明确列出的三项启动阻断。

## 五、Dual-Model Convergence

YAML

`round: 7

audited_code_commit: c97c89aec9c8b219f75b972a8cdf49ff79d8e689
audited_receipt_commit: 0819d09088171e6bb05f04e0a19382b2fde7a188

R6-P1-1: RESOLVED
R6-P1-2: RESOLVED
R6-P1-3: RESOLVED
R5-3: RESOLVED

R5-1: RESOLVED
R5-2: RESOLVED

remaining_P0: 0
remaining_execution_blocking_P1: 0
nonblocking_P2: 1

verdict: phase1b_go
phase1b_launch_authorized: true

authorized_track: Track_A
authorized_core_hours_max: 130.0
authorized_nodes:
  - node001
  - node002
  - node003
  - node004
  - node005
  - node006

scientific_manifest_modified: false
additional_prelaunch_scientific_runs_required: false

new_direction_proposed: false
disagreement_status: resolved
goal_achieved: true`

**Round 6 的启动阻断分歧已经解决。本轮签字完成，可以启动冻结的 Phase 1B 确认批次。**
