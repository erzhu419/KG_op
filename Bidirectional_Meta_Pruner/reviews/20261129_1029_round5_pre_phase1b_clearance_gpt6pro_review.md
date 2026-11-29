# Round-5 Verdict：`needs_targeted_fix`

**我不能签字放行以 d8fe8ab1 为最终执行快照的 Phase 1B 大批次。**

研究方案本身已经可以冻结：**Track A 主确认、`R_star = YA`、两种经济情景、每情景 72 个独立测试任务、4 个独立档案、10 臂、固定 Holm 三假设族，以及 130 core-hours 上限，均不需要重新设计。** 这次未放行的原因集中在执行边界：

1. **截止时间后的 solver 终态仍可能污染预算内记录**：不仅是解，还包括下界、gap 和 optimal 状态。
2. **完整六秒 $B_0$ 与全臂 30 秒交付期限仍未同时落实**：当前代码可以截掉迟到事件，却保留同一迟到解作为最终输出。
3. **最终十臂运行入口与冻结契约尚未绑定**：当前提交具有 manifest/spec 和开发集运行器，但缺少可以接受审计的 Phase 1B 执行入口与启动预检。

前两项已经通过**直接执行原函数 AST、模拟时钟和模拟 HiGHS 回调**复现；第三项通过固定提交的目录和入口代码核实。它们都属于定点修补，**不要求重做 YA 筛选，不要求恢复 Track B/C，不要求增加研究假设或扩大参数网格。**

以下所有源码行号均对应 **Commit 5B：`d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41`**，路径均相对于 Bidirectional_Meta_Pruner/。

---

## 一、审计范围与已经可以确认的事实

我读取了本次附件，并直接核查了固定提交、5A→5B 差异、相关源码、测试及六份 JSON。

本轮确认：

- 从 Round 4 到 Round 5 的 **29 个变更文件均位于 Bidirectional_Meta_Pruner/**，没有 Paper 1 文件改动。
- **六份 JSON 的字节数与 SHA-256 全部匹配**，严格 JSON 解析通过。
- 筛选和动态 microcheck 中记录的相关源码哈希，能够匹配 **5A 实际运行版本**。
- 科学 manifest 的规范化内容哈希确实为
3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b。
- 独立复算得到 **960 个档案种子、144 个 ID 基础任务种子，共 1,104 个互异新种子**；与列明历史队列的交集为零。144 个 OOD 任务是配对变换，不应再算作 144 个独立基础种子。
- Track B/C 派生报告可以由原始总结作零重算变换复现；本地重算与提交结果的差异仅为浮点末位误差。
- **没有启动任何新的科学队列，也没有修改远程仓库。**

关于 98/98 pytest PASSED：我核查了相关测试，并独立执行了针对性的确定性检查；**没有在本地完整复跑 98 项测试**。当前审计环境缺少项目使用的 highspy、PyTorch 和 pytest，不能把作者报告的 98/98 写成我独立复现的结果。

来源：[固定提交差异](https://github.com/erzhu419/KG_op/compare/624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980...d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41)、[Phase 1B manifest](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_frozen_manifest.json)。

---

## 二、Round-4 六项放行清单：逐项签收

| 放行项 | 本轮裁决 | 签收范围与剩余问题 |
| --- | --- | --- |
| **1. 单调闭包、生产调用点、tracker** | **PASS，正式闭环** | 两个既有反例均通过；固定最近整数集合的全程并集闭包正确；`BinaryAggregateCutDomain` 已接入 tracker |
| **2. 实际证书交付与分服务 $N_{\mathrm{BE}}$** | **判定器核心 PASS** | 实际 U/L、显式 gap、缺失 bounds、相同受限域和实际交付门槛均已修复；但上游截止时间记录仍需下述 R5-1 修补 |
| **3. 绝对截止时间与计时口径** | **尚未闭环** | build/回调注册后扣减、LP 超时拒收、两种时钟区分均正确；MILP 返回状态仍混入迟到信息 |
| **4. 历史报告零重算清理** | **PASS，正式闭环** | A 证书表、B 基线身份与 $t_7$ 区间、C 方法命名及适用范围已落实；少数 handoff 文案仍需改正 |
| **5. 最后一次 Y/YP/YA 筛选** | **PASS，正式冻结 YA** | 数据复算与既定选择规则一致；不批准重新筛选 |
| **6. 动态协议、OOD 预检、最终执行冻结** | **部分闭环，暂不签收整项** | 真正的生成器更新、创新流、冻结 scorer、单调外扩与 bound ledger 已实现；$B_0$/30 秒边界及十臂启动绑定尚未完成 |

### 对 Commit 5B 三组硬化的直接结论

**第一组——证书与 $N_{\mathrm{BE}}$ 守卫：可以签收其核心逻辑。**

我独立检查了以下分支：

- U=100, L=50：拒绝统计质量交付；
- time_limit、`U=100, L=99.5`、证书在 4.2 秒形成、最终清理耗时超过 30 秒：保留 4.2 秒已形成的证书；
- U/L 看似足够紧，但显式 actual_gap=0.5：拒绝；
- 旧记录标记 optimal，但缺少明确 U/L：不给 global certificate 信用。

N_BE_R 的逐任务相同 domain signature 和实际交付门槛也已经加入。需要继续精确命名：如果这里计的是指定 gap 下的受限质量交付，就不能在论文中把它改称“达到 $10^{-4}$ gap 的受限最优性服务”。

**第二组——紧贴 h.run() 扣减与迟到 incumbent 截断：前半通过，后半仍有可复现漏洞。**

**第三组——独立六秒 $B_0$ 与 0.35 秒缓冲：尚不能签收为完整预算保护。** 独立时钟保护了六秒分支预算，却没有保证其结果在全臂 30 秒内可用。

源码依据：[证书交付判定器](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py#L3494-L3776)、[受限域交付与盈亏平衡门槛](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py#L3920-L4009)。

---

## 三、必须在大批量运行前关闭的三项问题

### R5-1｜P1 阻断：必须恢复完整的预算内状态，不能只恢复 incumbent 的目标值

**涉及文件与位置：**

- src/benchmarks/track_a_phase1a_adapter.py:1455–1484
- 同文件 :1500–1508、`:1524–1529`，以及写入 TruthRecord 的终态逻辑
- 下游消费者：`src/rendezvous/tracka_dynamic_protocol.py:1736–1759`、`:1822`

#### 反例 A：等目标值、不同 subject 的迟到解可以绕过截断

当前迟到判断的关键条件是：

Python

```
primal_val < best_in_budget_val - 1e-9
or (
    best_in_budget_x is None
    and final_subject_not_in_pool
)
```

因此，已有预算内解时，**目标值相同但解向量不同的迟到解，不会被识别为迟到 subject**。

我用原函数和模拟回调复现了如下情况：

| 时刻 | 输入事件 |
| --- | --- |
| 0.2 秒 | 收到预算内 subject A，$U=100,\ L=99.5$ |
| 1.0 秒 | 预算截止 |
| 1.1 秒 | solver 返回另一 subject B，$B\ne A$，但 $U=100$ |

实际返回：

纯文本

`TruthRecord.primal_solution = B
incumbent_pool contains A and B
primal_within_deadline = True
terminated_within_deadline = False
late_post_deadline_primal_value = None`

测试桩中的两个 subject 均通过可行性检查，所以这里暴露的是**时间和身份管理错误**。它会继续传导到动态更新，因为动态模块信任 primal_within_deadline。

#### 反例 B：恢复旧 primal 后，仍保留迟到的 dual、gap 和 optimal

第二个确定性反例：

| 时刻 | $U$ | $L$ | 状态 |
| --- | --- | --- | --- |
| 0.2 秒，预算内 | 100 | 80 | 运行中 |
| 1.0 秒 | — | — | 截止 |
| 1.1 秒，迟到终态 | 90 | 90 | optimal |

当前返回的是：

纯文本

`TruthRecord.primal_value = 100
TruthRecord.dual_bound = 90
TruthRecord.mip_gap = 0
TruthRecord.status = "optimal"
telemetry.actual_gap = 0.1`

这条记录拼接了两个不同时间截面的状态。后果不止是报告不整洁：

- 迟到下界可以进入 bound ledger；
- 动态模块在 :1822 仅凭 milp_status == "optimal" 设置前一 epoch 已解至最优；
- 随后可能据此跳过下一 epoch 的 MILP。

**最小修补要求**

维护统一的预算内记录，而不是分别修补几个标量：

$$
\mathcal S_{\le D}
=
\bigl(
x,\ U,\ L,\ \mathrm{gap},\
\mathrm{proof\ status},\
t_{\mathrm{available}},\
\mathrm{region\ epoch},\
\mathrm{subject\ hash}
\bigr).
$$

当最终返回时刻超过截止时间 $D$：

1. **无条件使用已记录的预算内 subject**；目标值相等不能替代 subject 身份核验。
2. 下界只取截止前已收到的合法下界；没有则为 $-\infty$。
3. 从返回的同一对 $(U,L)$ 重算 mip_gap 和 actual_gap。
4. 没有截止前最优性证明时，不得把在线状态设为 optimal。
5. 原始迟到终态单独保存为审计字段，不进入 pool、反馈、bound ledger 或后续控制判断。

对反例 B，正确的预算内返回应是 $U=100,L=80,\mathrm{gap}=0.2$，而不是当前的混合状态。

**这是一项统一修补，不应拆成数轮补丁。** 两个反例都加入回归即可，不需要新的科学实验。

源码：[迟到 incumbent 判定与恢复](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/src/benchmarks/track_a_phase1a_adapter.py#L1455-L1529)、[动态模块使用最优状态的路径](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L1694-L1822)。

---

### R5-2｜P1 阻断：$B_0$ 六秒保护不能以突破全臂 30 秒交付期限为代价

**涉及文件与位置：**

- src/rendezvous/tracka_dynamic_protocol.py:1158–1174
- 同文件 :1190–1196、`:1255–1302`
- 缓冲实现 :1695–1700、`:2205–2210`
- Portfolio 末段 :2526–2540

当前实现：

$$
D_{B_0}=t_{B_0,\mathrm{start}}+6.
$$

但最终解选择器只比较目标值，不接收候选的可用时间。

#### 已复现的结果

纯文本

`全臂截止时间                 30.0
B0 开始时间                  24.2
B0 自己的截止时间            30.2
新解实际可用时间             30.1
预算内 incumbent events      []
最终计入 J_out 的目标值       100
b0_pathwise_protected         True`

也就是说，事件流正确地排除了 30.1 秒的发现，**最终 J_out 却使用了同一迟到解**。

$$
J_{\mathrm{out}}\le J_{B_0,\mathrm{actual}}
$$

在这个更长的实际运行上仍是算术真命题，但它没有证明“30 秒内、含完整六秒保护”的服务契约。这里不能把问题解释为单纯的日志清理开销。

#### 0.35 秒缓冲为什么没有关闭它

当前条件表达式在剩余时间不足时，反而回退到完整 24 秒截止：

| 开始最后一个 MILP 的时刻 | 当前选择的 learning 截止 |
| --- | --- |
| 23.50 | 23.65 |
| 23.70 | 24.00 |
| 23.95 | 24.00 |

此外，Portfolio 的最后一个 MILP 没有对应缓冲，生成、LP completion 等操作也不能仅靠 MILP 的缓冲获得完整保护。

新增测试 tests/test_round5_p1abc_contracts.py:1209–1230 还明确传入了**已经过期的 arm_deadline**，并断言返回的 $B_0$ primal 非空。这个断言支持“过期后仍可进行诊断计算”，却不能作为“有效 30 秒服务”的验收条件。

#### 最小修补要求

保留已定的“先学习、后独立 $B_0$”顺序，不需要把 $B_0$ 前移而改变算法：

1. **统一最后学习阶段的工作截止时间。** 覆盖生成、LP、在线更新、MILP 和 Portfolio；余量不足时跳过新工作，不能把截止时间重新放宽至 24 秒。
2. 在 _run_protected_b0_branch 内取唯一的实际开始时间，并强制检查：
  $$
t_{B_0,\mathrm{start}}+6\le D_{\mathrm{arm}}.
$$
3. 条件失败时，标记 budget_contract_failed 并触发调度预检/执行门禁停止。保留失败记录和费用，**不得将它作为有效 30 秒结果，也不得删除后静默重跑**。
4. 最终候选和 bounds 必须携带可用时间，输出只使用：
  $$
t_{\mathrm{available}}\le D_{\mathrm{arm}}.
$$
5. 清理超时可以继续计入实际资源费用，但不能获得新的服务信用。

**0.35 秒是工程余量，不是 HiGHS teardown 上界定理。** 真正的保证来自运行时检查和违约后拒收结果。

最少增加三个确定性分支：

- $t_{B_0}=24.2,D_{\mathrm{arm}}=30$：必须判定预算保留失败；
- $t_{B_0}=23.9,D_{B_0}=29.9$：允许完整六秒分支；
- 30.1 秒才可用的解：不得进入 30 秒 J_out、最终质量或反馈。

源码：[独立 $B_0$ 时钟与结果接收](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L1143-L1302)、[缓冲条件](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L1694-L1703)、[过期 deadline 测试](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/tests/test_round5_p1abc_contracts.py#L1209-L1230)。

---

### R5-3｜P1 启动门禁：补齐消费冻结 manifest 的十臂执行入口与预检

这不是要求再做一轮方法开发，而是要求**实际提交给集群的对象必须与本轮审阅的对象相同**。

固定提交的 experiments/ 目录中，Phase 1B 对应文件只有：

- phase1b_tracka_frozen_manifest.json
- phase1b_tracka_manifest_spec.py

其中 phase1b_tracka_manifest_spec.py:840–860 的入口负责生成 manifest，**没有执行十臂确认任务**。已完成的运行证据分别覆盖四臂几何筛选和三臂动态 microcheck。

#### 3.1 历史 manifest 可以保留，但需要独立的执行绑定

现有 JSON 的 provenance 仍为：

纯文本

`source_commit = 624ee7bc...
dynamic_protocol_sha256 = fd717966...`

实际 5B 动态模块哈希为：

纯文本

`96cf5516396f41c52b378ffd03dae44e3dfe6d5c7e78c652b43bcdd2f0d050dc`

**这不构成历史数据造假，也不要求改写 5A JSON。** 它意味着要新增启动回执，分别记录：

- 历史科学 manifest 的文件哈希和内容哈希；
- 实际执行提交；
- 实际核心模块哈希；
- 十臂函数映射、运行单元、随机执行顺序及资源契约。

verify_phase1b_manifest_disjointness() 当前检查种子和计数，没有验证这些执行绑定。修补 R5-1/R5-2 后，执行快照当然也不能继续称为未经修改的 d8fe8ab1。

#### 3.2 启动前必须能无计算枚举完整队列

应生成并验证：

$$
2\times4\times72\times2\times10
=
11{,}520
$$

个唯一的 arm-run key，分别对应情景、档案、基础任务、ID/OOD 和臂。

预检至少保证：

- 包含 Online-Cold 的十臂顺序按冻结种子随机化；
- 相同结果文件不能被另一个 key 覆盖，缺失与重复均报错；
- 各臂使用独立 proposal-stream 实例，匹配的是外生创新种子，不是跨臂重用未计费缓存；
- Q120 可以使用其许可的 120 个训练样本，但不得反向污染依赖 60/60 分裂的校准臂；
- 按已耗费和已预约费用实施 130 core-hours admission gate，不能只在队列结束后计算 within_cap。

96 core-hours 是 $11{,}520\times30$ 秒的在线预算总和；剩余 34 小时还要容纳档案、参考求解、训练、校准、启动、清理和失败费用，不能把这些费用自动视为零。

#### 3.3 新 Spatial OOD 不能直接使用旧字符串排除规则

这是一个明确的接口不兼容点：

experiments/run_phase1a_tracka_cluster.py:3801

Python

`exchangeability_holds = bool(slice_id != "OOD_demand_1p25x")`

若传入 "Spatial_OOD"，这个旧 helper 会把它当作可交换 ID。该函数还保留 r_cut=0.02 默认值和 Phase 1A 的旧臂名。

**这不是已完成 microcheck 被证明无效，而是新运行器不得原样复用的接口。**

最小改法：

- 使用显式 is_exchangeable_id / validity contract；
- 只有已声明的确认性 ID 数据可以为真，未知切片和 OOD 默认不适用；
- 显式传入 $r_{\mathrm{cut}}=0.01,r_{\mathrm{target}}=0.02$；
- Spatial OOD 的 ID 共形统计质量服务及对应 $N_{\mathrm{BE,stat}}$ 标为不适用，继续报告发现、可行性、$B_0$ 和全局证书。

#### 3.4 主检验算法还需要去掉斜杠选择

phase1b_tracka_manifest_spec.py:628 目前写的是：

> Paired studentized test / stratified target-level bootstrap

确认集开启前，应指定哪个产生主 $p$ 值。建议直接冻结为单侧 studentized 对比，bootstrap 仅作稳健性区间。

令

$$
D_{fi}^{(b)}
=
\frac14\sum_{a=1}^4
\left(Y_{b,fia}-Y_{D,fia}\right),
\qquad
Y=\min(T_{\mathrm{stat},2\%},30),
$$

则

$$
\widehat\Delta_b
=
\frac12(\bar D_{P}^{(b)}+\bar D_{M}^{(b)}),
$$

$$
v_f=\frac{s_f^2}{4n_f},\quad n_f=72,\qquad
T_b=\frac{\widehat\Delta_b}{\sqrt{v_P+v_M}},
$$

$$
\nu=
\frac{(v_P+v_M)^2}
{v_P^2/(n_P-1)+v_M^2/(n_M-1)},
\qquad
p_b=1-F_{t_\nu}(T_b).
$$

继续使用已经冻结的 IUT 组合：

$$
p_1=\max(p_{Q120},p_{\mathrm{NN}}),\qquad
p_2=p_{\mathrm{Cut}},
$$

$$
p_3=
\max(p_{\mathrm{MonoStatic}},
p_{\mathrm{EpochStatic}},
p_{\mathrm{Portfolio}}),
$$

再对 $(p_1,p_2,p_3)$ 做 Holm。**不能在观察确认结果后，取 studentized 与 bootstrap 中较小的 $p$ 值。**

这些内容可以写进启动契约及其哈希，不需要改变已有科学数据。

源码：[manifest 生成与验证入口](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_manifest_spec.py#L707-L865)、[统计方案](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_manifest_spec.py#L623-L681)、[旧 OOD 守卫](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py#L3779-L3803)。

---

## 四、正式保留并签收的理论与科学结论

### 4.1 单调几何修补已经成立

两类域的两个既有反例均已通过实际代码检查：

- $p=(0.4,0.6)$，$q:0.30\rightarrow0.45$；
- $p=0.5+4\times10^{-13}$，$q:0.30\rightarrow0.499999999999$。

固定最近整数集合的全程并集，以及 pair/total 的固定最近整数区间并集包络，解决了上一轮“只在空集合时补点、随后又删点”的问题。有限阈值外扩和 full-domain fallback 的 tracker 路径也已接通。

集合见证的核心关系仍是：

$$
P_i\subseteq K_{0.01}(C_i)
\quad\Longrightarrow\quad
S_i
=
\inf_{x\in K_{0.01}(C_i)}s_0(C_i,x)
\le
\overline S_i
=
\min_{x\in P_i}s_0(C_i,x).
$$

空池保留为 $+\infty$。在既定独立训练与可交换性条件下，这保持保守校准；最近整数闭包进一步外扩，不会破坏该保守性。

只要 scorer 冻结且

$$
R_t\supseteq R_0,
$$

初始集合保留事件就贯穿整个在线过程。这一结论不要求用新的在线数据重新校准阈值。

质量服务条件也已经正确区分：

$$
U_R\le\frac{1.02}{1.01}L_R
\quad\Longleftrightarrow\quad
\frac{U_R-L_R}{U_R}\le\frac1{102}.
$$

它与 $K_{0.01}$ 的集合保留结合，才支持目标 2% 的统计质量服务。$n_{\mathrm{cal}}=60$ 时，主 split-conformal 的 $k=58$ 与 PAC 诊断的 $k=60$ 均核验正确；两者仍不能混称为同一种条件保证。

源码：[单调并集闭包](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/src/stalactite/explicit_cuts.py#L1450-L1487)、[共同见证池的联合校准](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/run_round5_y_yp_ya_screen.py#L452-L657)。

### 4.2 R_star = YA 正式冻结，不需要重做筛选

我从逐任务表重新计算得到：

| 几何/基线 | Primary 平均 $T_{\mathrm{stat},2\%}$ | Mixed 平均 | 两情景等权平均 |
| --- | --- | --- | --- |
| Online-Cold | 6.8190 s | 6.5131 s | 6.6660 s |
| Y | 6.1867 s | 6.5417 s | 6.3642 s |
| YP | 6.2091 s | 6.8868 s | 6.5479 s |
| **YA** | **3.4083 s** | **2.7554 s** | **3.0818 s** |

这些值支持既定选择规则下冻结 YA；相对 Y、YP 和 Cold 的池化改善分别约为 **51.58%、52.93%、53.77%**。当前筛选中的证书交付时间均远早于 30 秒，不能因为本轮发现了终态截止时间漏洞，就要求重算整个筛选。

但 handoff 中“证明总基数行是结构性催化剂”的措辞过强。YA→YP 同时改变了联合分数、校准阈值及其余活跃约束；这次对比选择了**完整校准后的 YA 构造**，没有单独识别总基数行的因果贡献。

可直接替换为：

> 在预先规定的真实 2% 统计质量服务下，完整校准的 YA 构造在两个开发情景中均优于 Y 与 YP，因此冻结为 Phase 1B 主几何。该结果不单独识别总基数行的因果贡献。

来源：[筛选逐任务与汇总数据](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/round5_tracka_y_yp_ya_screen_summary.json)。

### 4.3 真正的动态反馈已经存在，但没有预先获得动态优越性结论

可以确认：

- scorer、初始概率、尺度和配对结构冻结；
- 各臂独立复制生成器；
- update_online 确实改变后续生成状态；
- 相同创新标识经当前生成状态转换，没有重放旧状态下缓存的候选；
- 在线接口不接收 $L_{\mathrm{ref}}$ 或真最优值；
- 外扩后受限下界失效，历史合法证书保留；
- 动态臂与 epoch-matched static 共享既定窗口和配额；
- monolithic、epoch-matched 和 portfolio 对照均已有相应机制实现。

同时，已有 microcheck 的 **live expansion count 为零**。它证明生成器反馈与扩域接口可运转，尚未证明外扩机制在真实任务上产生收益。

保留“多数 ID 情形在第一次更新前已认证”的诚实披露，继续执行既定 H3 失败停止规则。**不能为让动态显得有用而调整确认任务、推迟静态认证或增加新的更新网格。**

---

## 五、Phase 1B 科学规格批准冻结；执行快照暂不批准

下列参数可以保留，不因本轮两个运行时漏洞重新讨论：

| 项目 | 冻结裁决 |
| --- | --- |
| 主确认范围 | Track A，两阶段随机 CFLP 的 Primary / Mixed 两种经济情景 |
| 主几何 | **YA** |
| 几何对照 | 保留第 10 臂 Y-Cut-Only |
| 任务结构 | 每情景 72 个新 ID 基础任务，另有 72 个配对 Spatial OOD |
| 档案 | 每情景 4 个独立新档案；每档案 $120=60+60$ |
| 主校准 | $\delta_{\mathrm{cut}}=0.05,\ n_{\mathrm{cal}}=60,\ k=58$ |
| PAC | $k=60$，独立诊断口径 |
| 质量参数 | $r_{\mathrm{cut}}=0.01,\ r_{\mathrm{target}}=0.02,\ \varepsilon_R\le1/102$ |
| 在线预算 | 每臂 30 秒；包含受保护的独立六秒 $B_0$ |
| 主端点 | ID 上 $\min(T_{\mathrm{stat},2\%},30)$，并列报告交付率 |
| 推断单位 | 每情景 72 个基础任务；4 档案先在任务内平均 |
| 多重检验 | 固定三项科学假设，IUT 后 Holm |
| OOD | 全量报告；ID 共形保证不外推 |
| 集群预算 | **130 core-hours 硬上限** |
| Track B/C | 不增加科学计算，保留已纠正的边界诊断 |

**目前没有发现需要推翻理论路线、放弃 YA 或重启 benchmark 选择的 P0。** 但“没有 P0”不等于可以忽略会改变确认端点的 P1 执行漏洞。

---

## 六、三处零计算文案修正

这些不应阻止已经合格的科学方案冻结，但应随最后代码补丁一起改正。

### 1. 离散候选分叉的分母写错

handoff 将“8/8 scenarios 出现离散候选分叉”写成了“100% post-Epoch-0 innovations 的离散候选分叉”。

第一条 scenario 实际记录是：

纯文本

`post_epoch0_matched = 13
raw_hash_diverged = 13
y_hash_diverged = 7`

正确表述是：

> 8/8 scenarios 均出现离散候选分叉；第一场景的离散候选分叉为 7/13，共同 raw innovations 的分叉为 13/13。

### 2. Track C 区间应以派生 JSON 为准

Static - Dynamic 平均差为约 $0.00097642$，提交 JSON 中的 $t_7$ 区间为：

$$
[-0.00868268,\ 0.01063553],
$$

不是 handoff 中的另一组数字。结论仍然是不支持确认性优势。

### 3. 明确 5A 实测与最终代码验证的边界

5A microcheck 可以证明该版本的状态更新、分叉和账本路径；**不能写成 5B 完整六秒保留已经经过同一批实测**。保留历史 JSON 与哈希，新增最终版本的针对性回归回执即可。

来源：[动态 microcheck](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/round5_dynamic_and_ood_microcheck_summary.json)、[Track C 派生报告](https://github.com/erzhu419/KG_op/blob/d8fe8ab1f7d4e73a5b721e8615e356b7b57bff41/Bidirectional_Meta_Pruner/experiments/phase1a_trackc_gate_derived_v1p1.json)。

---

## 七、最终签字条件：仅剩这一份有限清单

下一次送审无需新的科学结果表，只需要以下三组证据：

1. **完整截止时间快照修补**
  - 等目标值、不同迟到 subject 被拒收；
  - 迟到 dual / gap / optimal 不进入预算内记录；
  - 两个确定性反例通过。
2. **$B_0$ 保留与全臂期限修补**
  - 六秒保留不足时明确失败并停止有效结果接收；
  - 30 秒之后可用的候选不进入 J_out；
  - Dynamic、EpochStatic、Monolithic、Portfolio 均受同一规则约束；
  - 不以宽松 wall 容差替代服务时间验收。
3. **最终执行绑定**
  - 新的实际代码快照及模块哈希；
  - 原科学 manifest 哈希；
  - 11,520 个唯一运行单元的 dry-run 回执；
  - 含 Online-Cold 的随机化臂序；
  - 显式 ID/OOD 有效性、十臂映射、主 $p$ 值算法及 130 小时预约门禁。

**本轮签字记录应写为：**

> **Round-5：`needs_targeted_fix`。G0 既有签收维持；YA 几何、Track A 收敛方案及 Phase 1B 科学 manifest 通过。`d8fe8ab1` 暂不作为大批次执行快照放行。关闭完整预算内状态快照、$B_0$/30 秒交付边界及最终执行绑定后，再签发 phase1b_go。不重做几何筛选，不恢复 Track B/C 计算，不扩大研究规格。**
