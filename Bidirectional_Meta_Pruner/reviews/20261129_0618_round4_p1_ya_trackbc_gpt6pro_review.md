# Round-4 Verdict：`needs_targeted_fix`

**同意把 Paper 2 的主确认对象收敛到 Track A；同意停止 B/C 的新增集群计算；但不能签收“六项 P1 与四项 4B 硬化全部闭环”，也不建议按当前代码直接启动最终确认批次。**

这次阻挡放行的仍是有限、可定位的实现与报告问题，**没有必要重跑已经完成的 4A 科学批次**。不过，本轮还发现了一个比统计显著性更基础的问题：**Track B 实际执行的不是最终稿定义的完整 Cascade KG，`Full-CA-TS` 的配置和 Model B 标签也不准确。**因此，可以停止 B，但不能把现有结果写成“完整 Paper 1 残余检验已经完成且无增益”。

我的四项裁决如下。

| 事项 | 裁决 | 具体边界 |
| --- | --- | --- |
| Round-3 六项 P1 与 4B 硬化签收 | **部分签收** | CRN、已知相同域假回本、静态标签、LP 数值验收等已实质修复；单调性、实际证书服务门槛、端到端 deadline 尚有可复现缺口 |
| Track A 几何冻结 | **批准最后一次 ≤1 core-hour 筛查** | 比较 Y、PairOnly、YA；不能直接冻结尚未运行的 PairOnly，也不能先认定 total-cardinality 行就是变慢原因 |
| 真正动态双向臂 | **批准实现一个固定协议** | 使用冻结评分器、在线更新生成器、有限次单调外扩、明确域外探针、同分段静态对照和独立 $B_0$ |
| 主线与 Phase 1B | **Track A 条件放行；B/C 停止扩张** | 完成下述有限契约修补、最后一次筛查和协议冻结后即可派发，不再增加新的筛查轮次 |

**G0 的上一轮签收保持有效。**本轮不需要重新打开整个 G0，也不需要把已经获得的结构性证据推倒重来。

---

## 一、哪些证据已经核实，哪些还不能据此宣称

### 1.1 两段提交链和四份结果文件可以对应起来

我分别读取了：

- **4A：**`c40398b8898ec7f3bced4cca0a3270512ed93402`；
- **4B：**`624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980`。

四份 JSON 的字节数和 SHA-256 均与本轮给出的值一致，也通过了拒绝非标准 NaN／Infinity 数值的解析。Track A 两份 JSON 中的八项源码哈希均与 4A 相应文件一致。4A 到 4B 的差异也确实是后续代码硬化、测试和文档更新，而不是重新执行了科学实验。

有两个溯源边界应保留：

1. 多份记录中的 source_commit 仍是运行时的 Git 基点 361dbbdb；本轮实际代码身份主要靠**模块哈希与 4A 的映射**恢复。建议在派生清单中增加 execution_snapshot_commit=c40398b8...，不要把旧字段直接改写成“当时已经运行在 4A commit 上”。
2. “8/8”能够核实的是上述 Track A 哈希项，不应扩写成“四份 JSON 各自都包含八个完整模块指纹”。

**66/66 pytest 是你们提交的锁定环境测试回执。本次我独立执行了小型确定性几何反例，并检查了源码和保存结果，没有把它表述为独立重跑了完整 66 项测试。**

### 1.2 本轮 Track A 的科学推进是实质性的

以下观察可以保留：

- 删除连续分数后，Y 在 Primary 上恢复了单变量固定；
- YA 在没有生成器、没有 LPComp 的 Cut-Only 臂中显著提前了 $K_{0.02}$ 首次命中；
- 新实验把 Online-Cold 纳入了同批随机化执行；
- 原始 proposal 的索引流已经修成真正的 CRN；
- Y／YA 使用同一个见证上的联合评分，没有退回“不同区域分别保护不同见证后再求交”的错误；
- 四份结果中同时保留了正信号、无确认增益和 micro-gate 失败。

但要把下面几种结论分开：

$$
\text{机制被执行}
\neq
\text{机制产生收益}
\neq
\text{收益来自所声称的具体原因}.
$$

本轮对第一项的证据明显增强；第二项需要 Phase 1B；第三项仍有几处 Handoff 表述超过了现有设计。

---

## 二、P0／P1 清单与逐项签收

### 2.1 P0 裁决

**在已检查范围内，没有发现需要作废整批 4A 实验的 P0。**

尤其应明确：

- 后文的单调性反例不触及本批实际使用的高阈值静态区域；
- 统计质量服务的错误目前位于派生经济分析函数，没有发现它被用于本轮在线部署或停止；
- Track B 的问题是算法身份和实验范围不符合所声称的完整前作对照，不意味着其全部观测数值虚假。

但这些问题足以阻止“全部关闭、直接最终确认”的签字。

### 2.2 六项 P1 的签收表

| Round-3 项目 | 本轮结论 | 尚需处理 |
| --- | --- | --- |
| **P1-1：真正 CRN** | **新实现可关闭** | 旧 v1 数据不会因零重解汇总而追溯变成 CRN；后续还需区分真实耗时与缓存成本重放 |
| **P1-2：相同域保护** | **已知假有限 $N_{\mathrm{BE}}^W$ 问题可关闭** | 4B 长度检查正确；本批 16 对 16 不受该补丁影响 |
| **P1-3：按服务拆分回本** | **部分关闭** | 已拆字段，但实际证书完成门槛和同域比较门槛还不完整 |
| **P1-4：静态／动态诚实标注** | **Track A 可关闭** | B/C 的 update 日志只能证明执行，不能证明有益因果效应 |
| **P1-5：LPComp／subject／deadline** | **数值与 subject 可关闭，deadline 不能全关** | build、warm preparation、生成和筛选仍未统一到实际绝对截止时间 |
| **P1-6：措辞与软预算** | **旧问题基本关闭** | Round 4 又出现了“根因已完全隔离”等过强表述，需同步修正文稿 |

下面是必须修改的具体位置。

---

### P1-A：4B 的单调性修复没有覆盖生产调用，而且默认策略仍有一个数值反例

#### 问题一：实际 runner 显式覆盖了新默认值

在：

- [experiments/run_tracka_ya_trial.py:1895](https://github.com/erzhu419/KG_op/blob/624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980/Bidirectional_Meta_Pruner/experiments/run_tracka_ya_trial.py#L1895)；
- 同文件 1906 行；

Y 和 YA 仍明确传入：

Python

`empty_binary_fallback="relax_coord_to_full"`

因此，修改类的默认参数并未修复实际构造路径。

我独立复现了该调用模式：

$$
p=(0.4,0.6),\qquad q:0.30\rightarrow0.45.
$$

| $q$ | 实现区域包含的二元点 |
| --- | --- |
| 0.30 | $\{(0,1),(1,0)\}$ |
| 0.45 | $\{(0,1)\}$ |

增大阈值反而删除了一个点。

#### 问题二：新默认 nearest 策略也还不是严格单调

在 [src/stalactite/explicit_cuts.py:1413](https://github.com/erzhu419/KG_op/blob/624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980/Bidirectional_Meta_Pruner/src/stalactite/explicit_cuts.py#L1413)，近似并列判断会在距离差不超过 $10^{-12}$ 时补入两个整数值；但后续 raw interval 变成非空时，这个补集可能消失。

独立复现：

$$
p=0.5+4\times10^{-13}.
$$

| $q$ | 默认策略返回的允许集 |
| --- | --- |
| 0.30 | $\{0,1\}$ |
| 0.499999999999 | $\{1\}$ |

这仍违反嵌套关系。

#### 最小修正

冻结中心后，先确定一个固定 nearest 集 $N$，始终使用：

$$
\boxed{
\overline A(q)=A_{\mathrm{raw}}(q)\cup N
}
$$

而不是只在 raw 集为空时加入 $N$。Pair／total 的整数区间可采用固定 nearest 区间与 raw 区间的并集包络。

同时：

- 生产构造器统一使用该单调策略；
- 需要全域回退时，令 $q=+\infty$，以后保持全域；
- 不再使用“当前空时全放、以后又收紧”的局部 fallback。

还有一项动态接线缺口：[monotone_relaxation.py:116](https://github.com/erzhu419/KG_op/blob/624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980/Bidirectional_Meta_Pruner/src/stalactite/monotone_relaxation.py#L116) 和 276 行的类型分派尚未处理 BinaryAggregateCutDomain。类自身已有 rebuild_with_q_hat 和 is_superset_of，只需委派进去。

**统计后果要准确描述：**这些反例推翻的是实现域之间的嵌套合同。若每个实现域仍包含冻结分数的 raw sublevel，原始共形保留事件不一定因此失效。不能据此宣称本批静态覆盖已经作废。

本批 Y／YA 的实际阈值没有触发这些空整数区间分支，**不需要为这一补丁重跑当前科学批次**。

---

### P1-B：统计质量服务仍然把“配置 gap”当成“实际达到的 gap”

在：

[experiments/run_phase1a_tracka_cluster.py:3665](https://github.com/erzhu419/KG_op/blob/624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980/Bidirectional_Meta_Pruner/experiments/run_phase1a_tracka_cluster.py#L3665)

附近，`N_BE_stat_quality` 的资格主要看：

- 是否 ID；
- validity 标签；
- 经验 retention；
- 配置中的 mip_rel_gap。

它没有核验每个运行的实际 $U_R,L_R$、达到的 gap、对应域和证书时刻。

一个小型原函数复现给出：

纯文本

`status = time_limit
U_R = 100
L_R = 50
actual restricted_gap = 0.5
configured mip_rel_gap = 1e-4`

该函数仍按配置输出：

$$
r_{\mathrm{total}}=0.020102,
$$

并可能计算出有限的 statistical-quality break-even。

**离线观察到某个 $K_{0.02}$ 好点，不等于在线已经交付了该统计质量证书。**

必须逐运行定义：

$$
\texttt{delivered}_{\mathrm{stat}}
=
\{\text{有效且相容的上、下界与域标识}\}
\cap
\{\text{实际质量关系成立}\}
\cap
\{t_{\mathrm{certificate}}\le\tau\}.
$$

注意：不应简单改成“只有 status=optimal 才算成功”。一个最终因时限停止的运行，可能早已取得较宽容的 2% 质量证书；关键是**实际界关系和时刻**。

同一函数还有两个相关问题：

- 3558 行起，`N_BE_R` 将不同区域的 Pool／Adaptive 等臂都与 Cut-Adaptive 比较，没有逐目标同域门槛；
- 3624 行起，`global_opt_wall` 仍用命中率和 median gap 代替实际全局证书完成条件。

修正后：

- 不同区域不能叫“同一 $R$ 的求解服务”；
- 未交付指定证书的运行必须删失；
- 没有 crossing timestamp、只有最终有效 gap 时，只能报告最终证书交付时间上界。

这属于**高优先级 P1 报告合同缺陷**。当前函数只进入聚合／派生分析，没有证据显示它已触发错误在线停止。

---

### P1-C：“统一 30 秒 deadline”仍未真正覆盖全流程

4B 给 LP 加入 time_limit 是正确修改，但仍不足以关闭端到端预算。

在适配器中：

- [track_a_phase1a_adapter.py:638](https://github.com/erzhu419/KG_op/blob/624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980/Bidirectional_Meta_Pruner/src/benchmarks/track_a_phase1a_adapter.py#L638) 先设置 LP allowance，随后才构建 LP；
- 864 行将原 allowance 交给 MILP builder；
- 884 行后继续做 warm-start preparation；
- 调用 h.run() 前没有统一扣除上述已耗时间。

此外，legacy runner 的 2753 行仍有未传 time_limit 的 LPComp 调用。

本轮 14/96 越过 30 秒的分布为：

| Arm | 超过 30 秒的数量 |
| --- | --- |
| Online-Cold | 2 |
| J-Cut-Only | 3 |
| Y-Cut-Only | 0 |
| YA-Cut-Only | 2 |
| FullDom-Qy-LPComp | 4 |
| YA-Qy-LPComp | 3 |

**其中七次完全没有 LPComp。**因此，不能把这些越界全部归因于 LP 缺少 time limit，也不能认为加入该参数就已全部修复。

建议统一为：

$$
D=t_0+\tau,
\qquad
b_{\mathrm{solve}}=\max\{0,D-\operatorname{clock}_{\mathrm{now}}\},
$$

并在模型构建、warm preparation 后、真正开始求解前重新设置剩余 allowance。生成、拒绝筛选、LP、MIP 和 fallback 共用同一 deadline。

还要区分两个时钟：

- observed_wall_sec：该臂真正经历的时间；
- accounted_standalone_sec：为公平比较重放的缓存生成成本。

当前 CRN cache 会复用候选，却重新计入首次生成费用。这可以用于独立部署成本比较，**不能直接当作绝对物理截止时钟**。Phase 1B 最简单的做法是各臂使用相同 proposal-index seeds、独立 stream 实例，并用各自真实时钟计时。

求解器返回和清理可能略晚于逻辑 deadline。必须同时做到：

1. 截止之后首次出现的解／证书不算预算内成功；
2. 超出的实际 CPU 时间仍计入实验费用。

本批 **96/96 的已记录 $T_K$ 均小于 30 秒**，所以修正截止口径不会仅因为这些小幅越界而删除现有首次命中结果。当前摘要缺少逐臂 status、U、L、actual_gap、T_cert，应从既存 16 个 raw units 零重解导出一张精简表。

---

## 三、Track A：允许最后一次筛查，但不要先宣布 PairOnly 已经是答案

### 3.1 已证实的机制与仍属假说的机制

**连续块污染：证据充分。**

在已冻结评分器下，连续分量把联合阈值抬高到二元分量无法固定变量的区间；删除连续分量后恢复固定，方向与理论一致。

不过 Handoff 有一个小数字错误：五个 continuous-controlled tasks 的 ranks 实际是：

$$
[54,56,58,59,60],
$$

不是连续的 56–60。五个候选均为关闭设施、$e_i=0$ 的观察成立。

另外，这份诊断是从原 pool 中找分数匹配的候选重构出来的，所有匹配误差为零；它支持机制解释，但不应扩写成重新独立认证了原始 selected-witness 身份。

**YA 的 max-block 竞争：也有明确证据。**

$$
s_{\mathrm{ind}}\widehat q_{\mathrm{YA}}>1
$$

足以解释单变量固定为何关闭。但这不是联合校准实现错误，而是共同阈值的取舍。

**“稠密 total 行造成 Mixed 慢 18.4%”：尚未被隔离。**

YA 同时改变了：

- 校准阈值；
- 单变量固定；
- pair rows；
- total rows；
- presolve、启发式和搜索轨迹。

节点数接近、总时间增加，只能支持该解释，不能证明它。尤其这里的“稠密行”只连接 24 个首阶段变量，而模型包含大量 recourse 变量；需要看 LP iterations、presolve reductions、root 时间等，不能仅凭“24 变量行”认定成本原因。

同样，97.79% 的组合剪枝不保证相应求解加速。固定 $y_i=0$ 可能直接消去关联的扩容和场景运输变量；聚合约束即使删除很多二元组合，也可能保留全部这些列。

### 3.2 最后一次 ≤1 core-hour 筛查：规格固定，不再加搜索网格

比较三个候选：

$$
\begin{aligned}
Y &: S_{\mathrm{ind}},\\
YP &: \max\{S_{\mathrm{ind}}/s_{\mathrm{ind}},
           S_{\mathrm{pair}}/s_P\},\\
YA &: \max\{S_{\mathrm{ind}}/s_{\mathrm{ind}},
           S_{\mathrm{pair}}/s_P,
           S_{\mathrm{total}}/s_T\}.
\end{aligned}
$$

**YP 必须重新联合校准。**不能把原 Y 区域和另一个独立校准的 pair 区域直接求交。

预算和数据：

- 使用现有 16 个开发目标；
- 同版本 Online-Cold＋三个 Cut-Only；
- 每臂 30 秒；
- 求解 allowance 合计上限：
  $$
16\times4\times30/3600=0.533\ \text{core-hour};
$$
- 剩余预算用于加载、校准、日志及必要检查；
- 不增加 classifier、CFM、尺度或 benchmark 参数网格。

可利用现有**合法见证的共同 pool**，对三种分数分别取最小值再校准，不新增 witness MIP。未知任务保持 $+\infty$。

同池同秩下，$q_{YP}\le q_{YA}$，但最终区域不一定有包含关系：YP 删除 total，同时较小的阈值可能收紧 individual／pair。因此，这次比较是在选择完整几何方案，不能把差异唯一归因于“删除一条稠密行”。

### 3.3 在筛查前就冻结真正的质量服务

我建议 Phase 1B 采用：

$$
r_{\mathrm{target}}=0.02,\qquad
r_{\mathrm{cut}}=0.01.
$$

于是受限域实际证书应满足：

$$
\frac{U_R-L_R}{U_R}
\le
1-\frac{1.01}{1.02}
=
\frac1{102}
\approx0.00980392157.
$$

这是为了给**真正的 2% 总质量目标**留出非零求解容差。

当前 $r_{\mathrm{cut}}=2\%$、solver gap $10^{-4}$ 对应的是 2.010201% 总质量，不是精确 2%。旧数据继续按旧契约报告，不能追溯改名。

最后一次筛查也应按新的 1% witness-quality 条件过滤合法见证，并记录实际 $T_{\mathrm{stat},2\%}$。不能看完结果后再在 1%／2% 之间选择更好看的版本。

**选择规则建议固定为：**

- 以两个开发制度等权的 30 秒 capped mean $T_{\mathrm{stat},2\%}$ 选择一个 $R^\star$；
- 若差距不足 5%，按 Y、YP、YA 的顺序选择较简单者；
- 不根据单一任务或单一最好中位数选胜者；
- 把其余方案保留为开发消融，不带着多个候选到确认集继续挑选。

因此，**我批准一次筛查，不批准现在直接宣称“Y＋PairOnly 已冻结为最佳结构”**。完整 YA 如果在正确服务端点上仍最好，也不应仅因完整求解 wall 较慢而预先淘汰。

---

## 四、一个可以直接实现的真正动态双向协议

### 4.1 冻结评分器，只让生成器和区域宽度在线变化

冻结：

$$
S_0,\ p_0,\ \text{scales},\ \mathcal P(C),\
r_{\mathrm{cut}},\ q_0.
$$

线上允许：

- 用已验证反馈更新 $Q_t$；
- 增大 $q_t$；
- 必要时切到全域。

不允许因为在线更新生成器，就顺手重拟合用于共形评分的 $p_0$ 或尺度。

现有 L2N 的 update_online 已提供轻量中心／尺度适配，可以先复用，无需新训练一个模型。主生成器仍应准确称为**现有 L2N 的 $y$ 边际＋LP completion**。

### 4.2 固定时间结构与候选额度

推荐只实现这一种协议：

| 时间段 | 学习分支动作 | LP completion 额度 |
| --- | --- | --- |
| 0–4 秒 | 初始生成、验证、受限域求解 | 4 |
| 4–12 秒 | 第一次反馈更新后继续生成、求解 | 6 |
| 12–24 秒 | 第二次反馈更新后继续生成、求解 | 6 |
| 24–30 秒 | 独立原域 $B_0$ 分支 | 不接受学习 warm start |

所有生成、LP、更新、模型重建和求解时间都包含在各时间窗内，不是额外加在窗外。

$B_0=6$ 秒为受保护预算，学习分支不能借用。其初态、seed、算法和预算在对应比较臂中一致。

可作出的保护声明是：

$$
J_{\mathrm{out}}\le J_{B_0,\mathrm{actual}},
$$

即不劣于本次独立 $B_0$ 实际找到的最好原问题可行解。**这不等于支配完整 30 秒 Cold。**

### 4.3 必须保留跨边界信息来源

如果所有候选先被 $R_t$ 拒绝，只有域内点才进入 LP completion，算法就无法观察“域外存在更好的可行点”。

因此，每个 epoch 的 LP quota 中保留 **2 个不按 $R_t$ 筛选的原始提案**；其余用于区域内候选。两种静态对照也获得相同的探针额度和费用。

当一个域外、已核验可行的候选，以至少 $10^{-3}$ 的相对幅度改善当前域内 incumbent 时：

$$
q_{t+1}
=
\max\{q_t,S_0(C,y_{\mathrm{probe}})\}.
$$

另外只保留一个预先冻结的退火触发器：

> 上一 epoch 无 $10^{-3}$ 相对改善，且提案拒绝比例达到 75%，则令 $q=+\infty$，之后不再收紧。

阈值可以作为本轮建议直接冻结，不再做一个动态控制参数网格。触发器不得读取 $L_{\mathrm{ref}}$、目标真最优、事后 regret 或确认集标签。

### 4.4 更新必须真正影响后续提案

当前 CRN cache 是静态模型用法。动态版本需要明确区分：

- 外生随机创新：由 target／archive／proposal index 决定；
- 生成器状态：由已验证的反馈决定。

更新后不能继续取更新前预缓存的未来 proposals。应记录：

纯文本

`innovation_id
generator_state_hash
proposal_id
raw_candidate_hash
region_epoch
domain_signature`

静态与动态最初相同；更新之后使用相同外生创新但不同模型状态。这样候选变化才可归因于反馈。

**只记录 update 次数、proposal shift 或“更新后发生过查询”，不足以证明动态机制对结果有贡献。**如果一个目标在第一次反馈之前就已经取得目标证书，后面的更新不能被计为该目标的动态收益。

### 4.5 外扩时，旧下界必须失效

从 $R_t$ 外扩到 $R_{t+1}$ 后：

- 旧可行 incumbent 可以保留并 warm start；
- 旧 restricted lower bound 通常不能作为新区域下界；
- 依赖旧域成立的 cuts 不能直接带入新问题；
- 新区域取得自己的下界；
- 已经建立的历史统计质量证书仍可保留；
- 原域 $B_0$ 的全局下界可以跨区域使用。

这应由 region_epoch 和 bound_scope 强制检查，而不是依赖注释。

在初始 ID 保留事件成立、且 $R_t\supseteq R_0$ 的条件下，任何后续自适应时刻仍保留该事件，不必每次外扩重新花一份 $\delta$。但这不把 ID 保证扩展为任意 OOD 保证。

### 4.6 必须有两种静态控制

至少保留：

1. **Monolithic Static-RQ：**固定 $R_0,Q_0$，连续运行；
2. **Epoch-Matched Static-RQ：**同样的时间窗、重启、LP quota、探针和 $B_0$，但不更新 $R,Q$。

否则，动态与静态的差异会混入重启策略和候选额度。

第一版可以采用分段求解和可行解 warm start，完整计入重建费用。HiGHS 官方接口提供 improving-solution 和 interrupt 回调，可用于反馈及时间控制；不要未经验证就宣称分段调用保留了原 B&B 树。[HiGHS Documentation](https://ergo-code.github.io/HiGHS/stable/callbacks/?utm_source=chatgpt.com)

---

## 五、跨赛道收敛：同意停止 B/C，但要改准负结果的范围

### 5.1 Track B 不能继续称为“完整 Paper 1 残余检验”

源码存在明确配置差异：

| 当前标签 | 实际配置 | 应作的解释 |
| --- | --- | --- |
| Full-Warm-Cascade-KG | acquisition_type="gate_power_vkg" | Warm single-slot gate-power KG |
| Cold-Cascade-KG | 同样为 gate_power_vkg | Cold single-slot gate-power KG |
| Full-CA-TS | 全 source prior、warm initialization、adaptive release | Archive-assisted TS，非最终稿定义的 archive-free CA-TS |
| matched Model B likelihood | Gaussian-margin HVD 更新＋精确二项末端 verifier | 不能把 terminal binomial gate 等同于搜索阶段的 binomial likelihood |

关键位置：

- [track_b_paper1_residual.py:1128](https://github.com/erzhu419/KG_op/blob/624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980/Bidirectional_Meta_Pruner/src/benchmarks/track_b_paper1_residual.py#L1128)；
- 同文件 1147、1168、1233、1573；
- Paper 1 后端的 [verification_kg.py:1285](https://github.com/erzhu419/KG_op/blob/624ee7bc7dac1a822c1ec64dcfb096ff3cc9b980/SC-OLH-KG/v2_or/acquisition/verification_kg.py#L1285) 与 1303 分别是 single-slot 和 eligible_cascade_kg 两条不同分支。

最终稿 Algorithm 1 和第 10 页明确区分了多槽 Cascade KG 与 target-only CA-TS；这也可在最终稿提取文本核对。

Residual arms 与其 single-slot 后端本身仍有可比性，精确二项末端认证也没有因此自动失效。**错误在于实验身份和宣称范围。**

不新增科学计算的处理方式是：

> 在当前 inventory prototype、冻结 warm single-slot KG／archive-TS 后端及所测预算下，未观察到可确认、可摊销的残余收益；最终稿完整 Cascade KG 与 archive-free CA-TS 的对照尚未完成。根据当前开发证据停止扩展 Track B。

不要把“没有显著性”写成“证明无收益”；也不要把未执行的完整基线写成已经通过的负结果检验。

### 5.2 B 的派生报告还需两项零求解修正

一是把机器字段 POSITIVE_RESIDUAL_SIGNAL_OVER_FULL_PAPER1 改为新的派生结论。保留原始哈希文件，正式分析输出使用 INCONCLUSIVE。

二是 8 个独立目标的区间使用了 $1.96\,SE$，而 p 值使用 t 检验。与该检验一致，应使用：

$$
t_{7,0.975}=2.3646.
$$

例如保存的 $+0.030924$ 点估计，对应区间应约为：

$$
[-0.08893,\ 0.15078],
$$

而不是较窄的正态近似区间。结论仍然是不确定，修正不会改变停止决策。

B 的费用遗漏也意味着 **2.745 core-hours 是已计量部分的合计，不是完全闭合的总费用**。可从既存 scheduler receipts 补总 worker wall；无法恢复的部分标记缺失，不能填零。因为 B 当前已经 Not dom.，补上遗漏成本不会把它变成经济性正结果。

### 5.3 C 的停止决定成立，但不能称根因已被干净隔离

逐目标摘要支持：

- Contextual Dynamic 与 Static 的平均 capped objective 改善仅约 $0.000976$；
- 二者可行率相同；
- 标为 Unconditional 的方法对 Dynamic 在 8/8 目标上 capped objective 更好。

停止扩张是合理的。

但需要改三种表述：

1. Unconditional-Gen 实际调用了 SCBO＋unconditional $Q$，应准确命名。
2. “20 个训练任务、57 维 context 导致过拟合”是合理假说，没有被样本量／模型容量／损失函数消融单独识别。
3. 当前 generator CV 使用多个样本的坐标均值到单一参考解的 MSE；在多峰路径问题中，均值轨迹可能穿过障碍。这本身就是模型选择目标与实际 utility 不一致的可能来源。

正确结论应限定为：

> 当前 56 维 rover、指定档案规模、200-query 预算与条件模型实现未通过 micro-gate；数据与条件估计不稳定及跨模式表示失配相一致，但尚未隔离各因素的因果作用。

**同意 B/C 零新增集群预算。**把它们保留为“按预定停止规则终止的开发诊断”，而不是普遍适用边界定理或完整前作的否定证明。

---

## 六、Phase 1B 精确冻结规格

### 6.1 任务、模型与预算

| 项目 | 建议冻结值 |
| --- | --- |
| 主问题 | 两阶段随机 CFLP，$I=24,J=48,S=32$ |
| Primary | $\gamma=1.35,\lambda_F=2.5,\xi=0.03,\bar e=0.20K,\lambda_E=1.0$ |
| Mixed | 同上，改为 $\bar e=0.40K,\lambda_E=2.5$ |
| 主档案规模 | **两族统一 $M_{\mathrm{src}}=120=60$ train＋60 cal** |
| 外层档案 | **4 套独立新档案／族**，不是同一 source pool 的 bootstrap 冒充独立获取 |
| 测试任务 | **72 个全新 ID targets／族**；同一组 targets 与四套档案交叉 |
| OOD | 每个 ID target 对应一个冻结变换后的 OOD context |
| 主评分器 | L1：`max_rank=8, ridge_alpha=1.0, min_std=0.03`；OOF 标尺规则冻结 |
| 主生成器 | L2N $y$ 边际：`latent_r=6, hidden_dim=64, n_epochs=120, Heun, ode_steps=16` |
| 几何 | 最后一次筛查选定的单个 $R^\star$；不得在确认目标上切换胜者 |
| 校准 | $\delta_{\mathrm{cut}}=0.05$，主列 split-conformal，$n=60,k=58$ |
| PAC | $k=60$ 作为明确区分的 PAC 阈值诊断；不把主列改称固定档案 95% 条件保证 |
| 质量预算 | $r_{\mathrm{cut}}=0.01,\ r_{\mathrm{target}}=0.02$ |
| 在线 horizon | $\tau=30$ 秒，实际总费用与截止后尾部另记 |
| 参考求解 | 单任务 60 秒，保存 $L_{\mathrm{ref}},U_{\mathrm{ref}}$ 和未闭合状态 |
| 动态预算 | 学习分支 24 秒＋独立 $B_0=6$ 秒；LP quota $4+6+6$ |
| 环境 | 锁版 highspy／NumPy／Torch；CPU-only、单线程 worker |
| Phase 1B 算力上限 | **130 core-hours**，剩余 Track A 总预算继续保留作后续必要工作 |

统一 Mixed 到 M120 是为了减少“经济制度差异”和“calibration 最大值／分位数差异”的混杂。它是下一阶段预先声明的设计，不是对旧 M50 结果的追溯修正。

两个所谓 family 仍是**同一个 CFLP 生成器的两个经济制度**，不能写成两个完全不同的运筹问题类别。

### 6.2 对照臂与档案公平

建议主配置最多十臂：

1. Online-Cold；
2. Full-Domain＋$Q_{60}$＋LPComp；
3. Full-Domain＋$Q_{120}$＋LPComp；
4. 最近上下文检索＋同款 LPComp／完整域求解；
5. $R^\star$ Cut-Only；
6. Monolithic Static-$R^\star Q$；
7. Epoch-Matched Static-$R^\star Q$；
8. Dynamic-$R^\star Q$；
9. 固定各半学习预算的 Cut／Gen Portfolio；
10. 若 $R^\star\neq Y$，保留 Y Cut-Only 结构基线；重复臂合并。

这里同时保留：

- **相同训练子集：**$Q_{60}$，用于隔离区域作用；
- **相同总档案获取预算：**不需要 calibration 的 $Q_{120}$ 可以使用全部 120 个源任务。

不能让无需 calibration 的基线也被迫浪费一半档案。与此同时，$Q_{120}$ 的训练结果不得反向进入需要独立 calibration 的评分器或 $Q_{60}$。

按最保守的全部满时限估算，十臂、两种制度、ID／OOD、四套档案：

$$
72\times2\times2\times4\times10\times30/3600
=96\ \text{core-hours}.
$$

加上源档案、参考解、拟合与校准，130 core-hours 是有余量的有限上限。实际完成费用仍以 worker receipts 为准。

### 6.3 主动 OOD：保留总需求，改变空间配置

我建议替换“所有需求同时乘 1.25”作为主要恢复压力源，采用**局部需求重分布**。

对每个基础任务，由 target hash 固定选择一个区域 $g$。设：

$$
w_j=
\begin{cases}
1.6,&j\in g,\\
0.88,&j\notin g.
\end{cases}
$$

再按每个场景归一化：

$$
d'_{sj}
=
d_{sj}w_j
\frac{\sum_jd_{sj}}{\sum_jd_{sj}w_j}.
$$

这样每个场景总需求保持不变，避免轻易退化成“几乎全开、一个节点”的全局需求压力任务，同时改变空间配置和设施替代关系。

开发预检只检查公开结构：例如 8 个开发任务中至少 6 个初始 $R_0$ 非全域。**确认集抽出后不得按真最优是否被剪、是否 binding、是否困难或是否有利于新方法筛选任务。**

全部 OOD 结果照报，再给 active-binding 子集的描述性分层。若该预检仍未产生实际局部化压力，就不能把这一切片叫退火恢复检验，也不追加一个参数搜索网格。

### 6.4 三种时间与实际证书

对每个 region epoch，保存真实上、下界及其 scope。

#### 发现时间

$$
T_K
=
\inf\{t:U_t\le1.02L_{\mathrm{ref}}\}.
$$

这是事后审计端点，不得进入在线控制。

#### 统计质量时间

在 ID 校准前提下：

$$
v_R^\star\le1.01v^\star,
\qquad
U_R\le\frac{1.02}{1.01}L_R
$$

即可推出：

$$
U_R\le1.02v^\star.
$$

因此：

$$
T_{\mathrm{stat},2\%}
=
\inf\left\{
t:
U_R(t)\le\frac{1.02}{1.01}L_R(t)
\right\},
$$

同时要求数值验收、域／subject 相容和有效 bound scope。取得更强的全局 2% 证书也可以交付该服务。

#### 全局质量时间

$$
T_{\mathrm{global},2\%}
=
\inf\{t:U(t)\le1.02L_{\mathrm{global}}(t)\}.
$$

全局 $10^{-4}$ gap 证明另列，不能与全局 2% 服务混写。

可以统一采集 anytime traces，但必须区分：

- 可由在线可见证书实现的提前停止费用；
- 为采集后续轨迹实际支付的实验费用。

OOD 上不能引用 ID 校准概率，$T_{\mathrm{stat}}$ 应标为不适用；继续报告 $T_K$、原模型可行性、$B_0$ 保护和真正全局证书。

---

## 七、固定三项 Holm 检验与停止规则

### 7.1 独立样本单位

每族的 72 个基础 targets 是主要独立单位。四套档案在同一 targets 上交叉，不产生 288 个新的独立任务。

对比较 $j$，先计算：

$$
D_{f,i}^{(j)}
=
\frac14\sum_{a=1}^{4}
\left[
\min(T_{b_j,fia},30)
-
\min(T_{D,fia},30)
\right].
$$

未交付服务的运行按 30 秒计入，并单列交付率。主总体定义为两个经济制度等权：

$$
\Delta_j=
\frac12
\left(
\overline D_{\mathrm{Primary}}^{(j)}
+
\overline D_{\mathrm{Mixed}}^{(j)}
\right).
$$

推断以 target 为单位，保留四个 archive 的整组配对向量。可以使用预先固定的配对学生化检验／分层 bootstrap；不要把重尾运行逐行当独立样本。

主结论应限定为**对这两种预注册制度等权总体、条件于四套冻结档案的效果**。各 archive、各制度单独报告稳定性，不能把 pooled 显著写成两族各自显著。

### 7.2 三个主命题固定如下

主端点统一为 ID 上的：

$$
Y=\min(T_{\mathrm{stat},2\%},30).
$$

| 主命题 | 要回答的问题 | 比较 |
| --- | --- | --- |
| $H_1$ | 动态方法是否超过强生成单腿？ | Dynamic vs Full-Domain $Q_{120}$＋LPComp，以及最近邻＋LPComp |
| $H_2$ | 动态方法是否超过区域单腿？ | Dynamic vs $R^\star$ Cut-Only |
| $H_3$ | 动态反馈是否超过静态组合和简单组合策略？ | Dynamic vs Monolithic Static、Epoch-Matched Static、固定 Portfolio |

对包含多个比较的命题，用 intersection–union 方式：

$$
p_1=\max(p_{1,\mathrm{Q120}},p_{1,\mathrm{NN}}),
$$

$$
p_3=\max(p_{3,\mathrm{mono}},
         p_{3,\mathrm{matched}},
         p_{3,\mathrm{portfolio}}).
$$

再对 $p_1,p_2,p_3$ 做 **Holm，family-wise $\alpha=0.05$**。

这是真正固定的三个科学命题，不是运行很多比较后挑三个显著结果。$T_K$、全局证书、节点和体积等作为预注册次要端点，不参与临时替换主端点。

实践价值门槛建议为：除统计证据外，主要比较的 pooled capped-mean 改善至少达到 **10%**。如果只有统计上很小的改善，不足以支持昂贵闭环的工程必要性。

### 7.3 72 不是自动功效保证

在 Holm 最严格门槛附近，$n=72$ 通常只能较有把握地检测约 0.35 个配对标准差量级的单侧效应。它不保证识别任意 5% 或 10% 的改善。

即使 72/72 保留：

- 单个固定模型的单侧 95% 二项下界约为 0.959；
- 两族同时处理约为 0.950；
- 再要求四档案×两族八个同时下界，则约为 0.932。

因此，不需要为了一个漂亮的“全部 95%”数字继续加样本；应正确限制结论。

OOD 的预注册非劣审计建议继续采用：

- capped $T_K$ 相对 Cold 的允许开销：10%；
- 质量命中率的允许下降：5 个百分点；
- 用基础 target 层级的配对区间判断。

它属于单列的次要非劣审计，不属于上述三个 ID 主命题；不能宣称一个 Holm3 已覆盖所有端点、所有档案和所有 OOD 判断。

### 7.4 动态失败时的预定处理

如果 $H_3$ 不通过，或者大量目标在首次反馈前已经取得证书：

- 不再用 update 次数为双向机制辩护；
- 不新增反馈频率、classifier 或 OOD 参数网格；
- 将胜出的静态结构化方法作为主方法；
- 明确撤回动态优越主张。

**Phase 1B 的任务是允许 G3 被否定，而不是保证它被做成阳性。**

---

## 八、OR 定位与最终放行清单

收敛到 Track A 是合理的，但会改变论文应承担的原创性任务。

ConPaS 已经研究预测并固定整数变量、求解缩减 MILP；因此“二元生成＋限制域求解”本身不够。[proceedings.mlr.press](https://proceedings.mlr.press/v235/huang24f.html?utm_source=chatgpt.com)

Clarke–Stellato 2026 已经直接研究用共形方法控制混合整数优化提前停止的解质量；因此“统计近优停止”这个概念也不能单独承担新颖性。[arxiv.org](https://arxiv.org/abs/2602.01476?utm_source=chatgpt.com)

你们目前最值得深化的是：

1. **保护近优解集合及其二元投影，而非某个任意代表解；**
2. **允许不对称、自适应见证计算的上界支配校准；**
3. **离散几何表达、变量消元和实际 LP/MIP 成本之间的结构关系；**
4. **带明确 bound scope 的自适应局部化与可执行质量服务。**

这些方向可以组成一篇聚焦的 OR 研究，但当前仍未证明动态闭环具有必要性。两种 CFLP 经济制度上的确认也不等于跨问题类别普适性。外部强基线和有内容的结构性理论仍是后续投稿要求，停止 B/C 不会取消这些要求。

### 最终条件放行：只剩以下六项

1. **几何补丁：**修生产 fallback、近似并列 closure，接入 BinaryAggregateCutDomain tracker；通过本文两个确定性反例。
2. **证书补丁：**用实际上下界、域／subject 和时刻定义服务交付；修复 N_BE_R/stat/global 的资格门槛。
3. **预算补丁：**统一绝对 deadline，区分实际时钟与成本重放；补 legacy LP 调用。
4. **零重解报告收尾：**导出既存逐臂 status／bound／gap／certificate 表；修 B 的基线身份、CI、headline，修 C 的名称和因果表述。
5. **一次 ≤1 core-hour 筛查：**按冻结质量服务比较 Y／YP／YA，选定唯一 $R^\star$，不再追加参数轮次。
6. **动态契约微验证：**确认更新影响后续候选、存在跨边界信息、外扩撤销旧 restricted bound 使用权、$B_0$ 预算受保护；随后锁定新 source snapshot 和 manifest。

**以上完成后，即可按冻结规格启动 Phase 1B，不需要再增加一轮开放式方法筛查。**

本轮最重要的战略决定应当是：**A 继续做独立确认，B/C 停止追加投入；动态机制接受一次严肃的可证伪检验。**如果最终胜出的是静态的集合校准与结构化局部化，就按实际胜出的机制写论文，不能让“Bidirectional”这个预先命名反过来决定科学结论。

manuscript.txt文档打开文件
