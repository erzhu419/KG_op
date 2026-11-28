# 03. 完整研究执行计划、实验设计与定量闸门（v1.2.2）

> **v1.2.2 升级要点**：吸收 GPT-6 Pro Round 1–2 源码与 Pilot 复核规范——① 48 实例 `24/48/32` 集群原生难度 Pilot + Option-B 18 实例配对扩容小扫（$\bar{e}_i=0.40 K_i,\; \lambda_E\in\{2.5,4.0,5.5\}$，含逐设施 $r_i$ 内点分布 $f_{\mathrm{low}}/f_{\mathrm{int}}/f_{\mathrm{high}}$）；② 严格拆分三个求解时间口径（$T_{\mathrm{gap},r}$、$T_{\mathrm{cert},r}$、$T_{K_r}$ 及真最优命中区间 $[H((1+r)U_{\mathrm{ref}}), H((1+r)L_{\mathrm{ref}})]$）；③ Phase 1A 并列对比 Pool-only vs Pool+2.0s Short-MIP（支持分位数自适应精修），并提前纳入三种完整域 warm-start 及**固定 $y$ 的 LP completion 对照**（区分验证 LP 与完成 LP 计费）。

---

## 一、四赛道全测版图与两阶段漏斗战略

### 1. 四个测试赛道规格（保留全部结构递减维度）
- **Track S（可控合成反例与机制台 — 统一 6 类反例 ID + 1 sanity）**：
  1. `boundary_optimum`：默认软排序不得硬删原问题边界最优 $x^\star = \alpha$；
  2. `hidden_external_valley`：验证全域样本实际进入评估且独立 $B_0$ 基线轨迹与确定性路径保护生效；
  3. `symmetric_multiple_optima`：验证集合级分数 $\overline{S}_i$ 不依赖任意代表点，且正确检测/处理 $q_b < 1/2$ 产生的空二元允许集；
  4. `multimodal_switch`：验证模式盒并集同模式联合分数及精确 `SamplingSemantics`（绝不把投影冒充条件采样）；
  5. `thin_or_fragmented_feasible_set`：验证零测度等式可行集下显式报告可达性前提不适用，并在提供有效 repair 时区分距离与目标增量单位；
  6. `increasing_effective_rank`：验证满维或离散解码过程不误套固定模式低维 Lipschitz 覆盖结论；
  - 附加：`unimodal_low_rank_sanity` 作为端到端基线 sanity 子例。
- **Track A（灰箱两阶段随机容量设施选址 / 网络设计 — 独立 OR 结构主入口）**：一阶段为二元开厂 + 连续扩容，二阶段为**连续运输 LP recourse**（结构上明显不同于 Paper 1 的连续容量 joint-stockout 仿真）。先以 12 设施、8/32 有限场景做 Phase 0 微原型 profiling，据实测耗时再标定 Phase 1A/1B 规模（如 24/48 设施）；由锁版 `highspy` 生成完整 `TruthRecord`，严格比较**同质量门槛耗时 / 同证书级别**，受限域 dual bound 严禁冒充原问题全局下界。
- **Track B（高维随机仿真 + 有限样本统计认证 — 诚实前作残余检验场）**：
  - **Paper 1 完整已暴露数据排除清单（仅作回归与开发参照，严禁充当独立确认集）**：包括 Paper 1 的 **86 个主 DES 任务池、24 设施网络、Tandem 扩展、72 个预测诊断任务、原生 SimOpt 单实例多流，以及全部历史预算与偏移面板**。Paper 2 的确认评估必须使用**全新生成的独立源档案与未触碰目标确认池**；
  - **强前作与似然公平铁律**：完整 Paper 1（含 $\psi_C(x)$、源响应先验、DCT 模板、目标精英候选、在线拟合、Mallows 收缩、模板退出与方差回退）以及轻量 `CA-TS` 必须保留为主基线，绝不用删去适应机制的 `Static-Prior` 替代 Paper 1；若使用二元反馈，必须对所有方法固定匹配的二项约束似然（如 Model B），严禁让 Paper 2 用正确二项似然而只对比错设 Gaussian-link 版本。
- **Track C（纯黑箱高维非凸约束参数化族）**：采用公开参数化的工程/控制黑箱族，显式定义公开上下文 $\phi(C)$ 并附“打乱上下文 / 隐藏机制变化”负对照；无真全局最优时返回 `MetricAvailability.NOT_AVAILABLE` 而不伪造 global regret。

### 2. 两阶段漏斗（防范围爆炸，保 OR 聚焦）
- **阶段 I（诊断发现，Phase 0 + Phase 1A）**：全测 S/A/B/C、三版石笋（`L1 / L2-Analytic / L2-Neural`）与四档 $M_{\mathrm{src}} \in \{8, 20, 50, 120\}$，但每赛道先锁定 **1 个原生维数** 跑全模型/全 $M$ 扫描（CrossDim 独立为外推诊断侧栏），用 $n=12\text{–}20$ 开发目标识别机制与失败域。
- **阶段 II（独立确认与 OR 收敛，Phase 1B + Phase 2–4）**：冻结主方法、主对比家族、效果阈值、OOD 类与停止规则后，在**全新未触碰确认集（$n_{\mathrm{test}} \ge 60$）+ 独立外层档案重抽**上验证 G1–G5，围绕**“同信息/同风险/同质量下 $(R(C), Q(\cdot\mid C))$ 的真实残余求解价值”**收敛成稿，并补齐外部强基线（Track A：`Predict-and-Search`、`ConPaS`、`Neur2SP`、完整域 `highspy` 热启动；Track B/C：`SCBO`、`TuRBO/BAxUS/LA-MCTS` 公开约束 wrapper、完整 Paper 1 `CA-TS` / `warm Cascade KG`）。

---

## 二、分阶段里程碑

### Phase 0：契约冻结、G0 反例核验与 12 设施 `highspy` 7 项 Profiling（Round 1 立即执行）
1. 落实 `src/core/interfaces.py`、`src/stalactite/`、`src/stalagmite/`、`src/rendezvous/` 全部 v1.2.1 契约；
2. 在独立隔离 `.venv_bmp/` 部署锁版 `highspy`（严禁触碰 Paper 1 环境）；
3. **100% 通过 G0 契约断言**（覆盖全部 6 类统一 Track S 反例 + sanity；注意“100% 通过”指契约断言全部成立，不要求短随机运行必找隐藏谷或 L2 必赢）；
4. **输出 12 设施、8/32 场景 7 项微原型 Profiling 报告**：
   - ① 原问题 primal、dual、gap、容差、可行性与整数残差及求解器状态；
   - ② 固定一阶段后的连续 LP recourse 验证耗时；
   - ③ 离线 $\varepsilon_{\mathrm{opt}}$-近优集合见证 $\overline{S}_i$ 构造成本（全额计费）；
   - ④ 真实 `setSolution` 四级日志（API 调用成功 / 候选有效可行 / HiGHS 实际加载 / 相对冷启动是否改善）；
   - ⑤ 完整域与受限域证书分离（验证受限域 dual bound 绝不冒充原问题下界）；
   - ⑥ 逐项成本与失败记录（生成、筛选、投影、repair、子求解、验证、重试，保留超时与数值失败）；
   - ⑦ `highspy`/NumPy/PyTorch 版本、单线程配置与实例/场景哈希。

### Phase 1A：Track A 原生难度 Pilot + 开发诊断漏斗（集群 `node001–node006`，`vram=0`，单线程 worker）
- **Track A 原生难度 Pilot（48 实例 = 8 单元 × 6 独立实例）**：$I=24, J=48, S=32$（6 区域 × 每区 8 客户、2 对近替代设施），精确按有限场景需求归一化 $\gamma \in \{1.15, 1.35\}$、$\bar e_i = 0.20 K_i$、$\lambda_F \in \{1.0, 2.5\}$、$\xi \in \{0.03, 0.12\}$，60s cold HiGHS cap；按求解结构（中位 5–30s、多数在 60s 内闭合、$T_{2\%}$ 可测、无退化全开/全关）冻结任务分布（严禁按新算法胜负选族）；需求压力 OOD 切片冻结容量/成本后仅缩放需求 $d^{\mathrm{OOD}} = 1.25 d^{\mathrm{ID}}$。
- **9 核心诊断臂 + 提前引入 Track A 完整域热启动对照 + 见证成本对比**（Track A 总算力封顶 180 core-hours）：
  - 9 核心臂在原生维数 × 4 档 $M_{\mathrm{src}}$（`4/4, 10/10, 25/25, 60/60`）× 偏移切片上的开发相图（$n=16$ 目标/slice × 3 slice = 48 开发目标）；
  - 在 $M_{\mathrm{src}} \in \{20, 120\}$ 的 ID 目标上**提前加入三种生成器的完整域 `highspy` + 同生成器/同 repair warm-start 对照**（尽早隔离初始 incumbent 增益与统计区域增益），并加入**结构性 LP completion 对照**（相同生成 $y$ 上对比“生成完整 $(y,e)$”与“固定 $y$ 联合优化连续扩容 $e$ 与全部场景 recourse 的完成 LP”，严格区分验证 LP 与计费子求解完成 LP）；
  - 严格区分三类近优耗时指标：$T_{\mathrm{gap},r} = \inf\{t: (U_t-L_t)/|U_t|\le r\}$、$T_{\mathrm{cert},r}=\inf\{t: U_t\le (1+r)L_t\}$、$T_{K_r}=\inf\{t: U_t\le (1+r)L_{\mathrm{ref}}\}$（事后同质量门槛比较，严禁向算法泄露 $L_{\mathrm{ref}}$）；
  - 对比 **Pool-only**（原求解 callback 最后 32 个去重 improving incumbents + 最终 incumbent）与 **Pool + 2.0s Short-MIP**（及分位数自适应精修；每 60-task 批次总见证治理上限 180s，按相对质量 $r=0.02$ 内集 $K_r(C)=\{x: J(x) \le (1+r)L(C)\}$），以实际在线节约计算见证边际回本 $N_{\mathrm{BE}}^W$；
  - 固定样本数 $N=256$（关键格 $N=1024$）独立诊断无偏区域质量 $\hat{\rho}$，不以序贯拒绝运行比例充当无偏估计。

### Phase 1B：冻结独立确认、双口径档案公平比较与残余归因（集群 `node001–node006`）
- **双口径公平档案比较（红线 5）**：严禁 Paper 2 用 120 源任务而 Paper 1 固定用 6 个，必须同时报告：
  1. **相同总源任务获取预算**（不需要校准的基线可使用全部可用档案，透明呈现训练/校准分裂代价）；
  2. **相同训练子集**（隔离数据量差异，纯粹比较模型与新增机制，严格守住校准独立性）。
- **7 项通用公平归因对照**（修正后的完整析因为 $2 \times 3 \times 2 = 12$）：同恢复下 `Cut × Gen` 交互 $I$、`Static Cut+Gen`、单更新几何 / 单更新生成、完整域 `highspy` + 同生成器 warm-start、最近上下文检索 + 同 repair、固定各半预算 `Cut/Gen Portfolio`、`Gen-Only` + 同全域恢复通道。
- **Track B 冻结前作后端的 7 行残余贡献表（红线 4，落于选定主配置）**：

| 比较项 | 需要回答的核心独立性问题 |
|---|---|
| 完整 `CA-TS`（同 $\psi$、匹配二项似然） | 新系统是否超过同摘要的轻量强基线？ |
| 完整 `warm Cascade KG`（含在线收缩与源释放） | 新系统是否超过真实完整前作？ |
| target-only `cold Cascade KG` | 改善来自采集规则还是档案信息？ |
| 固定前作后端 + **新生成器 $Q$**（无新区域） | 新 $Q$ 单独残余贡献多少？ |
| 固定前作后端 + **新区域 $R$**（保留旧 proposal/DCT） | 新 $R$ 单独残余贡献多少？ |
| 固定前作后端 + 静态 $(R, Q)$ 组合 | 是否根本不需要新增闭环更新？ |
| 固定前作后端 + 联合更新 $(R, Q)$ | 联合更新是否超过静态组合、单腿与 portfolio？ |

- **确认功效与簇结构纪律**：进入 Phase 1B 前明确区分为“检验实现与名义 5% 风险一致”还是“经验确认实际风险严格低于 5%”（因真实 5% 风险下 60 次零失败概率仅 $0.95^{60} \approx 4.6\%$，后者需预设风险余量与样本功效）；跨档案重抽须保留外层簇结构，不得把共享同一档案的目标池强行合并为独立二项样本。

### Phase 2–4：OR 级理论深化、多域外推与独立投稿交付
- 在 Phase 1 实证胜出的运筹结构上深化原创理论证明，完成 CrossDim 外推与外部强基线；
- 核算**全成本源档案回本任务数** $N_{\mathrm{BE}} = \lceil (T_{\mathrm{archive}} + T_{\mathrm{fit}} + T_{\mathrm{witness}}) / (T_{\mathrm{base}} - T_{\mathrm{online}}) \rceil$（明确声明这是对 Paper 1 EC Table EC.27 源调用回本分析的全过程成本扩展，而非首次提出回本概念，并分列“历史档案自然存在”与“专门生成源解”双情景，质量不支配时标 `Not dom.`）；
- 投稿 *Operations Research* 时同步提交 Paper 1 关联稿与一页《继承与新增贡献对照矩阵》。

---

## 三、定量 Kill Gates（G0–G5 预注册验收标准）

> 注：未达目标质量的运行必须保留为删失/失败（使用 Restricted Mean Time-to-Target 或固定失败惩罚并单列成功率），严禁只对成功运行取平均。

| Gate | 验收条件 | 未通过处置 |
|---|---|---|
| **G0 数学与接口契约** | 全部 6 类统一反例 + sanity、二元固定（含 $q_b<1/2$ 空集）、四态验证/部署、7 态采样语义、共享 $\delta_{\mathrm{verify}}$ 账本、P0-1 见证校准、`TruthRecord` 及 12 设施 7 项 profiling 100% 通过 | 暂停集群派发，先修契约与接口 |
| **G1 保留保证有效** | 正确区分边际覆盖与 PAC 对象、混合联合阈值、逐层见证审计；按预设检验口径（一致性检验 vs. 带余量严格 $<5\%$ 功效设计）与正确独立抽样单位评估（单档案条件审计 + 跨档案簇感知区间） | 查泄漏、交换性或误用硬割；不虚报确认 |
| **G2 剪枝净效用** | 同一底层搜索器下，满足保留约束后同质量门槛 / 同证书级别 time-to-quality 有实质改善（体积比/固定率仅作诊断） | 重做分数/几何（集合分数或模式盒并集） |
| **G3 双向互补与残余价值** | 至少一类非合成 OR 族在独立确认中同时优于强单腿（含同恢复）、静态组合、各半预算组合与（Track B 下）完整前作基线（固定检验族 Holm 校正） | 撤回双向优越主张，诚实转向实际胜出机制 |
| **G4 OOD 非劣效与恢复** | 在预注册偏移族上相对同预算 baseline 满足预注册非劣效界（绝不用 $p>0.05$ 冒充非劣）；在 `hidden_external_valley` 上验证全域访问与确定性 $B_0$ 保护生效 | 收窄适用域、加大 $\eta_B$ 保护比例或改进偏移处理 |
| **G5 全成本经济性** | 离线训练/校准/见证与在线生成/投影/修复/子求解/认证/重试全额计费，透明报告 $N_{\mathrm{BE}}$（含 `Not dom.` 判定）及档案自然存在情景 | 不宣称端到端加速或普遍经济价值 |
