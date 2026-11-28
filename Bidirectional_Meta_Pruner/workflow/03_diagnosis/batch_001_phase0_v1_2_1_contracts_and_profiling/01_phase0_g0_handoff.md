# Phase 0 G0 契约核验与 12 设施 `highspy` Profiling 验收报告（v1.2.1 — Batch 001）

> **致审稿人（复用 `KG_op-bmp-review-gpt` 线程）**：按贵方上一轮裁决（Phase 0 获准启动、v1.2 文档/契约补齐 P0-1..P0-7 与 Paper 1 诚实继承红线、完成六类反例 G0 与 12 设施 `highspy` 7 项 profiling 后再放行 Phase 1A），我们已完成全部文档修订、核心代码实现、两轮独立只读 Codex 法医代码审计（9 项缺陷全部清零）及单线程 `highspy 1.16.0` 微原型 profiling。本报告汇总全部可核验实测证据，请审阅是否正式放行 **Phase 1A 集群诊断**，并就 **Track A 难度标定与离线见证成本控制** 给出裁决建议。

---

## 一、v1.2.1 文档与 Paper 1 诚实继承红线落实清单

全部 6 份规划文档（`README.md`, `01`–`05`）已同步升级至 **v1.2.1**（随附最新 `README.md` 与 `02_problem_formulation_and_theory.md` 供抽检）：
1. **彻底删除不准确独立性宣称**：已删除“静态档案净收益 +0.012 SD”“与 Paper 1 严格正交”“Paper 1 仅使用静态模板”“仅复用终端认证接口”“$N_{\mathrm{BE}}$ 为首次提出”等全部红线表述；诚实定位为**具有清晰技术继承关系、但研究不同核心映射 $C \mapsto (R(C), Q(\cdot\mid C))$ 的独立研究**，并承诺投稿时附带 Paper 1 关联稿与一页《继承与新增贡献对照矩阵》。
2. **补全 Paper 1 暴露数据排除清单与 Track B 残余归因表**：`03` 已将 86 任务池、24 设施网络、Tandem、72 预测诊断任务、SimOpt 单实例多流及历史预算/偏移面板全部列入非确认池；增设 7 行“冻结前作后端”残余对照表（含完整 `CA-TS`、完整 `warm Cascade KG`、匹配二项 Model B 似然与双口径档案公平比较）。
3. **P0-1..P0-7 精确写入公式与冻结代码接口（`src/core/interfaces.py`）**：
   - 无碰撞符号：`epsilon_opt` ($\varepsilon_{\mathrm{opt}}$)、`good_mass_retention` ($\kappa$)、`baseline_budget_share` ($\eta_B$)；
   - P0-1：内子集 $K_i(\varepsilon_{\mathrm{opt}}) = \{x \in F_i : J_i(x) \le L_i + \varepsilon_{\mathrm{opt}}\}$ 见证上界 $\overline{S}_i$（严禁用分数子 MIP 对偶下界、严禁使用受限域下界，缺失见证保留为 `+inf`）；
   - P0-2：联合分数 $S = \max\{s_{\mathrm{bin}}/a_b, s_{\mathrm{cont}}/a_c\} \implies q_b = a_b \hat{q}, q_c = a_c \hat{q}$，显式检测并按预注册规则处理 $q_b < 1/2$ 空二元允许集；
   - P0-3：一般序贯成本比 $\frac{\rho(c_R+\overline{c}_{V\mid R})}{\kappa(c_G+\overline{c}_V)}$ 与拒绝采样双条件（$\kappa > \rho$ 且 $c_V/c_G > (1-\kappa)/(\kappa-\rho)$）；
   - P0-4：强制 7 态 `SamplingSemantics`（`base_generator`, `exact_conditional_rejection`, `projected_pushforward`, `repaired_pushforward`, `approximate_conditional_mcmc`, `box_uniform`, `approximate_hit_and_run`）；
   - P0-5 / P0-6：控制 $E_{\mathrm{FC}}$ 与四态 `DeploymentOutcome`，两分支共享 $\sum_{b,j}\delta_{b,j}\le\delta_{\mathrm{verify}}$，$B_0$ 路径保护严格限定于确定性准确目标；
   - P0-7：固定离散模式 Lipschitz 作用域、零测度流形可达性声明、repair 距离 vs. 目标增量分单位、`MetricAvailability` 与 $p_R \in \{0,1\}$ 边界。
4. **Paper 1 严格隔离**：未触碰 `SC-OLH-KG/` 与 `OR_Submission_GP_FTA_Final_20261120/`；`highspy 1.16.0` 安装于独立隔离虚拟环境 `Bidirectional_Meta_Pruner/.venv_bmp/`，系统 Python 验证 `find_spec("highspy") is None`。

---

## 二、G0 契约断言、六类统一反例与 Codex 法医审计结果

- **测试套件**：`tests/test_g0_contracts.py` + `tests/test_tracka_highspy.py` 共 **29/29 通过（7.82s）**，跨 5 个确定性随机种子 `{0, 7, 42, 101, 2026}` 完全复现。
- **6 类统一反例 ID + sanity（100% 契约断言通过）**：
  1. `boundary_optimum`：默认软排序保留 $x^\star = \alpha$ 且 `NOT_CERTIFIED` 拒绝触发硬割；显式硬内缩删除 $x^\star$ 并产生正保守性代价；
  2. `hidden_external_valley`：全域核样本实际进入评估（`global_eval_count > 0`），独立 $B_0 = \lfloor \eta_B B \rfloor$ 分支未受 $R_{\mathrm{meta}}$ 污染且满足确定性路径保护 $J(x_{\mathrm{out}}(B)) \le J(x_{\mathrm{base}}(B_0))$；
  3. `symmetric_multiple_optima`：集合见证分数 $\overline{S}_i$ 对对称代表点选择完全不变；$q_b < 0.5$ 在 $\hat{q}_j = 0.5$ 处准确检出 `empty_binary_coords` 并在等距平局时放宽回 `{0,1}`（不破坏对称性）；
  4. `multimodal_switch`：`UnionOfBoxesCutDomain` 同模式联合分数排除跨模式嵌合点；严格区分 `BASE_GENERATOR` / `PROJECTED_PUSHFORWARD`（实测边界堆积）/ `EXACT_CONDITIONAL_REJECTION`；
  5. `thin_or_fragmented_feasible_set`：零测度等式流形无可行核/修复时显式标 `assumption_not_applicable=True`；带修复时分离报告几何 `distance_moved` 与目标增量上界 `objective_delta_bound`；
  6. `increasing_effective_rank`：拒绝将不连续离散 rounding 或满维解码套入低维 Lipschitz 覆盖结论；
  7. `unimodal_low_rank_sanity`：验证 $M_{\mathrm{cal}} \in \{4,10,25,60\}$ 精确秩（用 `Decimal` 修复了 $n=59$ IEEE-754 浮点漂移）与 PAC $n=59$ 精确门槛。
- **两轮独立只读 Codex 法医代码审计（9 项真实代码缺陷发现与闭环）**：
  - 首轮 Codex 捕获 3 项 P0 阻断项 + 6 项 P1 缺陷（含 `feasibility_verified` 默认值、`obj_budget` 正容差、失败 repair 误标语义、非确定性风险绕过风险账本、硬内缩重抽未清除 `is_global`、$\rho=0$ 与 $\kappa p > \rho$ 越界、拒绝采样序贯停时偏差、见证 MIP 内部 LP 验证未入总账、非有限残差填 0）；
  - 全部 9 项已逐行修复并增补回归单测，经 Codex 复审给出 **`PASS_WITH_MINOR_NOTES`（全部 9 项关闭）**。

---

## 三、12 设施、8/32 场景 `highspy 1.16.0` 七项 Profiling 核心实测（详见附件 JSON）

固定单线程配置：`highspy 1.16.0` (`threads=1`), `OMP/MKL/OPENBLAS=1`, `torch 2.8.0` (`device="cpu"`, `torch_num_threads=1`, `vram=0`)，`n_fac=12, n_cust=24`，3 独立实例 × `{8, 32}` 场景（总运行 44.5s）：

| 指标（单线程 12 设施 / 24 客户） | $S = 8$ 场景（3 实例均值） | $S = 32$ 场景（3 实例均值） | 机制与设计含义 |
|---|---:|---:|---|
| 冷启动全问题 MILP 耗时（`gap <= 1e-4`） | **0.751 s**（`0.40–1.37s`） | **2.151 s**（`1.78–2.39s`） | `feas/int residual = 0.0`；但仅 **3.0 / 12.3 B&B 节点**——对显著剪枝/热启动加速来说**明显偏易** |
| 固定一阶段连续 LP recourse 验证耗时 | **0.0063 s (6.3 ms)** | **0.0206 s (20.6 ms)** | 相对全 MILP 快 **117.9× / 104.9×**，目标值误差 **`0.0`** |
| 三版石笋生成+投影+修复单批耗时 | `L1/L2A`: **~0.7 ms**；`L2N`: **~3.8 ms** | 同量级 | $c_V / c_G \approx 5\text{–}30 \gg 1$，满足快速验证结构前提 |
| **离线 $\varepsilon_{\mathrm{opt}}$ 集合见证 MIP 耗时（P0-1）** | **0.710 s**（`0.29–1.53s`） | **4.905 s**（最高 **10.20s**） | **关键发现！** 稠密近优约束 $J_i \le L_i + \varepsilon_{\mathrm{opt}}$ 耦合全部场景，导致 $S=32$ 见证 MIP 比原 MILP 慢 **2.3–4.3×**！证实必须全额入账并控制见证求解时间上限 |
| 有效热启动 `setSolution` 接收率与加速 | **3/3 接收**，均值 `1.02×`（2/3 提速） | **3/3 接收**，均值 `1.14×`（最高 `1.31×`，节点 `9→7`） | 节点太少导致 2 个 1–13 节点实例受评估开销拖累（`0.82–0.90×`） |
| 负向热启动审计（行不可行整数 vs 分数） | 行不可行整数：`setSolution` 返回 **`kOk`** 但 HiGHS 内部拒收；分数：API 报 `kWarning` | 同左 | **实证坐实**必须分列 `api_call_ok` / `candidate_feasible` / `warmstart_accepted` |
| 真实短超时 & 受限域证书分离 | `time_limit=0.05s` 实测 `status="time_limit"`, `gap=1.0`，见证诚实返 `unknown/+inf` | 受限域 `dual - full_dual ∈ [+2494, +18036]`，6/6 被见证构建器拦阻 | 全部 92 次 oracle、648 次场景验证样本与失败均保留入总账 |

---

## 四、提请本轮重点审定与决策的 3 个具体问题

1. **G0 放行裁决**：基于上述 v1.2.1 文档、29/29 G0 单测、Codex 9 项法医闭环与 7 项 12 设施 profiling 证据，**是否正式确认 G0 通过并放行 Phase 1A 集群诊断？**
2. **Track A Phase 1A 难度标定（核心发现回应）**：12 设施 8/32 场景仅需 1–15 个 B&B 节点（0.4–2.4s），偏容易且热启动净空间有限。建议在 Phase 1A 中将 Track A 原生规模上调至 **24 设施 × 48 客户 × 32 场景（外加 tighter capacity / 更强规模经济对称性，使冷启动 B&B 树落在 ~50–500 节点、5–30s 区间）**，同时保留 12 设施作为轻量回归档——请问这一标定思路是否合理，或有何更利于显现集合保留割平面价值的 Track A 实例结构建议？
3. **离线 $\varepsilon_{\mathrm{opt}}$-见证 MIP 成本治理（P0-1 实测暴露的问题）**：实测显示 $S=32$ 时完整求解分数最小化 MIP 均值达 4.9s（2.3× 原问题），当扩至 24 设施、$M_{\mathrm{cal}}=60$ 时离线见证成本将非常显著并直接抬高 $N_{\mathrm{BE}}$。按 P0-1，任何经核验的 $K_i(\varepsilon_{\mathrm{opt}})$ 可行见证 $\overline{S}_i$ 都是合法保守上界（无需分数 MIP 证到最优）。建议在 Phase 1A 对比：
   - (a) 固定短时限早停分数 MIP（如 `witness_time_limit = 0.5 * cold_solve_time`）并以原 incumbent 为保底见证；
   - (b) 利用原 MILP 求解过程中记录的 incumbent 池直接筛选最小分数可行见证（零额外 MIP 成本，仅付核验成本），将“精准见证 MIP vs 池筛见证”的离线成本–保守度权衡本身作为一个可量化分析维度。请问此方案在共形交换性与理论严谨性上是否存在隐患？
