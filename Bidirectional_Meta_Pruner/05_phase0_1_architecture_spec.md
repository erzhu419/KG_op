# 05. 模块化代码架构与 Phase 0–1 实施规格书（v1.2.2 — G0 代码硬化与 48 实例难度校准中）

> **状态说明（v1.2.2）**：本规格书已同步 GPT-6 Pro 第三轮真实代码审查修订（v1.2.2）：新增 `stats_to_native_fn` 原生统计逆映射协议、精确相对质量见证集合 $K_r(C)=\{x\in\mathcal{F}(C): J(x)\le (1+r)L(C)\}$、HiGHS 回调可行池 vs. 2.0s Short-MIP 见证收据、独立固定样本量 `estimate_region_mass`、溯源核验硬排除割及零松弛严格见证校验。当前正完成 G0 硬化回归与集群 48 实例原生难度预实验。

---

## 一、继承模块 vs. 新增模块边界（红线 2）

在算法接口与代码组织上明确区分继承自 Paper 1 的固定组件与 Paper 2 新增对象，严禁将 $\psi_C(x)$ 与 $\phi(C)$ 混为一谈，也严禁把复用 DCT codec 包装为新方法：

| 模块角色 | 来源 | 职责边界 |
|---|---|---|
| `PublicSummary` $\psi_C(x)$ | 继承（Track B 可选固定） | 给定候选策略后的公开运营摘要（利用率、裕度、暴露度） |
| `SearchBackend` / `TerminalVerifier` | 继承或固定对比底座 | 固定搜索器（`highspy` / `CA-TS` / `Cascade KG` / `SCBO`）与独立终端验证器 |
| `ContextEncoder` $\phi(C)$ | **新增（生成前实例编码）** | 仅含生成决策前可观测的实例全局/节点/边特征 |
| `RetentionRegion` $R(C)$ | **新增（钟乳石）** | 任务级集合 $\varepsilon_{\mathrm{opt}}$-近优保留共形/PAC 显式几何域与单调外扩 |
| `ConditionalSolutionGenerator` $Q(\cdot\mid C)$ | **新增（石笋）** | `L1` 参数化律 / `L2-Analytic` 直接条件 GMM / `L2-Neural` CPU CFM |
| `CoupledUpdate` & `BudgetGuard` | **新增（待证明价值）** | 共享 $\delta_{\mathrm{verify}}$ 账本、真正全域探索核、确定性 $B_0$ 保护与受控联合更新 |

---

## 二、核心抽象接口冻结契约（`src/core/interfaces.py`）

### 2.1 无碰撞风险账本与 `StructuredContext`（P0-2 / P0-5 / P0-6）
- `RiskAccounts` 显式拆分：`delta_cut`、`beta_cal`、`delta_verify`、`delta_online`、`delta_ref`、`epsilon_opt`（$\varepsilon_{\mathrm{opt}}$）、`baseline_budget_share`（$\eta_B$）；
- `BudgetLedger` 追踪 `total_budget`、独立基线预算上限 `floor(eta_B * B)`、学习分支预算上限、实际全域评估计数 `global_eval_count`，以及跨分支共享验证错误账本 $\sum_{b,j}\delta_{b,j} \le \delta_{\mathrm{verify}}$；
- `StructuredContext` 显式分离 `global_features`、`item_features`、`edge_features_or_incidence`、`variable_types`（`'bin'` / `'cont'` 分离 $d_b$ 与 $d_c$）、`bounds`、`masks` 与 `semantic_coordinate_map`（无序设施禁止索引 DCT）。
- 三版石笋共享冻结的 `encode_solution` / `decode_solution` / `repair_candidate`（及自定义 codec 必填的 `stats_to_native_fn`），其中 `RepairResult` **严格区分** `distance_moved`（几何距离）与 `objective_delta_bound`（以原始 `raw_x` 为一致参考点的目标增量界，P0-7）。
- `estimate_region_mass(base_draw_fn, cut_domain, n_samples, rng)` 提供独立固定样本量无偏 $\hat{\rho}=Q(R)$ 估计，严禁将停时拒绝比直接当作无偏 $\rho$ 估计；投影模式强制记录 `projection_receipts`、`n_failed_projections` 与 `all_in_domain`。

### 2.2 `CutDomain` 与 7 态 `SamplingSemantics`（P0-4）
- 强制枚举 7 种精确采样语义，严禁混淆 $Q(x\mid C)$ 与 $Q(x\mid C, x\in R)$，也严禁将投影/修复样本冒充精确条件采样或盒均匀采样：
  - `base_generator`（基础条件生成 $Q(x\mid C)$，如直接条件 GMM 采样）
  - `exact_conditional_rejection`（精确区域条件采样 $Q(x\mid C, x\in R)$）
  - `projected_pushforward`（投影推前 $(\Pi_R)_\# Q$）
  - `repaired_pushforward`（经离散/可行性修复后的分布）
  - `approximate_conditional_mcmc`（如可选关闭的 Langevin 消融）
  - `box_uniform`（仅轴对齐盒可用）
  - `approximate_hit_and_run`（一般多面体近似均匀采样）
- 联合混合分数 $S = \max\{s_{\mathrm{bin}}/a_b, s_{\mathrm{cont}}/a_c\}$ 映射唯一阈值 $q_b = a_b \hat{q},\; q_c = a_c \hat{q}$；二元集合 $B_j(C) = \{b \in \{0,1\} : |b - \hat{q}_j(C)| \le q_b\}$ 必须显式检测 $q_b < 1/2$ 时的空集并按预注册规则放宽/回退。

### 2.3 四态验证、四态部署、指标可得性与完整 `TruthRecord`（P0-5 / P0-7）
- `VerificationResult`：`decision ∈ {VERIFIED_FEASIBLE, PROVEN_INFEASIBLE, NOT_CERTIFIED, NUMERICAL_FAILURE}`、`validity_kind ∈ {deterministic, finite_sample, model_based}`、`scope ∈ {full_point, binary_configuration, region}`，并携带强制溯源字段 `instance_hash`、`subject_payload` / `subject_region`。**仅 `PROVEN_INFEASIBLE + deterministic` 且实例哈希、目标对象与作用域显式匹配（`REGION` 必须通过 `region_contains_fn` 显式证明包含关系，禁止枚举大小自动拓宽）时方可授权硬排除割**；`NOT_CERTIFIED` 永不授权硬排除。
- 见证构造 `find_epsilon_opt_witness` 支持精确相对质量集合 $K_r(C) = \{x \in \mathcal{F}(C) : J(x) \le (1+r)L(C)\}$、HiGHS `cbMipImprovingSolution` 可行池与 2.0s Short-MIP 对比（均以独立 LP recourse 核验，零正松弛），并输出完整见证审计收据（`score_model_hash`、`declared_quality_rule`、`pool_score`、`short_mip_score`、`final_score`、`witness_hash`、`verification_receipt`）。
- `DeploymentOutcome`：`DEPLOY_CERTIFIED`、`DEPLOY_KNOWN_SAFE`、`ABSTAIN`、`DEPLOY_UNCERTIFIED_OVERRIDE`（分离 $E_{\mathrm{FC}}$ 与无安全锚点强制运行的运营风险）。
- `MetricAvailability`：`true_optimal_set`、`certified_epsilon_optimal_set`、`reference_quality_set`、`not_available`（允许 Track B/C 诚实返回指标不可得）。
- `TruthRecord`：记录 `instance_hash`、`scenario_hash`、`solver_name`、`solver_version`、`status`、`primal_value`、`dual_bound`、`mip_gap`、`feasibility_residual`、`integrality_residual`、`optimality_tolerance`、`verification_cost`、`warmstart_attempted/accepted/improved` 与 **`is_restricted_domain`**（`True` 时其 `dual_bound` 严禁冒充原问题全局下界）。

---

## 三、目录结构（`Bidirectional_Meta_Pruner/`）

```text
Bidirectional_Meta_Pruner/
├── .venv_bmp/                 # 独立隔离 venv（锁版 highspy，绝不污染系统或 Paper 1 环境）
├── src/
│   ├── core/
│   │   ├── interfaces.py      # 冻结 v1.2.1 全部核心契约与枚举
│   │   └── config.py          # 冻结随机流、哈希工具、单线程环境守卫
│   ├── stalactite/
│   │   ├── calibration.py     # 分裂共形(点/集合见证上界 S_bar) + PAC(n>=59) + 小M EB(model_based) + 联合分数
│   │   ├── explicit_cuts.py   # FullDomain / MixedBox(含q_b<0.5空集检测) / ContinuousPolytope / UnionOfBoxes
│   │   └── monotone_relaxation.py # 单调外扩 R^(k) ⊇ R^(0) + 硬排除授权守卫
│   ├── stalagmite/
│   │   ├── l1_parametric_law.py   # 等变参数化解律 + 共同潜空间低秩残差 + 在线更新(有效样本量/坍缩)
│   │   ├── l2_analytic_gmm.py     # 主版：正则化条件 GMM 直接精确采样(base_generator；Langevin默认关闭)
│   │   └── l2_neural_cfm.py       # 单线程 CPU PyTorch CFM（显式区分 latent_r vs full_d）
│   ├── rendezvous/
│   │   ├── budget_guard.py    # 独立 B_0 基线保护 + 共享 delta_verify 账本 + 真全域核 + 精确成本比/拒绝双条件
│   │   └── bidirectional_loop.py # Phase 0 最小闭环编排与全成本账本
│   └── benchmarks/
│       ├── track_s_counterexamples.py # 6 类统一反例 ID + unimodal_low_rank_sanity
│       └── track_a_2sp_cflp.py        # 有限支持 2-Stage 随机 CFLP（连续 LP recourse + highspy + P0-1 见证）
├── experiments/
│   ├── phase0_tracka_profiling.py     # 12 设施 8/32 场景 7 项微原型 profiling（单线程确定性）
│   └── phase0_tracka_12fac_profile.json
└── tests/
    ├── test_g0_contracts.py           # G0 核心契约与 6 类反例全量断言
    └── test_tracka_highspy.py         # 排列等变、highspy 核验、setSolution 日志与三版石笋单测
```

---

## 四、$M_{\mathrm{src}}$ 分裂表、诊断矩阵与 9 项必出账本

### 1. 公开训练 / 校准分裂表
| $M_{\mathrm{src}}$ | $M_{\mathrm{trn}}$ | $M_{\mathrm{cal}}$ | 95% 分裂共形（边际） | 95%–95% 最大值 PAC |
|---:|---:|---:|---|---|
| 8 | 4 | 4 | 无有限秩 $\to$ 退回全域；EB 单列 (`model_based`) | 退回全域 |
| 20 | 10 | 10 | 无有限秩 $\to$ 退回全域；EB 单列 (`model_based`) | 退回全域 |
| 50 | 25 | 25 | $k=25$（最大校准分数） | 退回全域 |
| 120 | 60 | 60 | $k=58$ | $k=60$（满足 $60 \ge 59$） |

### 2. 9 核心诊断臂（Phase 1A）+ 确认归因与 Track B 残余矩阵（Phase 1B）
- **Phase 1A（9 臂）**：`Target-Only`、`Static-Prior`、`Cut-Only`、`Gen-Only-{L1, L2A, L2N}`、`Bi-Pruner-{L1, L2A, L2N}`；
- **Phase 1B 确认**：补齐 7 项通用公平归因对照 + Track B 冻结前作后端 7 行残余贡献表 + 双口径（等总预算 / 等训练子集）档案公平对比。

### 3. 9 项强制机制与成本账本（每个 cell 输出标准 JSON，支持 `MetricAvailability.NOT_AVAILABLE`）
1. 规范参考点覆盖率 vs. $\varepsilon_{\mathrm{opt}}$-近优集合存在率（分列，标明 `MetricAvailability`）；
2. $R_{\mathrm{meta}}$、在线附加硬割、最终保留域的逐层误砍审计；
3. 盒对数体积、二元固定率 vs. 真实可行域/生成质量占比 $\rho = Q(R)$ 与好解质量保留 $\kappa = Q(A_\varepsilon \cap R)/Q(A_\varepsilon)$；
4. 原始生成、投影后、repair 后、验证后四阶段命中率（带 `SamplingSemantics` 标签）；
5. 到近优集合 $X_{\varepsilon_{\mathrm{opt}}}$ 的距离（不可得时诚实记 `not_available`）；
6. oracle、离线见证构造、生成、筛选、投影、repair、子求解、认证及失败重试的分项耗时与调用账本；
7. 偏移启发式诊断、单调外扩次数及实际全域评估次数 `global_eval_count`；
8. 区域保留质量、生成质量、联合命中与四态部署结果；
9. `highspy`/PyTorch/NumPy 版本、单线程参数、任务/档案/随机流哈希及全成本回本任务数 $N_{\mathrm{BE}}$。
