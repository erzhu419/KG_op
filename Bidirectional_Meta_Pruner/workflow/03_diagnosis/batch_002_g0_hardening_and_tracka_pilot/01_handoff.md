# Round 2 Handoff — `Bidirectional_Meta_Pruner` G0 代码硬化闭环 + Track A 48 实例集群原生难度 Pilot 验收

- **GitHub 仓库与独立分支**：`https://github.com/erzhu419/KG_op`（分支：`paper2/bidirectional-meta-pruner`）
- **本轮精确推送 Commit SHA**：`7d12f6ceea30fbd9448bd73580b8c638c1f682d7`（仅包含 `Bidirectional_Meta_Pruner/` 内 30 个文件，严格零污染 Paper 1；diff 对比基线 `20720493..7d12f6ce`）
- **Compare Diff URL**：`https://github.com/erzhu419/KG_op/compare/207204934274c33734d3e78a5a854b2da1c7ea74...7d12f6ceea30fbd9448bd73580b8c638c1f682d7`
- **关键源码与证据直达链接（固定于 `7d12f6ceea30fbd9448bd73580b8c638c1f682d7`）**：
  - 核心契约与单调域：`src/core/interfaces.py`、`src/stalactite/monotone_relaxation.py`、`src/stalactite/calibration.py`、`src/stalactite/explicit_cuts.py`
  - 三版石笋与预算账本：`src/stalagmite/l1_parametric_law.py`、`src/stalagmite/l2_analytic_gmm.py`、`src/stalagmite/l2_neural_cfm.py`、`src/rendezvous/budget_guard.py`、`src/rendezvous/bidirectional_loop.py`
  - Track A 基准与 48 实例 Pilot：`src/benchmarks/track_a_2sp_cflp.py`、`src/benchmarks/track_a_pilot_generator.py`、`experiments/run_tracka_pilot_shard.py`、`experiments/cluster_env_setup_and_pilot.py`
  - 单测：`tests/test_g0_contracts.py`、`tests/test_tracka_highspy.py`
  - 12 设施 v1.2.2 Profiling JSON：`experiments/phase0_tracka_12fac_profile.json`（SHA-256: `88230de06b2f40b15f45f6518f4a94e94c3ac04cf17f74ef90fcc85610d83c87`）
  - 48 实例集群 Pilot 汇总 JSON：`experiments/phase1a_tracka_pilot_48_summary.json`（SHA-256: `3edd28efe36a6c75d3a0d79f8c2cc2226df8761cfcac59c259707dcb90b3ab91`）
  - 同步至 v1.2.2 的研究文档：`README.md`、`02_problem_formulation_and_theory.md`、`03_research_plan_and_experiments.md`、`05_phase0_1_architecture_spec.md`、`workflow/ROADMAP.md`

---

## 一、对上一轮审查全部代码缺陷（A1–G、§1.3–§1.4、§2.1、§3.2–§3.5）的逐项闭环表

| 编号 | 上一轮审查问题 | 本轮源码修复（`7d12f6ce`） | 确定性反例回归单测 & 审计状态 |
|---|---|---|---|
| **A1** | `find_epsilon_opt_witness` 未核验 `instance_hash`/`scenario_hash`；`phase0` 用 `0.02*primal` 而非 $K_r(C)$ | 强校验 `instance_hash` 与 `scenario_hash` 错配即抛 `ValueError`；新增精确 `relative_gap_r`（$K_r(C)=\{x\in\mathcal{F}(C): J(x)\le(1+r)L(C)\}$）；非有限 `dual_bound` 安全返回 `unknown/+inf`；订阅 HiGHS `cbMipImprovingSolution`（捕获最近 32 个可行改进解，带异常隔离与 `callback_error_count`）；支持 Pool-only (`run_score_mip=False`) vs 2.0s Short-MIP 对比并输出完整见证收据（`score_model_hash`, `declared_quality_rule`, `pool_score`, `short_mip_score`, `final_score`, `witness_hash`, `verification_receipt`） | `test_gpt6pro_defect_a1_hash_guards_relative_k_r_and_witness_pool_receipt` **PASSED** |
| **A2** | `VerificationScope` 整数秩误授权 `REGION > BINARY_CONFIGURATION` 且缺溯源校验 | 彻底删除枚举秩自动拓宽；`VerificationResult` 增加 `instance_hash`、`subject_payload`、`subject_region`；`authorizes_hard_exclusion` 强制非空且相等的 `instance_hash`、精确 `np.array_equal`（含 `isfinite` 与 `bin_indices`），`REGION` 仅在显式提供 `region_contains_fn` 证明包含时授权；`MonotoneRegionTracker.try_add_hard_exclusion` 阻止外部 `target_instance_hash` 覆盖冲突域哈希；Track A LP 核验补全 `instance_hash` 与 `subject_payload` | `test_gpt6pro_defect_a2_provenance_and_region_counterexample`（精确复现 $D=\{(0,z):z\le 0.25\}$ 拒绝 `y=0` 与 `(0,1)`）**PASSED** |
| **B** | `is_superset_domain` 对多面体 `A_ub` 用 `np.allclose` 致尺度放大漏含 | `monotone_relaxation.py:148` 改为精确 `np.array_equal(candidate_outer.A_ub, reference_inner.A_ub)` | `test_gpt6pro_defect_b_exact_polytope_normal_counterexample`（精确复现 $[0,10^4]^2$ 扰动 $5\times 10^{-10}$ 法向返回 `False`）**PASSED** |
| **C** | `L1ParametricLaw.predict_marginal_stats` 将规范序坐标当作原生设施坐标 | 自定义 `encode_fn` 强制要求 `stats_to_native_fn`（缺失即抛 `ValueError`）；新增 `track_a_latent_stats_to_native` 以 `inv_perm` 与原生 `span` 精确逆映射回原生设施序 | `test_gpt6pro_defect_c_2fac_native_coords_and_permutation_equivariance`（精确复现 2 设施反序反例 + 12 设施全量 `stats`/`score`/`cut.contains` 排列等变）**PASSED** |
| **D** | `L2NeuralCFM._integrate_ode` 在线更新依赖当前 batch 均值，`n=1` 坍缩 | `update_online` 预计算并冻结上下文确定性先验中心 `prior_center_flow`（`z0=0` 单轨迹 ODE）；`_integrate_ode` 仅依赖该固定中心，彻底独立于采样 batch 大小 `k` | `test_gpt6pro_defect_d_cfm_online_batch_size_invariance_and_defect_f`（验证 `n=1`×200 与 `n=200` 分布均值/标准差一致且 `k=1` vs `k=2` 步级一致）**PASSED** |
| **E** | `bidirectional_loop`/`budget_guard` 双计 `generation_sec`、`wall_sec`、`oracle_calls`；`sample()` 漏计前处理；`auto_compare_cold=True` | 单一计时/oracle 归属（`holder_gen_cost.generation_sec=0.0`，`wall_sec = perf_counter() - t_run_start`，仅当 `ver.cost_ledger.oracle_calls <= 0` 时补 +1）；`L1`/`L2A`/`L2N` 的 `sample()` 全部计入全调用耗时；Track A 默认 `auto_compare_cold=False` | `test_gpt6pro_defect_e_mocked_clock_no_double_counting`（mock 2.0s 生成 + 3.0s 核验 $\Rightarrow$ 精确 `2.0 / 3.0 / 1 / 5.0`）**PASSED** |
| **F** | `L2NeuralCFM` 属性名夸大低秩覆盖定理；`check_global_reachability` 将可行修复等同 $\nu(A_\varepsilon)>0$ | `L2NeuralCFM` 区分 `uses_latent_flow` 与 `low_rank_manifold_theorem_applicable=False` + 显式 `check_covering_assumptions(...)`；`check_global_reachability` 严格区分 `feasible_repair_supplied` 与 `nu_good_set_positive`（零测度流形无修复=`False`，有修复未验证=`None`，仅显式验证=`True`） | `test_gpt6pro_defect_d_cfm_online_batch_size_invariance_and_defect_f` + Track S `thin_or_fragmented_feasible_set` **PASSED** |
| **G** | `audit_witness_set_score` 允许正 `tol` 绕过零松弛 | 新增 `strict_zero_slack: bool = True` 默认拒绝任何 `tol > 0` 及非有限 `tol`/`epsilon_opt`；显式关闭时记录 `effective_epsilon_opt = epsilon_opt + tol` | `test_gpt6pro_defect_g_strict_zero_slack_and_effective_epsilon` **PASSED** |
| **§1.3** | 停时拒绝比混作无偏 $\hat{\rho}$；连续坍塌未恢复二元集；投影失败被丢弃 | 新增独立固定样本量 `estimate_region_mass`；停时输出明标 `empirical_run_acceptance_ratio`、`haldane_condition` 与 `effective_cost_per_returned_sample`；`MixedBoxCutDomain` 连续坍塌回退全域时同步恢复 `binary_allowed_sets`；`explicit_cuts.py` 与 `l1_parametric_law.py`（`project`/`repair`/耗尽 `rejection` 全三路）完整保留 `projection_receipts`、`n_failed_projections`、`all_in_domain` | `test_gpt6pro_sec13_fixed_n_region_mass_continuous_fallback_and_projection_receipts` **PASSED** |
| **§1.4 & §2.1** | `repair_candidate` 参考点不一致；`family_regime` 同步缩放容量 | `repair_candidate` 统一以 `raw_x` 计算 `dy, du` 与 `distance_moved`；新增 `create_demand_stress_instance` 冻结网络仅缩放 `demands` | `test_gpt6pro_sec14_repair_reference_sec21_stress_and_auto_compare_cold` **PASSED** |

- **本地验证与交叉审计**：
  - `.venv_bmp/bin/pytest -v tests/test_g0_contracts.py tests/test_tracka_highspy.py`：**38 passed, 0 failed in 10.20s**（单线程 `OMP=MKL=OPENBLAS=1`）。
  - **Codex 本地 read-only 两轮交叉审计**：第一轮抓出 A2 精确相等/域哈希覆盖、L1 两路投影回执及回调异常保护共 4 项 P1；全部修复后第二轮复核给出 **`PASS_WITH_MINOR_NOTES`（0 个 P0，0 个 P1）**。

---

## 二、12 设施 v1.2.2 重跑 Profiling（精确 $K_{0.02}(C)$ + Pool-only vs 2.0s Short-MIP）

修复 Defect C（原生设施坐标逆映射）与升级至 $K_{0.02}(C)=\{x\in\mathcal{F}(C): J(x)\le 1.02\,L(C)\}$ 后，重跑 `experiments/phase0_tracka_profiling.py`（全脚本 34.4s，单线程 HiGHS 1.16.0）：
- **回调可行池**：6/6 实例 `callback_registered_ok=true`，每例捕获 `pool_size=4`，其中 `eligible_pool_size=1–2`。
- **Pool-only vs Pool + 2.0s Short-MIP 见证对照（直接实证支持 §3.2 理论升级）**：

| 实例 | $S$ | $L(C)$ | Pool-only 耗时 (s) | Pool-only $\overline{S}$ | Pool+2.0s Short-MIP 耗时 (s) | Short-MIP 状态 | 最终 $\overline{S}$ | 收紧倍数 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `prof12_inst00_s08` | 8 | 8182.31 | 0.023 | 13.333 | 1.235 | `kOptimal` | **2.081** | 6.4× |
| `prof12_inst00_s32` | 32 | 8046.70 | 0.078 | 13.333 | 2.147 | `kTimeLimit` | **5.518** | 2.4× |
| `prof12_inst01_s08` | 8 | 7669.77 | 0.023 | 12.579 | 0.125 | `kOptimal` | **0.501** | **25.1×** |
| `prof12_inst01_s32` | 32 | 7777.90 | 0.072 | 12.775 | 0.328 | `kOptimal` | **0.889** | **14.4×** |
| `prof12_inst02_s08` | 8 | 7294.50 | 0.022 | 10.535 | 1.456 | `kOptimal` | **6.037** | 1.7× |
| `prof12_inst02_s32` | 32 | 7625.24 | 0.079 | 13.333 | 2.208 | `kTimeLimit` | **6.541** | 2.0× |

- **S=32 平均离线见证耗时从上轮 6.12s 降至 1.65s**，同时 Pool+2.0s Short-MIP 将集合非一致性上界 $\overline{S}_i$ 较 Pool-only 收紧 **1.7×–25.1×**（且全部经独立 LP recourse 零正松弛核验）。

---

## 三、Track A 48 实例集群原生难度 Pilot 实测结果（`I=24, J=48, S=32`）

按 §2.2–§2.3 与 §2.6 规范，在 `node001–node006` 上使用完全隔离的新集群环境 `/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129`（Python 3.10.14, `highspy 1.16.0`, `numpy 2.2.6`, `scipy 1.15.3`；Paper 1 环境与目录经 `stat` 核验 100% 未触碰），经 `scheduleurm submit-cpu-batch`（`vram=0`, `OMP=MKL=OPENBLAS=1`, `threads=1`, `time_limit=60s`, `mip_rel_gap=1e-4`）单波次完成 **8 cells × 6 独立种子 = 48/48 实例**（`0` 失败，总计 **`0.208` core-hours**，墙钟 ~30s，原轨迹留存集群 `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/pilot_48_run_v1/raw_instances/`）。

### 3.1 结构不变量与资源核验（48/48 全部通过）
- 规模：`38,448` 列 × `2,328` 行（6 区域 × 2 近替代对/区 = 24 设施，48 客户，32 场景）。
- 精确有限场景容量比：48/48 满足 $|\gamma_{\mathrm{realized}} - \gamma| \le 4.44\times 10^{-16} < 10^{-9}$。
- 成对近替代非重复且非平凡支配：48/48 全部通过（12 对/实例）。
- HiGHS 回调注册（`kCallbackMipImprovingSolution` + `kCallbackMipInterrupt`）：48/48 成功（每例捕获 2–8 个唯一改进 incumbent，中位 4 个）。
- 内存测量（§2.6）：48 例单进程峰值 RSS 中位 **`315.5 MB`**，最大 **`413.8 MB`**（节点可用内存 111–182 GB，每节点 16–32 单线程 worker 远低于 $0.7\,\mathrm{RAM}/\mathrm{RSS}_{\mathrm{high}}$ 上限）。

### 3.2 8 组细胞逐项实测表（直接源自 `experiments/phase1a_tracka_pilot_48_summary.json`）

| Cell ID | $\gamma$ | $\lambda_F$ | $\xi$ | Solve med / max (s) | $T_{2\%}$ med (s) | $T_{1\%}$ med (s) | Nodes med / max | Root gap med | Open frac med | **Exp util med** | Unmet med | Solved/6 | RSS med/max (MB) | §2.3 四项初筛 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `g1p15_lF1p0_xi0p03` | 1.15 | 1.0 | 0.03 | 8.22 / 20.06 | 1.11 | 1.11 | 1.0 / 3 | 0.014% | 0.958 | 1.000 | 0.26% | 6/6 | 284.9 / 403.6 | 否（近全开） |
| `g1p15_lF1p0_xi0p12` | 1.15 | 1.0 | 0.12 | 17.52 / 29.40 | 0.97 | 0.97 | 2.0 / 7 | 0.049% | 0.958 | 0.998 | 0.13% | 6/6 | 360.5 / 413.8 | 否（近全开） |
| `g1p15_lF2p5_xi0p03` | 1.15 | 2.5 | 0.03 | 15.37 / 18.83 | 3.59 | 5.84 | 17.0 / 57 | 0.152% | 0.896 | 1.000 | 0.63% | 6/6 | 322.1 / 402.7 | 否（open>0.85） |
| `g1p15_lF2p5_xi0p12` | 1.15 | 2.5 | 0.12 | 13.26 / 27.65 | 0.93 | 5.91 | 14.0 / 57 | 0.162% | 0.875 | 1.000 | 0.49% | 6/6 | 356.2 / 409.3 | 否（open>0.85） |
| `g1p35_lF1p0_xi0p03` | 1.35 | 1.0 | 0.03 | 14.85 / 16.36 | 1.11 | 6.46 | 8.0 / 31 | 0.091% | 0.833 | 0.988 | 0.00% | 6/6 | 357.3 / 412.3 | 通过（分支较轻） |
| `g1p35_lF1p0_xi0p12` | 1.35 | 1.0 | 0.12 | 21.58 / 28.81 | 1.01 | 1.09 | 6.0 / 41 | 0.088% | 0.875 | **0.816** | 0.00% | 6/6 | 399.8 / 409.6 | 否（open>0.85） |
| **`g1p35_lF2p5_xi0p03`** | **1.35** | **2.5** | **0.03** | **18.84 / 25.43** | **10.32** | **10.32** | **61.5 / 285** | **0.217%** | **0.750** | **1.000 (!)** | 0.35% | **6/6** | 302.7 / 385.6 | **通过（主候选）** |
| **`g1p35_lF2p5_xi0p12`** | **1.35** | **2.5** | **0.12** | **15.66 / 21.11** | **7.88** | **7.88** | **52.0 / 279** | **0.286%** | **0.729** | **1.000 (!)** | 0.35% | **6/6** | 265.4 / 311.5 | **通过（并列候选）** |

### 3.3 我们主动发现的关键结构性现象（供裁决）
1. **证实您对 $\gamma=1.15$ 的预判**：紧容量反而诱导“几乎全开”退化（`open_frac = 0.875–0.958`，仅 1–17 节点）；$\gamma=1.35, \lambda_F=2.5$ 则精准落入理想窗口（中位求解 15.7–18.8s、$T_{2\%}=7.9\text{–}10.3\text{s}$、中位 52–61.5 B&B 节点、`open_frac = 0.73–0.75`、6/6 在 26s 内闭合）。
2. **主动暴露的连续变量饱和问题（`Exp util med = 1.000`）**：在 `g1p35_lF2p5_*` 中，因固定成本乘以 $\lambda_F=2.5$（每单位基容量固定成本 $\approx 4.625+$ 截距）而连续扩容成本仍维持 $\approx 2.6\text{–}4.1$ 且上限仅 $\bar{e}_i=0.20 K_i$，导致**所有开启设施均顶满连续扩容上限（`min = median = max = 1.000`）**！若不调整，连续变量 $u_i$ 在最优解处退化为 $u_i = \bar{e}_i y_i$，无法真正检验“混合整数 + 连续盒联合剪枝”中连续盒维度的非平凡价值。反观 `g1p35_lF1p0_xi0p12` 的 `expansion_utilization` 则落在内点（`0.733–0.866`，中位 `0.816`）。

---

## 四、请求本轮裁决的 3 项具体问题

请直接拉取/核对固定提交 **`7d12f6ceea30fbd9448bd73580b8c638c1f682d7`** 的源码与两份 JSON 证据，并给出明确裁决：

1. **G0 正式签字裁决**：对照上轮缺陷清单 **A1–G、§1.3–§1.4、§2.1、§3.2–§3.5**，提交 `7d12f6ce` 是否已满足 **G0 正式签字** 条件？若仍有任何遗留漏洞，请精确指出文件与行号。
2. **Phase 1A Track A 原生族锁定（针对 `Exp util = 1.000` 的二选一）**：
   - **选项 (A)**：直接锁定 `g1p35_lF2p5_xi0p03`（或 `xi in {0.03, 0.12}` 分层）进入 Phase 1A，将连续扩容饱和如实记入机制诊断；
   - **选项 (B)（我们倾向推荐）**：在正式派发 Phase 1A 9 臂前，先在集群用 **~15s 墙钟（12–18 实例，~0.08 core-hr）** 补跑一次围绕 `gamma=1.35, lambda_F=2.5, xi=0.03` 的 **连续扩容标定小扫**（例如 $\bar{e}_i = 0.40 K_i$ 且扩容单位成本乘数 $\lambda_E \in \{2.5, 4.0, 5.5\}$），使开启率维持 `0.65–0.80`、求解 10–30s、$T_{2\%} \ge 3\text{s}$ 的同时，**`expansion_utilization` 真正落入内点 `[0.30, 0.75]`**，随后再冻结 Track A 原生族并启动 Phase 1A。
3. **Phase 1A 见证构造与早置臂确认**：基于 12 设施实测（Pool-only 0.08s 得 $\overline{S}\approx 12.8$ vs Pool+2.0s Short-MIP 1.65s 得 $\overline{S}\approx 0.5\text{–}6.5$），请确认在 24/48/32 族的 Phase 1A 中：(i) 并列对比 **Pool-only** vs **Pool + 2.0s Short-MIP**（及可选预算集中到分位数附近任务）对 $q_{\mathrm{hat}}$、区域覆盖与回本任务数 $N_{\mathrm{BE}}$ 的影响；(ii) 提前纳入 **`Full-Domain + Stalagmite Warm-Start`** 臂以与 `Cut-Only`、`Bi-Pruner` 同场对照。
