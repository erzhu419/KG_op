# 05. 模块化代码架构与 Phase 0–1 实验矩阵规格书（v1.1 审阅加固版）

> **v1.1 升级要点**：① 钟乳石全部采用**显式可投影/可采样几何割平面**（Conformal Variable-Fixing + Conformal Sup-Norm Box/Polytope），彻底消除拒绝采样；② `interfaces.py` 统一 `(global_ctx, item_ctx, basis_map)` 解决跨维外推；③ **`L2` 同时实现 `L2-Analytic`（纯 NumPy/SciPy 解析多峰条件流）与 `L2-Neural`（CPU PyTorch 条件流匹配）**，确保公平对比；④ 严格区分 **阶段 I 轻量诊断漏斗（快速出相图）** 与 **阶段 II OR 成稿收敛（避免范围爆炸）**。

---

## 一、统一软件架构设计（`Bidirectional_Meta_Pruner/src/`）

```text
Bidirectional_Meta_Pruner/
├── README.md
├── 01_literature_survey.md
├── 02_problem_formulation_and_theory.md   # v1.1 显式几何割平面 + 双模式 Thm1 + 边界压力外扩 + L1/L2 交叉理论
├── 03_research_plan_and_experiments.md    # v1.1 两阶段漏斗策略
├── 04_open_questions_and_decisions.md     # v1.1 决策记录（含双 L2 实测）
├── 05_phase0_1_architecture_spec.md       # 本文档
├── src/
│   ├── core/
│   │   ├── interfaces.py          # 统一接口：StructuredContext(global_ctx, item_ctx, basis_map), ExplicitCutSet, Stalagmite
│   │   └── types.py               # ArchiveRecord, PolyhedralCutState, ManifoldState, VerificationResult, Diagnostics
│   ├── representations/
│   │   ├── operational_psi.py     # Track A/B 跨规模运营元表示（零泄漏商空间映射）
│   │   └── spectral_auto_psi.py   # Track C 纯黑箱数据驱动谱/矩表示
│   ├── stalactite/                # 【显式几何钟乳石：毫秒投影、零拒绝采样】
│   │   ├── predictor.py           # 逐分量中心/尺度 (mu_hat, sigma_hat)、二进制概率 q_hat 与线性不变量预测器
│   │   ├── calibration.py         # 双模式校准：M_cal>=19 严格 Split-Conformal；小 M 经验贝叶斯 t-界
│   │   ├── explicit_cuts.py       # Conformal Variable-Fixing + Sup-Norm Box/Linear Polytope 显式投影与精确采样
│   │   └── online_relaxation.py   # 协变量偏移预膨胀 + 在线边界压力外扩 + 确定性 incumbent/no-good 割
│   ├── stalagmite/                # 【三套石笋同台竞技，原生通吃定维与变维】
│   │   ├── l1_parametric_law.py   # L1：节点/时段共享等变参数化解律 + r 维残差主子空间 + 在线增量 SVD 生长
│   │   ├── l2_analytic_flow.py    # L2-Analytic：纯 NumPy/SciPy 谱/等变空间多峰 Conditional GMM + 闭式得分投影流
│   │   └── l2_neural_cfm.py       # L2-Neural：CPU PyTorch (1-thread) DeepSets/Spectral Conditional Flow Matching
│   ├── rendezvous/                # 【中间汇合与抗负迁移退火】
│   │   ├── shift_detector.py      # 协变量距离 D_cov + 在线验证残差偏移 T_shift -> 退火门 gamma_k
│   │   └── bidirectional_loop.py  # SS-BMP v1.1 主循环：投影交集采样 + 显式盒内逃逸 + 双向同步更新
│   ├── benchmarks/                # 【阶段 I 每赛道 1 个极干净标杆问题】
│   │   ├── track_s_synthetic.py   # Track S：可控合成台（可调 d, 真流形维数 r, 多峰数 K_mode, 偏移 Delta）
│   │   ├── track_a_graybox_or.py  # Track A：两阶段随机容量设施选址/网络设计（HiGHS scipy.optimize.milp 精确真值）
│   │   ├── track_b_simopt.py      # Track B：高维随机仿真 + 有限样本二项认证（衔接 Staffing / Joint-Stockout Facility）
│   │   └── track_c_blackbox.py    # Track C：纯黑箱高维非凸多峰约束族（d=30, 100；零物理先验）
│   └── baselines/                 # 【阶段 I 核心内部对照 + 阶段 II 顶刊外部强基线】
│       ├── target_only.py         # Target-Only (TuRBO/SCBO-style / CA-TS / Raw HiGHS)
│       ├── static_prior.py        # Perrone Static Box / Paper 1 Static DCT Template
│       └── single_leg.py          # Pure-Stalactite / Pure-Stalagmite-(L1, L2-Analytic, L2-Neural)
└── experiments/
    ├── phase0_wiring_and_sanity.py # 本地 <10s 确定性接线与几何投影单测
    ├── phase1_funnel_runner.py     # 阶段 I 轻量诊断漏斗执行器
    └── cluster_dispatch.py         # 严格按 AGENTS.md 提交 node001–node006 (submit-cpu-batch, vram=0, 1 thread)
```

---

## 二、两阶段实验漏斗（严格防止范围爆炸！）

### 阶段 I：诊断漏斗（Phase 0–1，目标：2–3 周出完整真实相图）
- **保留全部 4 赛道（`S, A, B, C`）× 全部 3 种石笋（`L1, L2-Analytic, L2-Neural`）× 全部 4 档源域规模（$M_{\mathrm{src}} \in \{8, 20, 50, 120\}$）× 3 档偏移（`ID, Mild+CrossDim, Severe OOD`）**，但严格控规模：
  - 每赛道先只做 **1 个干净标杆问题**（每格 $12\sim 20$ 个配对目标测试实例），共 **8 个核心内部对比臂**：
    1. `Target-Only`（无先验基准）
    2. `Static-Prior`（静态盒 / 静态 DCT 模板）
    3. `Pure-Stalactite`（仅显式几何钟乳石 + 盒内目标搜索）
    4. `Pure-Stalagmite-L1`（仅 L1 生成，无钟乳石、无退火）
    5. `Pure-Stalagmite-L2A`（仅 L2-Analytic 解析多峰流，无钟乳石、无退火）
    6. `Bi-Pruner-L1`（显式钟乳石 + L1 + 边界外扩 + 退火）
    7. `Bi-Pruner-L2A`（显式钟乳石 + L2-Analytic + 边界外扩 + 退火）
    8. `Bi-Pruner-L2N`（显式钟乳石 + L2-Neural CPU-CFM + 边界外扩 + 退火；并附单腿 `Pure-Stalagmite-L2N` 对照）
- **核心 Kill Gate（过不了绝不盲目进入阶段 II）**：
  1. **真实误砍率检验**（Track S & Track A）：在 $M_{\mathrm{src}} \in \{50, 120\}$ 同分布测试上，经验误砍真最优解率 $\hat{\delta}_{\mathrm{cut}} \le 0.05$（且盒体积/自由变量数有实质压缩，绝非 $\rho_{\mathrm{vol}} \approx 1$ 的空剪枝）；
  2. **双向严格胜出检验**：同分布下至少一种 `Bi-Pruner` 显著击败 `Target-Only`、`Pure-Stalactite` 与对应 `Pure-Stalagmite`；
  3. **抗 OOD 检验**：在 `Severe OOD` 下，当 `Pure-Stalagmite` 发生明显退化/高不可行率时，`Bi-Pruner` 凭协变量预膨胀 + 边界压力外扩 + 退火门避免灾难负迁移；
  4. **`L1` vs. `L2-Analytic` vs. `L2-Neural` 清晰归因**：看清谁在单峰/跨维/小 $M$ 胜出，谁在多峰/大 $M$/纯黑箱胜出，以及 `L2-Analytic` 与 `L2-Neural` 的精度–耗时权衡。

### 阶段 II：OR 正刊成稿收敛（Phase 2–4）
- 拿着阶段 I 的真实相图数据做冷静收敛：
  - 将双向增益最硬、理论最严密的主组合确立为 OR 主线（例如 **Track A 灰箱两阶段随机运筹 + Track B 高维随机认证仿真** 作为双主战场，**Track C 纯黑箱** 作为独立的“无物理先验压力测试节”）；
  - 针对收束后的主线，集中精力补齐最硬的外部顶刊基线（如 Track A 对标 `Predict-and-Search` / `ConPaS` / `Neur2SP` / `HiGHS`；Track B/C 对标 `LA-MCTS` / `TuRBO` / `SCBO` / `BAxUS` / Paper 1 `CA-TS` & `Cascade KG`），杜绝“四篇半成品拼盘”。

---

## 三、集群计算与 `L2-Neural` 环境核查要点

- **现有 6 节点集群环境（`scomp-mainline-py310-20261017`）**：`Python 3.10.14 + NumPy 2.2.6 + SciPy 1.15.3`（内置 **HiGHS** `scipy.optimize.milp`），**直接开箱即跑 Track S/A/B/C + `L1` + `L2-Analytic`**，零环境改动成本！
- **`L2-Neural` 集群部署方案**：在进入 Phase 1 集群派发前，检查集群 NFS `conda_envs/` 下是否已有现成 PyTorch CPU 环境；若无，新建独立轻量只读环境（不影响 Paper 1 的 `scomp-mainline-py310-20261017`），所有 worker 强制 `torch.set_num_threads(1)`、`OPENBLAS_NUM_THREADS=1`、`vram=0`。
- **5 大机制诊断指标**（每个 cell 强制输出 JSON）：
  1. 经验误砍率 $\hat{\delta}_{\mathrm{cut}}$（Track S/A 精确真最优；Track B/C 参考求解器支配率）；
  2. 显式多面体/自由变量压缩比 $\hat{\rho}_{\mathrm{vol}}^{(k)}$ 与离散变量固定率；
  3. 石笋流形距最优解距离 $\hat{d}_{\mathrm{man}}^{(k)}$ 随轮次 $k$ 的在线缩短曲线；
  4. 交集命中浓缩倍数（Intersection Enrichment Factor）；
  5. 退火门 $\gamma_k$ 与边界压力外扩 $\hat{\lambda}_k$ 在 ID vs. OOD 下的演化轨迹。
