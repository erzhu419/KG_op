# 04. 核心研究决策记录（Locked v1.2.1 — 2026-11-29）

> **v1.2.1 更新**：在全面保留用户既定四大战略（S/A/B/C 全测、三版石笋全测、四档 $M$ 扫描、直冲 *Operations Research*）与隔离部署 `highspy` 的基础上，吸收 GPT-6 Pro 第二轮基于 Paper 1 真实稿件/源码的复核结论——**放弃“严格正交独立”的过强措辞，转为诚实技术继承 + 独立核心问题定位**，同步 6 类统一反例 ID、Paper 1 完整暴露数据排除清单与 Phase 1B 功效设计纪律。

---

## 决策 1：实验版图 —— **四赛道结构递减全测（S + A + B + C），阶段 II 按实证收束**
- **Track S（可控合成反例台）**：统一锁定 6 类反例 ID——`boundary_optimum`、`hidden_external_valley`、`symmetric_multiple_optima`、`multimodal_switch`、`thin_or_fragmented_feasible_set`、`increasing_effective_rank`（外加 `unimodal_low_rank_sanity`），专打理论与契约失效边界；
- **Track A（灰箱两阶段随机容量设施选址 — 独立结构主入口）**：二元开厂 + 连续扩容 + 连续运输 LP recourse（结构上显著区别于 Paper 1 连续容量 joint-stockout 仿真）；以 12 设施 8/32 场景作 Phase 0 profiling，由锁版 `highspy` 生成带完整 `TruthRecord` 的有限场景数值参考界，严格执行同质量门槛与同证书级别对比；
- **Track B（高维随机仿真 + 有限样本统计认证）**：保留完整 Paper 1（`CA-TS` + 完整 `warm Cascade KG` + 匹配二项 Model B 似然）作为强基线并增设冻结前作后端的 7 行残余贡献表；**排除 Paper 1 全部已暴露实例与随机流**（86 DES 主池 + 24 设施网络 + Tandem + 72 诊断任务 + SimOpt 多流 + 历史预算/偏移面板），独立确认集必须全新生成；
- **Track C（纯黑箱高维非凸约束族）**：采用公开参数化黑箱控制/工程族（附打乱上下文负对照），无真全局最优时返回 `MetricAvailability.NOT_AVAILABLE`。

---

## 决策 2：三版石笋同台对比 —— **`L1` + `L2-Analytic（直接条件 GMM）` + `L2-Neural（CPU PyTorch CFM）`**
- **`L1`**：节点/时段等变参数化条件解律 + 共同潜空间低秩残差子空间（秩受训练矩阵秩约束；复用 DCT 时明确标为 codec 而非新贡献）+ 在线更新（记录模式坍缩与有效样本量）；
- **`L2-Analytic`**：主版本为**正则化条件 GMM 直接精确采样** $Q(x\mid C)$（显式标注 `base_generator`，绝不混同于区域条件采样 $Q(x\mid C, x\in R)$），默认关闭 Langevin（仅留可选消融 `approximate_conditional_mcmc`），显式冻结协方差正则化与特征值下界；
- **`L2-Neural`**：单线程 CPU PyTorch（`vram=0`）条件流匹配（显式区分共同 $r$ 维潜空间 CFM 与满维 CFM）；
- **公平性铁律**：三者共享完全相同的训练任务、每任务精英数、公开上下文、离散 decoder、repair 算子与调参预算；**“L1 与 L2 是否存在交叉相变及交叉点位置”明确列为可证伪实验假设**。

---

## 决策 3：源域规模 $M_{\mathrm{src}} \in \{8, 20, 50, 120\}$ 显式扫描 + 双口径公平档案对比
采用透明默认的 $50/50$ 训练–校准任务级拆分（严禁跨任务泄漏或把多精英解算作多任务）：
- $M_{\mathrm{src}}=8$（$4/4$）与 $M_{\mathrm{src}}=20$（$10/10$）：严格 95% 分裂共形退回全域（无非平凡有限秩）；小 $M$ 经验贝叶斯（EB）单列为 `model_based` 对照；
- $M_{\mathrm{src}}=50$（$25/25$）：95% 边际分裂共形取最大值 $k=25$；
- $M_{\mathrm{src}}=120$（$60/60$）：95% 边际分裂共形取 $k=58$；同时可审计 95%–95% 最大值 PAC/RCPS 版本（$k=60 \ge 59$）；
- **档案公平对比（红线 5）**：对比 Paper 1 及无校准基线时同时报告**相同总源任务获取预算**与**相同训练子集**两种口径，并另设固定几何/固定校准对照解耦规则切换效应。

---

## 决策 4：目标期刊与诚实独立性策略 —— **直冲 *Operations Research* (OR)**
- **诚实学术定位（红线 1 & 7）**：不再宣称与 Paper 1 “严格正交”或“$N_{\mathrm{BE}}$ 为首次提出”，明确定位为**具有清晰技术继承关系、但研究不同核心映射对象 $C \mapsto (R(C), Q(\cdot\mid C))$ 的独立研究**；投稿时主动提交 Paper 1 关联稿与一页《继承与新增贡献对照矩阵》；
- **OR 贡献门槛**：确认 Theorem 1′–4′ 是基础合法性契约，须在 Phase 1–2 结合 Track A 结构化求解或可归因耦合更新沉淀真正的 OR 原创理论/机制重量；
- **统计确认纪律**：严格区分开发诊断（Phase 1A，$n=12\text{–}20$）与冻结后独立确认（Phase 1B/3，$n_{\mathrm{test}} \ge 60$ + 簇感知外层档案重抽）；进入 Phase 1B 前显式锁定 5% 风险检验是一致性核查还是带余量/功效设计的严格确认（避免 $0.95^{60}\approx 4.6\%$ 陷阱）。

---

## 决策 5：工程依赖批准 —— **独立隔离安装 `highspy` 与单线程执行纪律**
- 在 `Bidirectional_Meta_Pruner/.venv_bmp/` 独立隔离环境部署锁版 `highspy`（用于 Track A 真实 `setSolution` warm-start 与精确接收日志；**绝对不触碰** Paper 1 已冻结的 `scomp-mainline-py310-20261017` 环境与 `OR_Submission_GP_FTA_Final_20261120/` 目录）；
- 集群派发 100% 遵循 `AGENTS.md`（`scheduleurm` + `node001–node006` + `vram=0` + 单线程 worker；本地仅执行编辑、wiring 单测与极轻量单线程 micro-profiling）。
