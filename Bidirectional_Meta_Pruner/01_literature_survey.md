# 01. 前沿文献调研报告：统计局部化、条件解生成与双向优化剪枝（2019–2026，v1.2.1）

> **v1.2.1 更新要点**：同步 GPT-6 Pro 第二轮基于 Paper 1 真实主稿/EC/源码的复核结论——① 彻底修正脉络 E 与 Paper 1 对照行中的不准确归因（删除“静态档案净效应 +0.012 SD”“仅静态模板”等说法）；② 准确记录 Paper 1 已有组件（$\psi_C(x)$、8 响应谱模态、DCT-II 模板、Mallows 收缩与 145/172 流源模板在线释放、EC Table EC.27 档案回本 $N_{\mathrm{BE}}$）；③ 统一无碰撞符号（$\varepsilon_{\mathrm{opt}}, \kappa$），将 Paper 2 的增量标准锚定为**在相同公开信息与强完整前作基线上证明 $C \mapsto (R(C), Q(\cdot\mid C))$ 的真实残余价值**。

---

## 一、宏观格局判断

近六年（2019–2026）运筹优化（OR/MIP）、高维黑箱优化（HDBO）、共形风险控制（Conformal/RCPS/CRC）与生成式组合优化（Diffusion/Amortized CO）正在快速合流。必须正视的现实是：**大多数单一组件（预测变量固定、历史搜索空间压缩、共形风险校准、生成式解采样、在线区域划分）在各自子社区都已有强代表作，绝不能通过“把六个模块拼在一个功能勾选表里”来宣称学术空白。**

真正尚未被打穿的 OR 核心研究问题是：
> **在相同公开信息、解质量、风险与预算标准下，统计局部化（尤其是“至少保留一个 $\varepsilon_{\mathrm{opt}}$-近优解”的集合级共形区域 $R(C)$）与直接条件解生成分布 $Q(\cdot\mid C)$ 何时具有可量化的互补性，能在把离线训练/校准/见证构造与在线生成/投影/修复/求解/验证全部计费后，稳定优于强单模块、静态组合、完整域热启动、简单预算分配组合以及具备在线收缩与模板退出的完整前作基线，并在分布偏移下提供可审计的恢复与预算保护？**

---

## 二、五大相关文献脉络（含 2025–2026 直接近邻）

### 脉络 A：白箱 ML 增强组合优化与 Primal–Dual 耦合
- **综合综述**：**Scavuzzo et al. (2024 / 2026)**, *Machine Learning Augmented Branch and Bound for Mixed Integer Linear Programming*（系统整理 branching、cutting planes、primal heuristics 与 primal-dual gap integral）。
- **对偶割平面与理论边界**：
  - **Balcan, Prasad, Sandholm & Vitercik (NeurIPS 2021; NeurIPS 2022; CP 2022)**：割平面与树搜索配置的样本复杂度界。
  - **Paulus et al. (ICML 2022, NeuralCut)** & **Wang et al. (ICLR 2023, HEM)**：前瞻模仿学习与分层序列割平面选择。
  - **Cheng et al. (ICML 2026)**, *Theoretical Challenges in Learning for Branch-and-Cut*（[PMLR v306](https://proceedings.mlr.press/v306/cheng26a.html)）：证明局部单步评分或根割微小误差可能导致搜索树规模指数级差异——直接警示：**几何体积缩小不等于 MILP 实际求解工作量下降，必须实测真实节点数与同质量门槛 time-to-quality**。
- **原问题预测、邻域局部化与热启动**：
  - **Nair et al. (2020)**：Neural Diving + Neural Branching。
  - **Bertsimas & Stellato (ML 2021; IJOC 2022)**：*The Voice of Optimization* 与 *Online Mixed-Integer Optimization in Milliseconds*（将实例参数映射到最优有效约束/整数策略编码）。
  - **Han et al. (ICLR 2023)**：*A GNN-Guided Predict-and-Search Framework for MILP*（[arXiv:2302.05636](https://arxiv.org/abs/2302.05636)，预测边际概率并在信任球内调用求解器）。
  - **Huang et al. (ICML 2023 CL-LNS; ICML 2024 ConPaS)**（[PMLR v235](https://proceedings.mlr.press/v235/huang24f.html)，利用正负/不可行解对比学习预测部分变量固定后求缩减 MILP）。
  - **Sambharya, Hall, Amos & Stellato (JMLR 2024)**：*Learning to Warm-Start Fixed-Point Optimization Algorithms*（带 PAC-Bayes 泛化界）。
  - **Patel, Dumouchelle, Khalil & Bodur (NeurIPS 2022 Neur2SP; ICLR 2024 Neur2RO; NeurIPS 2024 Neur2BiLO)**：两阶段随机/鲁棒/双层规划二阶段值函数代理嵌入。

### 脉络 B：共形预测、风险控制与优化结合（2025–2026 最直接近邻！）
- **理论基石**：
  - **Bates, Angelopoulos, Lei, Malik & Jordan (JACM 2021, RCPS)**（[arXiv:2101.02703](https://arxiv.org/abs/2101.02703)）：有限样本高概率风险控制集（双参数 $(\delta, \beta)$）。
  - **Angelopoulos, Bates, Fisch, Lei & Schuster (ICLR 2024, CRC)**（[arXiv:2208.02814](https://arxiv.org/abs/2208.02814)）：期望风险控制 $O(1/n)$ 紧界与偏移扩展。
  - **Gao et al. (ICML 2025)**, *Volume Optimality in Conformal Prediction with Structured Prediction Sets*（[PMLR v267](https://proceedings.mlr.press/v267/gao25k.html)）：严格刻画结构化共形预测集的体积最优性与不可能性边界——警示**覆盖率达标不自动保证小体积**。
- **2025–2026 直接交叉近邻（必须正面定位与对比）**：
  1. **Clarke et al. (ICML 2026)**, *Conformal Prediction for Early Stopping in Mixed Integer Optimization*（[PMLR v306](https://proceedings.mlr.press/v306/clarke26a.html)）：将跨相似 MIP 实例的学习、共形校准与概率性最优差距证书结合用于求解器早停。**差异**：它校准的是*求解器停止时刻的最优差距*，而非*搜索前的几何缩减与条件生成闭环*。
  2. **NeurIPS 2025**, *Conformal Mixed-Integer Constraint Learning with Feasibility Guarantees*（[NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/73b0f567e5471e73261853dc962c92bf-Abstract-Conference.html)）：研究共形约束学习与 MIP 可行性保证（依赖条件独立假设）。**差异**：保护对象是*未知约束的可行性边界*，而非*近优解集合保留与验证成本耦合*。
  3. **Prinster et al. (ICML 2026)**, *Conformal Policy Control*（[PMLR v306](https://proceedings.mlr.press/v306/prinster26a.html)）：以安全参考策略为锚点做共形有限样本风险调节。**差异**：聚焦策略安全激进度的标量调节，而非高维混合空间剪枝与条件流形生成耦合。
  4. **SP-BO (ISEDA 2026)**（[IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11751404)）：在离线数据库上结合共形过滤、在线再校准与偏移保护做黑箱 BO。**差异**：偏向近似概率筛选，未研究集合级近优保留、显式多面体投影与全成本互补分析。

### 脉络 C：黑箱搜索空间学习、分区与安全淘汰
- **Perrone et al. (NeurIPS 2019)**：*Learning Search Spaces for Bayesian Optimization*（从源任务学习紧凑搜索盒/椭球）。
- **Wang, Fonseca & Tian (NeurIPS 2020 LA-MCTS; 2024 MCTS-Transfer)**：在线区域学习 + 非线性分区树 + 局部优化器（注意：LA-MCTS 具备在线区域学习与局部模型，并非静态盒剪枝）。
- **Eriksson et al. (NeurIPS 2019 TuRBO; AISTATS 2021 SCBO)** & **Papenmeier et al. (NeurIPS 2022 BAxUS)**：高维局部信任域、受约束信任域与嵌套随机子空间。
- **Fan et al. (TMLR 2024 MPHD)** & **ECML PKDD 2025**：异构/无界搜索空间的迁移学习。
- **Sui et al. (ICML 2015 SafeOpt)** / **Turchetta et al. (NeurIPS 2019 GoOSE)** / **Real-$\eta$-SafeOpt & LoSBO (2024–2025)**：低维局部安全集扩张 + 置信界淘汰。

### 脉络 D：条件解生成、摊销优化与函数空间提升
- **Amos (FnTML 2023)**：*Tutorial on Amortized Optimization*（学习 $c \mapsto x^\star(c)$）。
- **Krishnamoorthy et al. (ICML 2023 DDOM)**：离线黑箱逆向条件扩散。
- **Sun & Yang (NeurIPS 2023 DIFUSCO)** & **Li et al. (NeurIPS 2023 T2T; Fast T2T)**：图扩散解分布学习 + 测试期梯度搜索。
- **Di Vito et al. (2026, Constrained Graph Diffusion / CGD)**：逆向扩散内嵌可行性投影 + 离散固定后调用连续数值求解器。
- **Romera-Paredes et al. (Nature 2024 FunSearch)** / **Liu et al. (ICML 2024 EoH)** / **DeepMind (2025 AlphaEvolve)**：在函数/程序空间借助验证器进化生成律。

### 脉络 E：本团队 Paper 1（*Certification-Aligned Search*，待投 OR — 诚实技术继承基线）
- Paper 1 聚焦**单任务有限样本独立二项认证下的搜索失配（$\Theta(\sqrt{(\log K)/K})$）与多槽级联部署安全**，同时已在系统中实现了公开运营摘要 $\psi_C(x)$、逆占有率去偏与 8 个正交响应谱模态、$r_{\mathrm{dct}}=12$ 跨维 DCT-II 暖启动模板、目标精英候选池、Mallows $\eta$ 收缩与源模板在线退出（172 流中 145 流在首轮自适应查询前即释放模板），并在 EC Table EC.27 中研究了档案成本回本 $N_{\mathrm{BE}}$（$B_{\mathrm{src}}=1428$，Staffing full break-even 为 11 个任务）。
- Paper 1 实证显示：完整配置 `warm Cascade KG` 与轻量 `CA-TS` 在 86 任务总池上差异为 `0.0123` SD（95% CI `[-0.1014, 0.1260]`, $p=0.830$，在 Staffing 上显著占优而在 Traffic 上认证率较低），说明跨任务收益具有显著异质性且单靠完整配置对比难以隔离先验净效应；同时 raw$\to$summary 贡献 `+0.572` SD，提示**在相同 $\psi$ 下证明新增局部化与条件解生成的残余收益是严格门槛**。Paper 2 承接其公开摘要与终端认证后端，专门攻克 Paper 1 尚未研究的**集合级近优保留区域 $R(C)$ 与直接条件多峰解分布 $Q(\cdot\mid C)$ 的互补求解机制**。

---

## 三、直接近邻精细对照（按保证对象、信息权限与成本契约）

| 代表近邻 | 保护/校准对象 | 依赖的结构/信息权限 | 成本与验证耦合 | OOD / 失配保护机制 | Paper 2 必须证明的实质增量 |
|---|---|---|---|---|---|
| **Predict-and-Search / ConPaS** (ICLR 23 / ICML 24) | 预测变量边际与经验固定质量（无分布无关任务级保留界） | 完整白箱 MILP 显式二分图与精确子求解器 | 无显式 $\kappa/\rho$ 全成本验证比分析 | 局部信任球放宽（无基线预算保护） | ① **集合级 $\varepsilon_{\mathrm{opt}}$-近优保留**（对抗多重/对称最优）；② 在完整域热启动与静态固定对照下量化净求解收益 |
| **Clarke et al. (ICML 2026)** | 求解器早停时刻的最优差距（共形校准） | 白箱 MIP 求解过程迹与下界特征 | 节省尾部收敛时间，不改变候选生成 | 共形校准（受偏移影响） | 将共形保证前移到**搜索域局部化与候选质量耦合**，且可扩展至无显式对偶下界的随机验证/黑箱场景 |
| **Conformal MICL (NeurIPS 2025) / CPC (ICML 2026)** | 学习约束的可行性 / 参考策略安全激进度 | 约束样本条件独立 / 安全参考策略 | 聚焦可行性安全，不建解流形生成 | 安全基准锚定 | 严格分账**近优保留风险 $\delta_{\mathrm{cut}}$** 与 **错误认证风险 $\delta_{\mathrm{verify}}$**，研究两模块互补与更新收益 |
| **LA-MCTS / Perrone / SP-BO (2019–2026)** | 启发式分区 / 经验边界盒 / 近似概率过滤 | 仅需黑箱评估（SP-BO 需离线库） | 缺少精确 $\kappa$（好解质量保留）与投影/修复全计费 | 在线再校准或局部重启（无隐藏外谷预算保护） | ① 精确任务级边际/PAC 集合保留；② 比较 L1 / 直接条件 GMM / 神经 CFM 与局部化的交互 $I>0$；③ 全成本审计与确定性基线预算保护 |
| **Paper 1（Certification-Aligned Search，技术继承基线）** | 单任务有限样本二项认证部署安全（$\Pr(E_{\mathrm{FC}}) \le \delta$）与认证对齐最优 | 公共运营摘要 $\psi_C(x)$ + 8 响应谱模态 + DCT 模板 + 独立随机验证器 | 验证器重塑单任务采集与多槽分配；EC Table EC.27 已含源调用回本 | Mallows $\eta$ 收缩 + 模板在线释放（145/172 流）+ 方差回退 | **必须以完整 Paper 1（含在线释放、同 $\psi$、匹配二项似然）为强基线**，证明新增的集合保留区域 $R(C)$ 与直接条件多峰解分布 $Q(\cdot\mid C)$ 在相同公开信息与公平档案预算下产生可归因的新增残余增益 |
