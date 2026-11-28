# 01. 前沿文献调研报告：双向搜索空间剪枝与生成式解流形优化（2019–2026）

> **调研目标**：系统盘点运筹优化（OR/MIP）、黑箱与贝叶斯优化（BO/BBO）、安全/共形风险控制（Conformal/PAC）以及生成式/函数空间优化（Generative CO & Function Lifting）四大流派中，与“**钟乳石（自上而下砍空间）+ 石笋（自下而上长解域）**”构想最接近的前沿文献，识别真正的学术空白与差异化站位。

---

## 一、核心结论（Executive Summary）

现有文献呈现非常清晰的**结构性割裂**：

1. **白箱组合优化 / MILP 领域**：天然具备“对偶割平面（钟乳石）+ 原问题启发式（石笋）”的 Primal–Dual 双向结构，近三年 ML4CO 在两端及融合上都极其活跃；但所有强结果都高度依赖**显式代数方程、LP 松弛对偶下界与精确投影**。
2. **黑箱 / 仿真 / 机会约束优化领域**：几乎全部处于**“单腿走路”**状态：
   - 做空间剪枝的（LA-MCTS、Transfer Search-Space Pruning）**缺乏分布无关的误砍保证（PAC validity）**，且不做从解到函数的生成式提升；
   - 做生成式/潜流形优化的（DDOM、Latent BO、Diffusion BO）**缺乏自上而下的硬/统计剪枝安全网**，遇到 OOD 偏移或严格机会约束验证极易“幻觉”；
   - 唯一有严格双向集合扩张/淘汰理论的 **SafeOpt 家族**，却受限于低维离散网格或强光滑假设，无法扩展到高维跨任务策略空间。
3. **真正的 OR 级真空白**：在**灰箱/黑箱 + 可快速验证或有限样本认证**的大规模参数化优化族中，构建一套同时具备 **(a) 分布无关 PAC-Valid 元割平面（钟乳石）**、**(b) 上下文条件解流形在线生长与抗偏移退火（石笋）**、以及 **(c) 验证反馈驱动的双向复杂度分离理论** 的统一框架。

---

## 二、四大相关流派详述

### 流派 A：白箱 ML 增强组合优化（Primal–Dual 双向范式，最接近“钟乳石+石笋”）

经典精确求解器（Concorde、Gurobi、SCIP）本身就是双向夹击的典范：对偶端通过 Branch-and-Bound 与 Cutting Planes 抬高下界（砍掉不可能子树），原问题端通过 Primal Heuristics / LNS 快速找到更优可行解（压低上界）。近年 ML4CO 系统性地用学习方法增强了这两端：

- **综述基准**：
  - **Scavuzzo et al. (2024 / 2026)**, *Machine Learning Augmented Branch and Bound for Mixed Integer Linear Programming*（系统综述 branching、cutting planes、primal heuristics、node selection 与 primal-dual gap integral 的联合优化）。
  - *Machine Learning for Cutting Planes in Integer Programming: A Survey*（IJCAI / 专题综述，聚焦割平面特征表示与选择评估）。
- **钟乳石端（Learning to Cut / Branch / Sample Complexity）**：
  - **Balcan, Prasad, Sandholm & Vitercik (NeurIPS 2021 Spotlight; NeurIPS 2022; CP 2022)**：*Sample Complexity of Tree Search Configuration: Cutting Planes and Beyond* 与 *Structural Analysis of Branch-and-Cut and the Learnability of Gomory Mixed Integer Cuts*。首次给出从实例分布学习割平面/树搜索策略的样本复杂度与泛化界。
  - **Paulus et al. (ICML 2022)**：*Learning to Cut by Looking Ahead (NeuralCut)*，用模仿学习逼近昂贵的前瞻割平面专家。
  - **Wang et al. (ICLR 2023)**：*Learning Cut Selection for MILP via Hierarchical Sequence Model (HEM)*，用分层强化学习联合决策“选哪些割平面、选多少条、按什么顺序加”。
  - **理论警示（2025–2026）**：*Theoretical Challenges in Learning for Branch-and-Cut* 指出，仅拟合局部单步 LP 界提升的模型可能在搜索树深处累积误差，导致树规模指数爆炸——证明局部代理与全局剪枝之间存在根本错位。
- **石笋端（Primal 预测、邻域扩张与热启动）**：
  - **Nair et al. (DeepMind, 2020)**：*Solving Mixed Integer Programs Using Neural Networks*，提出 **Neural Diving（预测局部整数解缩减子问题）+ Neural Branching（加速树剪枝）** 的经典双模块组合。
  - **Bertsimas & Stellato (Machine Learning 2021; INFORMS Journal on Computing 2022)**：*The Voice of Optimization* 与 *Online Mixed-Integer Optimization in Milliseconds*。将参数化优化最优解编码为“有效约束集 + 整数策略”，把问题参数直接映射到最优策略类别——这是“**从历史最优解归纳出参数到解结构函数律**”的 OR 标杆工作。
  - **Han et al. (ICLR 2023)**：*A GNN-Guided Predict-and-Search Framework for MILP*，先用 GNN 预测各变量边际概率，再在预测解周围的局部信任球（trust ball）内调求解器精确搜索。
  - **Huang et al. (ICML 2023 CL-LNS; ICML 2024 ConPaS)**：用对比学习区分高质量正样本解与劣质/不可行负样本解，指导大邻域搜索（LNS）和部分变量固定（Contrastive Predict-and-Search）。
  - **Sambharya, Hall, Amos & Stellato (JMLR 2024; 2025 延伸)**：*Learning to Warm-Start Fixed-Point Optimization Algorithms*，端到端学习热启动映射并给出 **PAC-Bayes 泛化性能保证**。
- **白箱随机/鲁棒代理嵌入**：
  - **Patel, Dumouchelle, Khalil & Bodur (NeurIPS 2022 Neur2SP; ICLR 2024 Neur2RO; NeurIPS 2024 Neur2BiLO)**：用神经网络拟合两阶段随机/鲁棒/双层规划的第二阶段值函数，并直接嵌入 MIP 或列与约束生成（CCG）循环。

> **对我们的启示与差距**：白箱线证明了“双向夹击 + 历史实例迁移”能带来数量级加速，但它完全依赖显式线性/整数代数式（可构造 LP 对偶下界、可直接调 Gurobi/SCIP 解缩减子问题）。一旦进入**黑箱仿真、非线性复杂策略、或未知随机机会约束**，显式对偶割平面不复存在，必须靠统计界与元先验重建“钟乳石”。

---

### 流派 B：黑箱 / 贝叶斯优化中的搜索空间划分与迁移剪枝（偏重“钟乳石”）

在高维黑箱优化（HDBO）中，主流思路通过空间划分、局部信任域或源域边界压缩来跳过荒漠：

- **递归空间划分**：
  - **Wang, Fonseca & Tian (NeurIPS 2020)**：*LA-MCTS (Learning Search Space Partition for Black-box Optimization using Monte Carlo Tree Search)*，用非线性分类器 + MCTS 递归把搜索空间切分成“好叶子/坏叶子”，并在好区域内套局部 BO / TuRBO。
  - **MCTS Space Transfer (2024)**：将 LA-MCTS 学到的空间划分树从 source tasks 迁移到新 target task。
- **嵌套随机子空间与局部信任域**：
  - **Eriksson et al. (NeurIPS 2019 TuRBO; AISTATS 2021 SCBO)**：局部高斯过程信任域避免全局高维过探索。
  - **Papenmeier, Nardi & Poloczek (NeurIPS 2022 BAxUS)**：嵌套随机嵌入子空间，随采样推进动态扩张有效维度，避免固定低维嵌入误杀最优解。
- **跨任务搜索空间学习/剪枝**：
  - **Perrone et al. (NeurIPS 2019)**：*Learning Search Spaces for Bayesian Optimization*，从历史任务最优点直接学习紧凑搜索盒/椭球子空间，剪掉无效边界区域。
  - **Fan et al. (TMLR 2024 MPHD)** 与 **Deshwal et al. (2024)**：跨异构搜索空间的层次 GP 预训练与迁移。
  - **ECML PKDD 2025**：*Designing Search Space for Unbounded Bayesian Optimization via Transfer Learning*，面向无界空间的迁移剪枝设计。

> **对我们的启示与差距**：① LA-MCTS 与 Perrone 式空间剪枝几乎全是**启发式切分**，缺乏分布无关的“误砍最优解概率 $\le \delta$”的数学担保；② 它们只是把原空间切成一个矩形盒或分类器半空间，**并未从已有最优解向上提炼出随任务上下文 $c$ 变化的显式函数/低维解流形**；③ 遇到跨任务分布偏移时，静态缩小后的搜索空间反而会把真实最优点永远挡在外面。

---

### 流派 C：安全淘汰与分布无关共形/PAC 风险控制（提供“可证钟乳石”的数学武器）

如何在没有 LP 对偶的黑箱世界里，实现像 Concorde 一样“**砍得掉、且有数学担保不砍错**”？两条理论线提供了核心工具：

- **黑箱双向集合扩张/淘汰（SafeOpt 家族）**：
  - **Sui et al. (ICML 2015 SafeOpt)**、**Turchetta et al. (NeurIPS 2019 GoOSE)**：从初始安全点**自下而上扩张安全集（Expanders）**，同时用 GP 置信上下界**自上而下淘汰必然次优的点（Maximizers pruning）**。
  - **Real-$\eta$-SafeOpt / LoSBO (2024–2025)**：修补经典 SafeOpt 置信界的频率派安全漏洞，并探索仅依赖 Lipschitz 条件的无 RKHS 范数框架。
  - **瓶颈**：强依赖逐点离散网格或紧 Lipschitz 常数，难以扩展到 $d \ge 50$ 的高维复杂策略空间，且缺乏跨任务元先验。
- **分布无关共形风险控制与 PAC 剪枝**：
  - **Bates, Angelopoulos, Lei, Malik & Jordan (JACM 2021)**：*Distribution-Free, Risk-Controlling Prediction Sets (RCPS)*，基于可交换校准集给出有限样本、高概率的风险控制集保证。
  - **Angelopoulos, Bates, Fisch, Lei & Schuster (ICLR 2024 Spotlight)**：*Conformal Risk Control (CRC)*，将分布无关风险控制简化到期望紧界 $O(1/n)$，并扩展到分布偏移、分位数风险与多任务场景。
  - **PAC-Conformal Filtering / Conformal Policy Control / Optimization-Aware Conformal Screening (2024–2026)**：开始将共形边界用于树搜索剪枝、候选动作集压缩与安全策略筛选。

> **对我们的启示与差距**：**RCPS / CRC 是给黑箱“钟乳石”装上数学保险丝的最佳工具**——用源域校准集标定“最优解保留阈值” $\hat{\lambda}$，就能不依赖高斯/RKHS 假设，直接给出有限样本分布无关的 **PAC-Valid Meta-Cut**（误砍最优解概率 $\le \delta_{\mathrm{cut}}$）。但现有共形工作大多只做单次静态筛选（Predict-then-Prune），**尚未与“自下而上的生成式石笋”及“在线验证器反馈循环”深度耦合**。

---

### 流派 D：自下而上的生成式解流形与函数空间提升（偏重“石笋”）

与你构想中“**从单一最优解扩展成函数关系，再扩展成高概率解空间区域**”最契合的前沿方向包括三条支线：

- **摊销优化（Amortized Optimization）**：
  - **Brandon Amos (Foundations and Trends in Machine Learning, 2023)**：*Tutorial on Amortized Optimization*，系统总结学习 $c \mapsto x^\star(c)$ 的神经网络映射，把重复求解摊销到前向传播。
- **扩散模型 / 生成式优化（从离散/连续历史最优解学条件分布）**：
  - **Krishnamoorthy, Mashkaria & Grover (ICML 2023 DDOM)**：用条件扩散模型 + 无分类器引导做离线黑箱逆向设计，直接生成超越训练集最高分的新解。
  - **Sun & Yang (NeurIPS 2023 DIFUSCO)** 与 **Li et al. (NeurIPS 2023 T2T; Fast T2T)**：用图扩散从历史组合最优解学解分布，并在测试期用目标梯度搜索（T2T）修正分布偏移。
  - **Di Vito, Guven, Badnava, Deka, Sundar & Fioretto (2026, Constrained Graph Diffusion / CGD)**：在逆向扩散采样内部直接嵌入无训练可行性投影算子，将预测出的离散变量固定后交给数值求解器解连续子问题，在 AC-OPF 等问题上提速高达 $543\times$。
  - **GMFoO (2025) & DPO-style Generative Acquisition (2026)**：将复杂设计空间映射到多潜流形或直接训练生成模型匹配高采集价值候选分布。
- **函数/程序空间提升（Solution $\to$ Generating Function）**：
  - **Romera-Paredes et al. (Nature 2024 FunSearch)**、**Liu et al. (ICML 2024 EoH)**、**Google DeepMind (2025 AlphaEvolve)**：不再搜索单个具体解，而是结合自动验证器在**函数/启发式程序空间**里进化出能跨规模生成高质量解的构造律。

> **对我们的启示与差距**：纯生成式石笋（DDOM / DIFUSCO / Amortized Optimization）的致命软肋非常一致——**① 无全局淘汰界（无法排除坏区、无法证明接近最优）；② 对跨实例 OOD 分布偏移高度脆弱（在严格验证/机会约束下极易批量产出“看着像好解但验证失败”的幻觉样本）**。

---

## 三、竞品能力对照矩阵与“真空白”锁定

| 方法 / 流派 | 黑箱或灰箱可用 | 跨实例元表示（变维） | 自上而下剪枝 + 概率/数学保证 | 自下而上生成式解流形（上下文条件） | 验证器驱动双向在线闭环 | OOD 分布偏移防负迁移 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 经典 MIP (Concorde/Gurobi) | ✗（纯白箱） | ✗ | ✓✓（确定性对偶） | 局部启发式 | ✓✓（Primal–Dual） | N/A |
| ML-for-MIP (Neural Diving+Cut / Predict-and-Search / CGD) | ✗（需代数约束） | ✓（GNN） | ✓（LP 割平面） | ✓（GNN/扩散） | 部分 | 弱 |
| LA-MCTS / MCTS-Transfer / Perrone Space Pruning | ✓ | 弱 | 启发式（无 PAC 界） | ✗ | 单向切分 | 弱 |
| SafeOpt / Real-$\eta$-SafeOpt / LoSBO | ✓（低维） | ✗ | ✓（UCB/LCB 淘汰） | 局部安全扩张（非生成） | ✓（低维网格） | ✗（单任务） |
| Diffusion / Latent BO (DDOM / GMFoO) | ✓ | 部分 | ✗ | ✓✓（生成流形） | 弱 | 弱（易幻觉） |
| FunSearch / EoH / AlphaEvolve | ✓（需快验证） | ✓（程序空间） | ✗ | ✓✓（函数/算法级） | 单向进化 | 依赖验证器 |
| **Paper 1（已完成 OR 稿：Certification-Aligned Search）** | **✓（随机认证）** | **✓（12 维 $\psi$）** | **✓✓（验证侧内缩割平面）** | **初级（静态 DCT 模板）** | **半双向（搜索-认证耦合）** | **✓（Mallows $\eta$ 退火）** |
| **Paper 2 目标（Bidirectional Meta-Pruner）** | **✓（灰箱/黑箱皆可）** | **✓（元表示 $\psi$）** | **✓✓（PAC-Valid Meta-Cuts + 在线收紧）** | **✓✓（在线生长的条件解流形 $G_\theta(z;c)$）** | **✓✓（验证驱动双向夹击）** | **✓✓（在线偏移检测 + 安全退火）** |

### 核心学术空白总结

把上面所有文献压成一句话：
> **白箱里有 Primal–Dual（靠显式 LP 对偶），低维黑箱里有 SafeOpt（靠逐点网格），生成式里有 Diffusion/FunSearch（靠无安全网猜测）；但在“高维、跨实例、灰箱/黑箱、且验证器存在明确统计或计算契约”的运筹优化问题里，还没有一套把“PAC 有效自上而下元割平面”与“抗偏移自下而上条件解流形生成”通过验证器闭环统一，并给出严格样本/查询复杂度分离定理的理论与算法框架。**
