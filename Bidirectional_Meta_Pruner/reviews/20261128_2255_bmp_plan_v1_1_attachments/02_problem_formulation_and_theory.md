# 02. 问题形式化、双向算子设计与理论蓝图（v1.1 审阅加固版）

> **版本变更（v1.0 $\to$ v1.1）**：根据 OR 领域编辑视角对抗审阅，补齐 4 处核心数学与算法防线——① 钟乳石改写为**显式可投影/可采样的几何割平面**（彻底消除高维拒绝采样诅咒）；② Theorem 1 诚实拆分为 **Exact-Optimum Mode（Track A）** 与 **Archive-Domination Mode（Track B/C）**；③ Theorem 3 严格分离**无分布保证层**与**灰箱确定性/黑箱软引导层**，并加入**协变量预膨胀 + 边界压力外扩**双触发防线；④ Theorem 2 明确刻画同分布效率与偏移稳健性的双轴互补优势。

---

## 一、统一问题设定：可验证参数化难优化族（Verifiable Hard-Optimization Family）

考虑一族由可观测实例上下文 $c \in \mathcal{C}$ 索引的优化问题 $\mathcal{P}(c)$：
$$
\min_{x \in \mathcal{X}(c)} \; J(x; c)
\qquad \text{s.t.} \qquad
x \in \mathcal{F}(c),
$$
其中：
- 决策空间 $\mathcal{X}(c) = \mathcal{X}_{\mathrm{bin}}(c) \times \mathcal{X}_{\mathrm{cont}}(c) \subset \{0,1\}^{d_b(c)} \times \mathbb{R}^{d_c(c)}$，总维数 $d(c) = d_b(c) + d_c(c) \gg 1$，允许不同实例具有不同维数（如不同设施数、时段数、路口数）；
- 为了让所有算子原生支持变维外推（$d(c_s) \to d(c_t)$），每个实例上下文统一表示为结构化三元组：
  $$
  c = \big(c_{\mathrm{glob}} \in \mathbb{R}^{p_g},\; C_{\mathrm{item}} \in \mathbb{R}^{d(c) \times p_{\mathrm{item}}},\; \mathcal{B}(c)\big),
  $$
  其中 $c_{\mathrm{glob}}$ 是实例级全局摘要，$C_{\mathrm{item}}$ 是逐决策分量/节点的公开局部特征，$\mathcal{B}(c)$ 是可选的跨规模正交谱基算子（如 DCT-II 或图拉普拉斯基；纯黑箱固定维任务时退化为恒等映射）；
- 历史源域档案包含训练集 $\mathcal{H}_{\mathrm{trn}} = \{(c_m, \mathcal{D}_m, \hat{x}_m^{\mathrm{ref}})\}_{m=1}^{M_{\mathrm{trn}}}$ 与独立留出的校准集 $\mathcal{H}_{\mathrm{cal}} = \{(c_m, \hat{x}_m^{\mathrm{ref}})\}_{m=1}^{M_{\mathrm{cal}}}$（总源域规模 $M_{\mathrm{src}} = M_{\mathrm{trn}} + M_{\mathrm{cal}}$）：
  - 在 **Track A（灰箱精确真值区）** 中，$\hat{x}_m^{\mathrm{ref}} = x_m^\star$ 为求解器给出的精确全局最优解；
  - 在 **Track B / C（高维随机仿真 / 纯黑箱区）** 中，$\hat{x}_m^{\mathrm{ref}} = \tilde{x}_m$ 为源域参考求解器得到的历史存档精英解（绝不伪称为全局真最优）。

### 统一验证器契约 $\mathcal{V}_t(x)$

- **Regime D（确定性快验证）**：给定 $x$，毫秒级精确返回 $(x \in \mathcal{F}(c_t),\, J(x; c_t))$（如固定两阶段随机规划第一阶段决策后快速求二阶段，或确定性黑箱评估）。
- **Regime S（有限样本随机认证，承接 Paper 1）**：约束为机会约束 $p_t(x) \le \alpha$，验证器 $\mathcal{V}_t$ 通过 $K$ 次独立新仿真与精确二项检验（含路径等价序贯提前终止）在容错水平 $\delta$ 下返回认证结果。

目标是在预算 $B$ 内返回通过验证器认证的部署解 $\hat{x}_t$，最小化部署次优遗憾 $\mathrm{Reg}_t(\hat{x}_t) = J(\hat{x}_t; c_t) - J(x_t^\star; c_t)$（若全部未认证则退回安全基准 $x_t^{\mathrm{sq}}$）。

---

## 二、三大解耦组件：元表示 + 显式几何钟乳石 + 双版本石笋

### 组件 0：跨实例商空间元表示 $\psi(x; c)$

- **Track A / B**：零泄漏公共运营摘要 $\psi(x; c) \in \mathbb{R}^{d_\psi}$（利用率、裕度、暴露度、平滑性、网络瓶颈统计，承接 Paper 1 经验证的最大单一杠杆 `+0.572` SD）；
- **Track C（纯黑箱）**：不依赖物理公式，仅使用数据驱动谱/矩与坐标统计特征。

---

### 组件 1：显式几何钟乳石算子 $\mathcal{S}^\downarrow$（告别拒绝采样诅咒！）

> **v1.1 核心架构原则**：钟乳石 $\mathcal{R}_{\mathrm{cut}}^{(k)}(c_t)$ **绝不定义为无法采样的黑箱隐式水平集**，而必须由**显式可投影、可直接均匀采样、可直接交给子求解器（HiGHS / BO）的几何割平面**构成：

$$
\mathcal{R}_{\mathrm{cut}}^{(k)}(c_t)
\;=\;
\underbrace{\mathcal{R}_{\mathrm{meta}}(\hat{\lambda}_k; c_t)}_{\text{第 1 层：显式共形/EB 几何割平面}}
\;\cap\;
\underbrace{\mathcal{R}_{\mathrm{ver}}(c_t)}_{\text{第 2 层：验证契约解析割平面}}
\;\cap\;
\underbrace{\mathcal{R}_{\mathrm{inc}}^{(k)}(U_k; c_t)}_{\text{第 3 层：在线确定性/局部排除割}}.
$$

1. **第 1 层：显式几何共形/EB 元割平面 $\mathcal{R}_{\mathrm{meta}}(\hat{\lambda}; c_t)$**
   - **离散分量（Conformal Variable-Fixing Cuts）**：源域模型预测各二进制变量 $x_j \in \{0,1\}$ 的最优概率 $\hat{q}_j(c) \in (0,1)$。定义实例级最大错判裕度非一致性分数：
     $$
     s_m^{\mathrm{bin}} = \max_{j \in [d_b(c_m)]} \Big| \hat{x}_{m,j}^{\mathrm{ref}} - \hat{q}_j(c_m) \Big| \in [0, 1].
     $$
     校准单一标量阈值 $\hat{\lambda}_{\mathrm{bin}} \in (0, 1)$ 后，对任意新实例 $c_t$：凡 $\hat{q}_j(c_t) < 1 - \hat{\lambda}_{\mathrm{bin}}$ 保持自由，而 $\hat{q}_j(c_t) > \hat{\lambda}_{\mathrm{bin}}$ 直接固定为 $x_j = 1$、$\hat{q}_j(c_t) < 1 - \hat{\lambda}_{\mathrm{bin}}$ 对称侧（即 $1 - \hat{q}_j(c_t) > \hat{\lambda}_{\mathrm{bin}}$）直接固定为 $x_j = 0$（等价于 $x_j$ 仅保留满足 $|x_j - \hat{q}_j(c_t)| \le \hat{\lambda}_{\mathrm{bin}}$ 的取值）！这**直接将 $2^{d_b}$ 组合空间显式砍成极小规模子 MILP**。
   - **连续/谱分量（Conformal Sup-Norm Box & Linear Polyhedral Cuts）**：源域模型预测逐分量中心与尺度 $(\hat{\mu}_j(c), \hat{\sigma}_j(c))$ 及 $L$ 个线性聚合不变量 $a_\ell(c)^\top x$（例如总容量、总班次预算、低频谱能量）的预测区间 $(\hat{b}_\ell(c), \hat{\tau}_\ell(c))$。定义联合上确界非一致性分数：
     $$
     s_m^{\mathrm{cont}} = \max\!\left\{
       \max_{j} \frac{|\hat{x}_{m,j}^{\mathrm{ref}} - \hat{\mu}_j(c_m)|}{\hat{\sigma}_j(c_m)},\;\;
       \max_{\ell \in [L]} \frac{|a_\ell(c_m)^\top \hat{x}_m^{\mathrm{ref}} - \hat{b}_\ell(c_m)|}{\hat{\tau}_\ell(c_m)}
     \right\}.
     $$
     校准单一标量 $\hat{\lambda}_{\mathrm{cont}}$ 后，诱导出的剪枝域为**显式紧缩多面体/盒**：
     $$
     \mathcal{R}_{\mathrm{meta}}^{\mathrm{cont}}(\hat{\lambda}; c_t) = \Big\{ x \in \mathcal{X}_{\mathrm{cont}}(c_t) : |x_j - \hat{\mu}_j(c_t)| \le \hat{\lambda}\hat{\sigma}_j(c_t),\;\; |a_\ell(c_t)^\top x - \hat{b}_\ell(c_t)| \le \hat{\lambda}\hat{\tau}_\ell(c_t) \Big\}.
     $$
     - **零拒绝采样灾难**：对该紧缩盒可直接解析投影（逐分量 clip + $O(L)$ 次 Dykstra/QP 线性投影），也可直接精确均匀采样或直接写入子求解器约束！
   - **双模式诚实校准（覆盖小 $M$ 与大 $M$ 全区间）**：
     - 当独立校准集满足 $M_{\mathrm{cal}} \ge \lceil 1/\delta_{\mathrm{cut}} \rceil - 1$（如 $\delta_{\mathrm{cut}}=0.05$ 时 $M_{\mathrm{cal}} \ge 19$，对应 $M_{\mathrm{src}} \in \{50, 120\}$）：采用**严格分裂共形 / RCPS 分位数** $\hat{\lambda}_0 = Q_{\lceil(M_{\mathrm{cal}}+1)(1-\delta_{\mathrm{cut}})\rceil / M_{\mathrm{cal}}}(\{s_m\})$，享受严格无分布有限样本保证；
     - 当 $M_{\mathrm{src}} \in \{8, 20\}$（小样本区）：显式切换为**经验贝叶斯学生-$t$ 校准界**（LOO 残差估计自由度与尺度），在文档与理论中诚实标注为参数化小样本退化模式，绝不伪造无分布声明。

2. **第 2 层：验证契约解析割平面 $\mathcal{R}_{\mathrm{ver}}(c_t)$**
   - Regime D：显式结构约束与快速可行性检查；
   - Regime S（承接 Paper 1 Theorem 1）：认证内缩界 $p(x) \le \alpha - c_0\sqrt{(\log K)/K}$ 过滤认证死区。

3. **第 3 层：在线割平面（严格分层，绝不混用假设）**
   - **灰箱精确模式（Track A）**：新 incumbent $U_k$ 直接作为上界传入子求解器 / 线性下界割平面（$\delta_{\mathrm{online}} = 0$，确定性不误砍）；验证失败的离散构型直接加 **no-good 排除割**；
   - **纯黑箱/随机模式（Track B / C）**：为避免未经验证的 RKHS 范数假设破坏无分布安全保证，GP 的下界得分仅作**软采集排序优先级**，不做硬淘汰（仅对明确结构单调的已知不可行锥或可证置信序列做硬剪枝）。

4. **双触发钟乳石抗 OOD 外扩门（解决“钟乳石自己砍错”的盲区！）**
   - **触发器 A（零查询协变量偏移预膨胀）**：在开始采样前计算目标上下文 $c_t$ 距源域上下文分布 $\{c_m\}$ 的归一化 Mahalanobis 距离 $D_{\mathrm{cov}}(c_t)$；当 $D_{\mathrm{cov}}(c_t)$ 超过源域分位数阈值时，按 $\hat{\lambda}_0 \leftarrow \hat{\lambda}_0 \cdot (1 + \kappa_{\mathrm{cov}}[D_{\mathrm{cov}}(c_t) - q_{\mathrm{cov}}]_+)$ 自动预放宽初始割平面；
   - **触发器 B（在线边界压力外扩 Boundary-Pressure Relaxation）**：若当前最佳已验证解 $\hat{x}_t^{(k)}$ 的分量持续紧贴 $\mathcal{R}_{\mathrm{meta}}(\hat{\lambda}_k; c_t)$ 边界（例如 $\max_j |x_j - \hat{\mu}_j| / (\hat{\lambda}_k \hat{\sigma}_j) \ge 0.92$），立即将该方向（或全局）割平面边界外扩 $\hat{\lambda}_{k+1} = \min(\lambda_{\max}, 1.35\,\hat{\lambda}_k)$，彻底封死“OOD 下最优点被源割平面锁死在门外”的漏洞！

---

### 组件 2：双版本石笋算子 $\mathcal{S}^\uparrow$（`L1` + `L2-Analytic` + `L2-Neural` 同台竞技）

所有版本统一在结构化上下文接口 $(c_{\mathrm{glob}}, C_{\mathrm{item}}, \mathcal{B}(c_t))$ 上运行，全部原生支持定维（Track C）与变维（Track A/B）：

1. **`Stalagmite-L1`（结构化/等变参数化条件解律）**
   - 通过共享节点/时段参数映射 $x_j^{(0)} = g_\theta^{\mathrm{item}}(C_{\mathrm{item}, j}, c_{\mathrm{glob}})$（或跨规模谱基系数回归）构造实例条件中心，再提取源域残差的前 $r$ 个主正交方向构成 $r$-维低秩流形 $x = G_\theta^{\mathrm{L1}}(z; c_t)$（$z \in \mathbb{R}^r$）。
   - **在线生长**：每验证出新优解，用加权在线增量 SVD 将流形中心与前 $r$ 切空间向目标任务的真实局部谷底旋转漂移。
2. **`Stalagmite-L2-Analytic`（纯 NumPy/SciPy 解析多峰条件流）**
   - 在固定维谱/等变潜空间 $\xi \in \mathbb{R}^{r_{\mathrm{lat}}}$（$r_{\mathrm{lat}} \le 24$）上，联合拟合 $(\xi, \tilde{c})$ 的正则化条件高斯混合（Conditional GMM）及其闭式解析条件得分场 $\nabla_\xi \log p(\xi \mid c_t)$，结合短步长 Langevin / ODE 流与 $\mathcal{R}_{\mathrm{cut}}^{(k)}$ 显式投影采样。
   - **优势**：零梯度爆炸、原生表达多峰解结构、毫秒级拟合、原生 100% 兼容 576 核 CPU 集群。
3. **`Stalagmite-L2-Neural`（CPU PyTorch 条件流匹配 Conditional Flow Matching）**
   - 训练置换等变 DeepSets / 谱系数条件向量场网络 $v_\theta(x_\tau, \tau \mid c_t)$（单线程 CPU PyTorch，`vram=0`，1–2 秒完成 $M \le 120$ 拟合），通过 ODE 积分 + 每步 $\Pi_{\mathcal{R}_{\mathrm{cut}}^{(k)}}$ 显式多面体投影生成高概率可行候选，并在在线阶段对已验证优解做小步长微调/重要性重加权。

---

## 三、验证驱动的双向主循环（`SS-BMP v1.1`）

```text
Algorithm 1 (v1.1): Stalactite–Stalagmite Bidirectional Meta-Pruner (SS-BMP)

Offline Phase (H_trn, H_cal):
  1. Fit coordinate/invariant predictors (q_hat, mu_hat, sigma_hat, b_hat) on H_trn.
  2. Calibrate explicit geometric cut scalar lambda_hat_0 on H_cal:
       - If M_cal >= ceil(1/delta_cut) - 1: exact split-conformal quantile (distribution-free).
       - Else: Empirical-Bayes student-t quantile (small-M parametric fallback).
  3. Fit Stalagmite generator G_theta (L1, L2-Analytic, or L2-Neural) on elite archives in H_trn.

Online Phase (Target instance c_t, Budget B):
  Compute covariate-shift pre-inflation -> lambda_0, explicit polytope/fixed-var domain R_cut^(0).
  Initialize incumbent U_0 = J(x_sq; c_t), annealing weight gamma_0 in [0, 1], manifold M_gen^(0).
  For round k = 0, 1, ..., K_max - 1:
    1. [Explicit Projected Bidirectional Synthesis — ZERO rejection-sampling blowup]
       - Draw gamma_k share from Stalagmite G_theta^(k)(z; c_t) and explicitly PROJECT onto R_cut^(k).
       - Draw (1 - gamma_k) share directly inside explicit box/polytope R_cut^(k) (escape mass).
    2. [Acquisition / Subsolver Step]
       - Track A (Gray-box MILP/continuous): select top candidates or invoke reduced HiGHS subsolve inside R_cut^(k) warm-started by Stalagmite.
       - Track B/C (Sim-opt / Black-box): rank candidate pool via verification-aligned acquisition (CA-TS / KG / UCB).
    3. [Verify via V_t] -> (verified_feasible, objective / CI).
    4. [Dual Update + Safety Relaxations]
       - Update shift statistic T_shift^(k+1) -> update annealing gate gamma_{k+1}.
       - If verified winner beats U_k:
           Update U_{k+1} & exact/no-good cuts in R_cut^(k+1) [钟乳石向下];
           Update Stalagmite center/tangent/weights toward verified winners [石笋向上];
           Check Boundary-Pressure: if winner presses boundary of R_meta(lambda_k), inflate lambda_{k+1} [防错砍外扩].
       - Else (infeasible / verification failed):
           Add no-good / local exclusion cut & repel Stalagmite sampling mass from failure mode.
  Return best verified incumbent x_hat_t (or status quo x_sq).
```

---

## 四、四大核心定理体系（v1.1 严密加固版）

### Theorem 1（双模式有限样本安全剪枝定理：Exact-Optimum 与 Archive-Domination）
设 $\mathcal{H}_{\mathrm{cal}}$ 与目标任务 $c_t$ 可交换且 $M_{\mathrm{cal}} \ge \lceil 1/\delta_{\mathrm{cut}} \rceil - 1$，采用显式上确界几何分数标定 $\hat{\lambda}_0$：
1. **Exact-Optimum Mode（Track A，已知 $\hat{x}_m^{\mathrm{ref}} = x_m^\star$）**：不依赖任何数据分布假设，
   $$
   \mathbb{P}\!\Big(x_t^\star \in \mathcal{R}_{\mathrm{meta}}(\hat{\lambda}_0; c_t)\Big) \ge 1 - \delta_{\mathrm{cut}}.
   $$
2. **Archive-Domination Mode（Track B / C，仅有历史参考解 $\hat{x}_m^{\mathrm{ref}} = \tilde{x}_m$）**：不依赖任何分布假设，
   $$
   \mathbb{P}\!\Big(\exists\, x \in \mathcal{R}_{\mathrm{meta}}(\hat{\lambda}_0; c_t) \cap \mathcal{F}(c_t) : J(x; c_t) \le J(\tilde{x}_t; c_t)\Big) \ge 1 - \delta_{\mathrm{cut}},
   $$
   即剪枝域至少以 $1-\delta_{\mathrm{cut}}$ 概率包含不劣于同款参考求解器的可行解；且当参考解与全局最优满足 $|h(\tilde{x}_m) - h(x_m^\star)| \le \epsilon_{\mathrm{arch}}$ 时，膨胀 $\hat{\lambda}_0 + \epsilon_{\mathrm{arch}}$ 恢复全局最优保留。
3. **分布偏移降解界**：若目标分布存在总变差偏移 $\Delta_{\mathrm{TV}} = \mathrm{TV}(P_{\mathrm{src}}, P_{\mathrm{tgt}})$，上述覆盖下界平滑退化至 $1 - \delta_{\mathrm{cut}} - \Delta_{\mathrm{TV}}$。

### Theorem 2（双轴复杂度分离定理：为什么单腿方法无法同时赢下效率与稳健性）
设 $d$-维目标问题满足：$x_t^\star$ 位于 $r$-维上下文流形 $\mathcal{M}^\star(c_t)$ 的 $\epsilon_m$-邻域内（$r \ll d$），显式几何钟乳石在全空间达到体积压缩比 $\rho_{\mathrm{vol}} \in (0,1)$、在流形内部达到额外条件切片压缩比 $\rho_{\mathrm{cut}\mid\mathrm{gen}} \in (0,1)$。比较覆盖精度 $\varepsilon$ 所需查询复杂度与 OOD 遗憾：
1. **纯无先验搜索**：$\Omega(\varepsilon^{-d})$；
2. **纯钟乳石（无石笋）**：虽安全覆盖率 $\ge 1-\delta_{\mathrm{cut}}$，但若残余多面体仍满维，覆盖数仍为 $\Theta(\rho_{\mathrm{vol}}\,\varepsilon^{-d})$，**仍受环境维数 $d$ 指数拖累**；
3. **纯石笋（无钟乳石、无逃逸）**：同分布理想情形 ($\epsilon_m=0$) 可达 $O(\varepsilon^{-r})$，但① 在紧约束流形内部浪费 $1/\rho_{\mathrm{cut}\mid\mathrm{gen}}$ 倍无效验证调用，② 一旦出现流形失配 $\epsilon_m > \varepsilon$ 或 OOD 偏移，产生**不可消除的 $\Omega(1)$ 次优遗憾或验证失败**；
4. **双向 `SS-BMP`（投影交集 $\Pi_{\mathcal{R}_{\mathrm{cut}}}(\mathcal{M}_{\mathrm{gen}})$ + 自适应逃逸）**：
   - *同分布对齐区*：有效查询复杂度降为 $\widetilde{O}\!\big(\rho_{\mathrm{cut}\mid\mathrm{gen}}\cdot \varepsilon^{-r}\big)$（**同时享受石笋的 $d \to r$ 指数降维与钟乳石的流形内二次切片加速**）；
   - *失配 / OOD 区*：逃逸通道与边界压力外扩保证不锁死在错误流形内，维持渐近一致覆盖。

### Theorem 3（分层安全与验证兼容性定理）
1. **灰箱精确在线割（Track A）**：第 1 层共形割（错砍率 $\le \delta_{\mathrm{cut}}$）与第 3 层确定性 incumbent / no-good 割（$\delta_{\mathrm{online}} = 0$）组合后，联合错砍概率严格不超过 $\delta_{\mathrm{cut}}$，绝不额外引入 RKHS 假设；
2. **随机认证兼容（Track B，Regime S）**：终端采用 Paper 1 的独立有限样本二项检验 + 序贯早停时，无论搜索过程经过多少轮钟乳石收缩/外扩与石笋在线漂移，终端部署的 FWER 严格无分布满足 $\le \delta$；
3. **黑箱软优先级收敛（Track C）**：在目标端保留正下界逃逸概率 $\sum_k (1-\gamma_k) = \infty$ 且在边界压力触发时允许 $\hat{\lambda}_k \to \lambda_{\max}$ 的条件下，算法渐近几乎必然收敛。

### Theorem 4（双保险抗负迁移退火界 + `L1` vs. `L2` 样本复杂度交叉刻画）
1. **抗负迁移界**：当目标偏移使源域石笋失配 $\Delta_{\mathrm{man}} > \tau_{\mathrm{crit}}$ 时，在线偏移检测门在 $O(\log(1/\delta)/\mathrm{KL}_{\mathrm{shift}})$ 轮内触发退火（$\gamma_k \downarrow 0$）并联动边界压力外扩 $\hat{\lambda}_k$，将总负迁移代价锁定在有界检测开销内；
2. **`L1` vs. `L2` 切换相变（理论解释实证交叉）**：当源任务映射属于低自由度参数族（有效参数数 $p_{\mathrm{L1}}$）时，`L1` 估计误差以 $O(\sqrt{p_{\mathrm{L1}}/M_{\mathrm{src}}})$ 收敛并在小 $M$ 占优；当真实解分布呈多峰/强非线性使 `L1` 存在非零逼近偏差 $b_{\mathrm{L1}} > 0$ 时，`L2` 以较慢的非参数/生成速率逼近零偏差，二者在临界档案规模 $M^\star \asymp b_{\mathrm{L1}}^{-2}$ 处发生必然交叉。
