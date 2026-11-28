# 02. 问题形式化、双向算子设计与理论蓝图（v1.2.2）

> **v1.2.2 精确修订（吸收 GPT-6 Pro 源码复核与上界支配定理升级）**：
> - 延续 v1.2.1 P0-1..P0-7 无碰撞符号、四类分账风险与适用性边界；新增精确相对质量内子集 $K_r(C) = \{x \in \mathcal{F}(C) : J(x; C) \le (1+r) L(C)\}$、上界支配定理（仅需理想集合分数 $S_i^\star$ 可交换，允许 Pool-only / Short-MIP / 自适应分位数预算分配）、精确字节见证缓存与溯源绑定硬排除割。
> 1. **无碰撞符号体系（P0-2）**：全局拆分为近优容差 $\varepsilon_{\mathrm{opt}}$（`epsilon_opt`）、好解质量保留比例 $\kappa$（`good_mass_retention`）与独立基线预算占比 $\eta_B$（`baseline_budget_share`），杜绝与 Paper 1 Mallows $\eta$ 冲突；
> 2. **集合分数数值见证契约（P0-1）**：明确 $K_i(\varepsilon_{\mathrm{opt}}) = \{x \in F_i : J_i(x) \le L_i + \varepsilon_{\mathrm{opt}}\} \subseteq X_{\varepsilon_{\mathrm{opt}}}(C_i)$ 是真近优集合的**内子集**，采用经核验的可行见证上界 $\overline{S}_i = S(C_i, x_i)$ 保守校准（严禁用分数子问题的求解器下界，无见证记 `unknown` / $+\infty$）；
> 3. **联合混合分数阈值映射（P0-2）**：明确 $q_b = a_b \hat{q},\; q_c = a_c \hat{q}$、尺度下限、单类变量约定与 $\hat{q}=+\infty$ 回退；
> 4. **全成本互补与拒绝采样双条件（P0-3 / P0-4）**：修正为一般序贯平均验证成本式 $\frac{\mathbb{E} T_{\mathrm{cond}}}{\mathbb{E} T_{\mathrm{gen}}} = \frac{\rho(c_R + \overline{c}_{V\mid R})}{\kappa(c_G + \overline{c}_V)}$；补正拒绝采样严格加速双条件 $\kappa > \rho$ 且 $\frac{c_V}{c_G} > \frac{1-\kappa}{\kappa-\rho}$；严格区分 $Q(x\mid C)$（`base_generator`）与 $Q(x\mid C, x\in R)$（`exact_conditional_rejection`）；
> 5. **错误认证事件 $E_{\mathrm{FC}}$ 与共享风险预算（P0-5 / P0-6）**：明确 $\Pr(E_{\mathrm{FC}}) \le \delta_{\mathrm{verify}}$、四态部署结果、学习与 $B_0$ 基线分支共享 $\sum_{b,j}\delta_{b,j} \le \delta_{\mathrm{verify}}$，并将 $B_0$ 路径保护严格限定在确定性准确目标与同协议口径；
> 6. **适用性边界与理论定位（P0-7）**：补齐离散模式固定前提、零测度流形可达性声明、repair 单位区分与 $p_R \in \{0,1\}$ 边界；诚实定位 Theorem 1′–4′ 为**基础正确性契约**，OR 级理论深度需在 Phase 1–2 结合具体运筹结构与耦合更新策略进一步建立。

---

## 一、统一数学对象、四类风险与数据契约

考虑参数化实例族 $C \sim P$，每个实例对应决策空间 $\mathcal{X}(C) \subset \{0,1\}^{d_b(C)} \times \mathbb{R}^{d_c(C)}$（**二元维数 $d_b$ 与连续维数 $d_c$ 始终分开记录**）、目标函数 $J(x; C)$、真实可行域 $\mathcal{F}(C)$ 及最优值 $v^\star(C) = \inf_{x \in \mathcal{F}(C)} J(x; C)$。明确区分**生成前可用上下文编码 $\phi(C)$** 与**给定策略的公开运营摘要 $\psi_C(x)$**（不混为一谈）。

定义实例 $C$ 的 **$\varepsilon_{\mathrm{opt}}$-近优解集合**：
$$
X_{\varepsilon_{\mathrm{opt}}}(C) \coloneqq \big\{x \in \mathcal{F}(C) : J(x; C) \le v^\star(C) + \varepsilon_{\mathrm{opt}}\big\}.
$$
当无法核验真最优值时（Track B / C），固定一个在源任务与目标任务上完全一致的参考求解器、预算、随机化、可行性处理与回退规则 $A_{\mathrm{ref}}$，记其输出为
$$
\widetilde{X}(C) \coloneqq A_{\mathrm{ref}}(C; U_{\mathrm{ref}}, B_{\mathrm{ref}}).
$$
（严禁删掉源域中未找到好解的任务后仍宣称对原任务总体有效；同一任务的多个精英解不得充当多个独立校准任务。）

### 严格分账的四类风险参数
- $\delta_{\mathrm{cut}}$：任务级参考解或 $\varepsilon_{\mathrm{opt}}$-近优集合**未被局部化区域保留**的边际概率上界；
- $\beta_{\mathrm{cal}}$：若启用 PAC/RCPS 版本，校准档案抽样产生条件误砍率超过 $\delta_{\mathrm{cut}}$ 规则的置信失败概率；
- $\delta_{\mathrm{verify}}$：错误认证事件 $E_{\mathrm{FC}} = \{\text{某个被声明为认证通过的候选实际不满足机会约束}\}$ 的概率上界（与剪枝保留风险严格分账）；
- $\delta_{\mathrm{online}}$ / $\delta_{\mathrm{ref}}$：若使用统计在线硬排除或仅经统计认证的参考解，分别单列对应错误账本。

### 冻结训练与校准纪律
预测模型、残差尺度、谱基、模式数、潜空间秩、$a_b, a_c$ 及分数形式**必须在接触校准集 $\mathcal{H}_{\mathrm{cal}}$ 前完全冻结**；超参数与几何结构选择仅在训练内层或独立开发集完成，严禁用同一校准集比较多种几何后挑最窄者并沿用单规则保证。

---

## 二、Theorem 1′：参考解或 $\varepsilon_{\mathrm{opt}}$-近优集合的任务级保留

### 2.1 主定理（分裂共形边际保留：点标签模式 & 集合见证模式）

条件于独立训练集 $\mathcal{H}_{\mathrm{trn}}$，固定可测非一致性分数 $S(C, x)$ 与嵌套区域 $R_\lambda(C) = \{x \in \mathcal{X}(C) : S(C, x) \le \lambda\}$。对全部校准任务与目标任务采用同一校准对象：
- **点标签模式**：$Y(C)$ 为固定可测规则选出的规范最优解、数值 $\varepsilon_{\mathrm{opt}}$-最优解或冻结参考求解器输出 $\widetilde{X}(C)$，令 $S_i = S(C_i, Y_i)$；
- **集合模式（P0-1 数值见证契约 & §3.2 上界支配定理——对抗多重/对称最优）**：对冻结可测评分函数 $S(C, x)$ 与目标质量集 $X_{\varepsilon_{\mathrm{opt}}}(C)$（在正成本 Track A 中推荐使用精确相对质量集 $X_r(C) = \{x \in \mathcal{F}(C) : J(x; C) \le (1 + r) v^\star(C)\}$ 及其内子集 $K_r(C) = \{x \in \mathcal{F}(C) : J(x; C) \le (1 + r) L(C)\} \subseteq X_r(C)$，原 incumbent 保底条件为 $U_i \le (1+r)L_i$；或在接触校准集前冻结公开尺度 $a(C)$ 定义 $\varepsilon(C) = r a(C)$），在紧致首阶段域、闭近优集与适当连续性下确保理想集合最小分数可测且最小值可达：
  $$
  S_i^\star \coloneqq \min_{x \in X_{\varepsilon_{\mathrm{opt}}}(C_i)} S(C_i, x).
  $$
  在 Track A 等带**同任务、同场景哈希绑定**的有效全域上下界 $L_i \le v_i^\star \le U_i$ 的情形，定义可核验内子集 $K_i(\varepsilon_{\mathrm{opt}}) = \{x \in \mathcal{F}(C_i) : J(x; C_i) \le L_i + \varepsilon_{\mathrm{opt}}\} \subseteq X_{\varepsilon_{\mathrm{opt}}}(C_i)$（或相对质量内子集 $K_r(C_i)$）。离线见证校准严格执行：
  1. 任何经独立核验可行且严格满足当前任务质量界（零未声明正容差）的见证 $x_i \in K_i$（无论来自原求解 incumbent 池筛选 $\overline{S}_i^{P}$、固定短时限分数 MIP $\overline{S}_i^{\mathrm{short}}$ 或二者取最小 $\overline{S}_i^{H} = \min\{\overline{S}_i^{P}, \overline{S}_i^{\mathrm{short}}\}$）均构成合法保守上界 $\overline{S}_i = S(C_i, x_i) \ge S_i^\star$（注意区分：真理想最小分数 $S_i^\star$ 不依赖任意最优代表点选择，而具体见证上界 $\overline{S}_i$ 可随找到哪个见证而变化）；
  2. **严禁**使用分数最小化子问题的求解器对偶下界、受限域下界或错配实例/场景哈希的下界；
  3. 若未找到合法见证，记为 `unknown` 并保守置 $\overline{S}_i = +\infty$（严禁删除该校准任务或填 0）。

**定理 1′（边际任务级保留 — 上界支配弱化假设版）**：条件于独立训练集 $\mathcal{H}_{\mathrm{trn}}$，冻结可测评分函数 $S(C, x)$、质量集 $X_{\varepsilon_{\mathrm{opt}}}(C)$ 及嵌套区域 $R_\lambda(C) = \{x \in \mathcal{X}(C) : S(C, x) \le \lambda\}$。假设**理想分数** $S_1^\star, \dots, S_n^\star, S_{n+1}^\star$ 可测、可达且条件于 $\mathcal{H}_{\mathrm{trn}}$ 可交换（$n = M_{\mathrm{cal}}$）。对固定的 $n$ 个校准任务，任意计算程序只要逐项返回合法上界 $\overline{S}_i \ge S_i^\star$（允许 $+\infty$、允许不同校准任务使用不同见证求解预算、甚至允许查看全部校准上界后把精修预算集中投向控制第 $k$ 阶次序统计量的任务——**代理上界 $\overline{S}_i$ 之间不必彼此可交换，目标任务亦无须运行同款见证 MIP**）。令 $k = \lceil (n+1)(1-\delta_{\mathrm{cut}}) \rceil$，定义 $\hat{q} = \overline{S}_{(k)}$（若 $k \le n$）或 $+\infty$（若 $k = n+1$）。由次序统计量逐坐标单调性 $\hat{q} = \overline{S}_{(k)} \ge S_{(k)}^\star = q^\star \implies R_{\hat{q}}(C) \supseteq R_{q^\star}(C)$，立即得到：
- 集合模式满足 $\Pr_{\mathcal{H}_{\mathrm{cal}}, C_{n+1}}\{X_{\varepsilon_{\mathrm{opt}}}(C_{n+1}) \cap R_{\hat{q}}(C_{n+1}) \ne \varnothing\} \ge 1 - \delta_{\mathrm{cut}}$（PAC 容忍区间在理想分数条件 i.i.d. 下亦由同款逐路径包含直接继承，但小 $M$ EB 仍须标 `model_based`）；
- 若采用点标签模式，仍要求点标签规则 $(C_i, Y_i)$ 满足常规可交换性，满足 $\Pr_{\mathcal{H}_{\mathrm{cal}}, (C_{n+1}, Y_{n+1})}\{Y_{n+1} \in R_{\hat{q}}(C_{n+1})\} \ge 1 - \delta_{\mathrm{cut}}$。

> **口径澄清**：上述概率对**校准档案与目标任务联合取平均**，并非固定一次校准集后的条件风险保证，也不是逐上下文/逐维数的条件覆盖。

### 2.2 独立单列的 PAC / RCPS 容忍区间版本
在条件 i.i.d. 假设下，若要求给定校准集后以置信度 $\ge 1-\beta_{\mathrm{cal}}$ 控制未来误砍率 $\le \delta_{\mathrm{cut}}$：
$$
\Pr_{\mathcal{H}_{\mathrm{cal}}}\!\Big[\Pr_{(C,Y)}\{Y \notin R_{\hat{q}}(C) \mid \mathcal{H}_{\mathrm{cal}}\} \le \delta_{\mathrm{cut}}\Big] \ge 1 - \beta_{\mathrm{cal}},
$$
须选取满足 $\Pr\{\mathrm{Bin}(n, 1-\delta_{\mathrm{cut}}) \ge k\} \le \beta_{\mathrm{cal}}$ 的最小次序统计量 $k$（无有限 $k$ 时回退全域）。对连续分数采用最大值规则且 $\delta_{\mathrm{cut}} = \beta_{\mathrm{cal}} = 0.05$ 时，需 $n \ge \lceil \log 0.05 / \log 0.95 \rceil = 59$（而 $n=19$ 用最大值虽有 $95\%$ 边际覆盖，但其单次校准条件误砍率超过 $5\%$ 的概率高达 $0.95^{19} \approx 37.7\%$）。因此，在 $M_{\mathrm{src}} = 120$（$M_{\mathrm{cal}} = 60$）格中可同时审计 95% 边际版与 95%–95% PAC 版。

### 2.3 混合联合分数、精确阈值映射、二元固定与多峰模式并集（P0-2）
1. **联合混合分数与精确阈值映射（避免 5%+5%=10% 膨胀）**：
   - 定义原始二元分数 $s_{\mathrm{bin}}(C, x) = \max_{j \in \mathcal{I}_{\mathrm{bin}}} |x_j - \hat{q}_j(C)| \in [0, 1]$，原始连续分数 $s_{\mathrm{cont}}(C, x) = \max_{\ell \in \mathcal{I}_{\mathrm{cont}}} |x_\ell - \hat{\mu}_\ell(C)| / \max(\hat{\sigma}_\ell(C), \sigma_{\min})$（尺度下限 $\sigma_{\min} > 0$ 在训练集冻结）；
   - 在训练集冻结正尺度 $a_b \ge a_{\min} > 0,\; a_c \ge a_{\min} > 0$，定义单一联合分数：
     $$
     S(C, x) = \max\!\Big\{\frac{s_{\mathrm{bin}}(C, x)}{a_b},\; \frac{s_{\mathrm{cont}}(C, x)}{a_c}\Big\}
     $$
     （若 $d_b = 0$ 则仅取 $s_{\mathrm{cont}}/a_c$；若 $d_c = 0$ 则仅取 $s_{\mathrm{bin}}/a_b$）。
   - 由单次校准分位数 $\hat{q}$ 唯一映射到两类变量阈值：
     $$
     q_b = a_b \hat{q}, \qquad q_c = a_c \hat{q}
     $$
     （当 $\hat{q} = +\infty$ 时，$q_b = q_c = +\infty$，退回全域 $\mathcal{X}(C)$；严禁对两类变量分别做 5% 校准）。
2. **二元变量固定（集合定义）**：
   $$
   B_j(C) \coloneqq \big\{b \in \{0, 1\} : |b - \hat{q}_j(C)| \le q_b\big\}.
   $$
   当 $q_b \ge 1/2$：$\hat{q}_j < 1 - q_b$ 仅保留 $\{0\}$，$\hat{q}_j > q_b$ 仅保留 $\{1\}$，$1 - q_b \le \hat{q}_j \le q_b$ 保留 $\{0,1\}$；当 $q_b < 1/2$ 时可能出现 $B_j(C) = \varnothing$，代码必须显式检测空集并按预注册规则放宽/回退；$q_b \ge 1$ 完全放行。
3. **连续几何与多峰并集对照**：默认采用轴对齐上确界盒或显式线性多面体（注意：涉及谱能量平方和属二次约束而非线性约束）；多峰模式并集采用**同一模式 $m$ 下的联合分数** $S(C, x) = \min_{m \le K} S_m(C, x)$（模式数与参数在训练集冻结），求解、采样与修复成本全部计费。

### 2.4 档案参考解与分布偏移边界
- **档案支配仅是存在性结论**：$\widetilde{X}_t \in R$ 仅说明区域内存在不劣于同款参考求解器的点（若参考解本身仅统计认证，还需扣除 $\delta_{\mathrm{ref}}$），不推出本算法一定找到或超过参考求解器。若要从 $\widetilde{X}$ 推回真最优 $x^\star$，必须显式假设目标分布下以概率 $\ge 1 - \delta_{\mathrm{arch}}$ 满足分数关系 $S(C, x^\star) \le S(C, \widetilde{X}) + e$，膨胀至 $\hat{q} + e$ 得 $1 - \delta_{\mathrm{cut}} - \delta_{\mathrm{arch}}$ 保留。
- **分布偏移与 CrossDim**：总变差退化界 $1 - \delta_{\mathrm{cut}} - \Delta_{\mathrm{TV}}$ 作用于联合任务分布，仅作理论敏感度参考，不可直接由 Mahalanobis 距离换算证书。小尺寸校准、大尺寸测试（CrossDim）时支持集可能不相交（$\Delta_{\mathrm{TV}}=1$），必须诚实标为**外推实验**而非同分布共形保证。

---

## 三、Theorem 2′：逼近上界、好解质量保留与验证成本互补

### 3.1 潜空间覆盖逼近上界（显式正则、固定离散模式与 repair 单位区分，P0-7）
**在固定离散构型 $x_{\mathrm{bin}}$（或显式分支）下**（离散 rounding 一般不满足全局 Lipschitz，不能忽略离散模式数）：设连续解码器 $G: Z \subset \mathbb{R}^r \to \mathcal{X}_{\mathrm{cont}}$ 为 $L_G$-Lipschitz（$Z$ 紧致），目标 $J$ 为 $L_J$-Lipschitz，存在 $z^\star \in Z$ 使 $\|G(z^\star) - x^\star\| \le \epsilon_m$。若在 $Z$ 的 $h$-网上所得候选经保可行 repair 后的误差以**距离界 $\varepsilon_{\mathrm{rep}}^{\mathrm{dist}}$** 或 **目标增量界 $\varepsilon_{\mathrm{rep}}^{\mathrm{obj}}$** 给出，则最佳网格点满足：
$$
J(\hat{x}) - v^\star \le L_J(\epsilon_m + L_G h + \varepsilon_{\mathrm{rep}}^{\mathrm{dist}})
\quad\text{（或直接 } L_J(\epsilon_m + L_G h) + \varepsilon_{\mathrm{rep}}^{\mathrm{obj}} \text{）},
$$
且若可计算缩减潜域 $Z_R \subset Z$ 保留该近优见证，网格数由 $N(Z, h)$ 降为 $N(Z_R, h)$。**严禁仅由体积比断言 $N(Z_R, h) = \rho N(Z, h)$**，也**严禁将特定 Lipschitz 黑箱最坏情况 $\Omega(\varepsilon^{-d})$ 泛化为所有 MILP 或带档案强基线的下界**。

### 3.2 核心互补命题：好解质量保留 $\kappa$ 与期望在线成本比（P0-3）
**研究对象**：固定目标实例、**冻结模型与冻结区域下，独立重复尝试到首次成功的期望在线成本**（非路径恒等式，也不自动涵盖任意自适应闭环总成本；离线档案、训练、校准与见证成本另加）。

令 $A_\varepsilon$ 为目标好解事件（Regime D 下为“可行且 $\varepsilon$-近优”；Regime S 随机验证下将 $Q$ 扩为候选与独立验证随机性的联合律，并将 $A_\varepsilon$ 定义为“真实可行近优且本次认证通过”）。在 Track B/C 中真实近优事件通常在线不可观测，必须区分**审计层命中时间**与**算法可识别停止条件**。设基础生成分布为 $Q = Q(\cdot \mid C)$，定义：
$$
p \coloneqq Q(A_\varepsilon) > 0, \qquad
\rho \coloneqq Q(R) > 0, \qquad
\kappa \coloneqq \frac{Q(A_\varepsilon \cap R)}{Q(A_\varepsilon)} \in [0, 1].
$$
**命题 2′（条件采样命中与一般期望在线成本比）**：若算法能够从条件分布 $Q(\cdot \mid C, x \in R)$ 独立采样且 $\kappa > 0$，则单次命中率变为 $p_R = \frac{\kappa}{\rho} p$，首次命中的期望验证尝试数由 $1/p$ 变为 $\frac{\rho}{\kappa p}$。在置信失败 $\le \beta$ 下所需独立尝试数为：
$$
N_{\mathrm{hit}}(p_R, \beta) =
\begin{cases}
1, & p_R = 1, \\
\big\lceil \log \beta / \log(1 - p_R) \big\rceil, & p_R \in (0, 1), \\
+\infty, & p_R = 0.
\end{cases}
$$
计及序贯早停等导致候选分布改变后的平均单次验证成本变化（无区域限制为 $\overline{c}_V$，条件区域内为 $\overline{c}_{V\mid R}$），一般期望在线成本比为：
$$
\frac{\mathbb{E} T_{\mathrm{cond}}}{\mathbb{E} T_{\mathrm{gen}}}
= \frac{\rho\,(c_R + \overline{c}_{V\mid R})}{\kappa\,(c_G + \overline{c}_V)}.
$$

> **精确 OR 机制洞见（修正 P0-3）**：
> 1. 仅保留单个零测度最优点不代表 $\kappa = 1$；若过强剪枝导致 $\kappa < \rho$，反而降低命中率；
> 2. **拒绝采样双必要充分条件**：在相同验证成本 $\overline{c}_{V\mid R} = \overline{c}_V = c_V$ 且忽略额外判别开销的理想拒绝采样下（$c_R = c_G/\rho$），$\frac{\mathbb{E} T_{\mathrm{cond}}}{\mathbb{E} T_{\mathrm{gen}}} = \frac{c_G + \rho c_V}{\kappa(c_G + c_V)} < 1$ 当且仅当同时满足：
>    $$
>    \kappa > \rho \qquad \text{且} \qquad \frac{c_V}{c_G} > \frac{1 - \kappa}{\kappa - \rho}.
>    $$
>    **反之若 $\kappa < \rho$，拒绝筛选连验证尝试数都会增加，验证越贵绝对亏损越大！**
> 3. **待检验研究目标**：检验并分析联合更新在何种条件下提高单位预算成功概率、抬升 $\kappa/\rho$ 或降低 $\overline{c}_{V\mid R}$，以及该收益是否超过更新与修复成本（不预先承诺“闭环必然持续提高 $\kappa/\rho$”）。

### 3.3 基础条件生成、条件区域采样与投影推前的严格区分（P0-4）
- 直接条件 GMM 采样解决的是**上下文条件生成 $Q(x \mid C)$**（记为 `base_generator`），**不等于**剪枝区域条件采样 $Q(x \mid C, x \in R(C))$（仅精确拒绝等合法条件化才标为 `exact_conditional_rejection`）；
- 一般情形下 $\Pi_R(\mathcal{M}) \ne \mathcal{M} \cap R$ 且 $(\Pi_R)_\# Q \ne Q(\cdot \mid R)$（投影会把质量堆积到边界）。对闭凸域 $R$，欧氏投影保留的是 **1-Lipschitz 逼近稳定性**：只要 $x^\star \in R$，有 $\|\Pi_R(x) - x^\star\| \le \|x - x^\star\|$（对混合整数或非凸并集不自动成立）。任何经过 rounding、projection 或 repair 的样本必须诚实标注实际 `SamplingSemantics`，严禁仅凭模型名含 “conditional” 就硬套 $\kappa/\rho$ 公式。

---

## 四、Theorem 3′：分层证书、四态验证与终端部署协议（P0-5）

### 4.1 单调外扩不消耗额外 $\delta_{\mathrm{cut}}$，在线硬割必须带确定性有效证书
- 冻结初始元区域 $R_{\mathrm{meta}}^{(0)}$ 后，任意依赖历史反馈的**单调外扩** $R_{\mathrm{meta}}^{(k)} \supseteq R_{\mathrm{meta}}^{(0)}$ 均自动保持初始边际保留率 $\ge 1 - \delta_{\mathrm{cut}}$（若在线重拟合中心/尺度使新区域不再包含 $R_{\mathrm{meta}}^{(0)}$，则不再适用该保证）。
- **在线硬割边界**：确定性可行 incumbent $U_k$ 可合法作为目标上界（须将已保存 incumbent 纳入最优保留并集）；对混合变量 $(x_{\mathrm{bin}}, x_{\mathrm{cont}})$，`scope == "full_point"` 的单点不可行不得排除整个 $x_{\mathrm{bin}}$ 构型，除非证明该 $x_{\mathrm{bin}}$ 下所有连续补全均不可行（`scope == "binary_configuration"` 或 `"region"`）。

### 4.2 认证内缩默认软排序 + 强制四态验证契约
- 针对边界最优反例 `boundary_optimum`（$J(x)=-x,\; p(x)=x,\; x^\star = \alpha$），**默认将有限样本认证通过率/裕度仅用于软采集排序**，保留原问题 $p(x) \le \alpha$ 口径；若显式考察硬内缩则单列保守性代价 $v_K^\star - v^\star$。
- 验证器必须返回四态状态及作用范围：`VERIFIED_FEASIBLE`、`PROVEN_INFEASIBLE`、`NOT_CERTIFIED`、`NUMERICAL_FAILURE`（外加 `scope ∈ {full_point, binary_configuration, region}`）。**`NOT_CERTIFIED` 永远不得授权硬排除割**。

### 4.3 错误认证事件 $E_{\mathrm{FC}}$、四态部署与两分支共享风险预算
严谨的基本控制事件为：
$$
E_{\mathrm{FC}} \coloneqq \big\{\text{某个被声明为认证通过的候选实际不满足机会约束}\big\}, \qquad \Pr(E_{\mathrm{FC}}) \le \delta_{\mathrm{verify}}.
$$
仅当系统最终只部署认证候选或已知安全方案时，该界才覆盖不安全部署事件；若无已知安全锚点（如 Paper 1 Traffic 场景中全部 legacy anchors 均不合规），必须显式区分四种部署结果：`DEPLOY_CERTIFIED`、`DEPLOY_KNOWN_SAFE`、`ABSTAIN` 与 `DEPLOY_UNCERTIFIED_OVERRIDE`。

在 Regime S 中，**学习分支与 $B_0$ 基线分支绝不能各自消耗完整 $\delta_{\mathrm{verify}}$ 再择优**，必须共同满足预分配错误份额：
$$
\sum_{b \in \{\mathrm{learn}, \mathrm{base}\}} \sum_{j} \delta_{b, j} \le \delta_{\mathrm{verify}}
$$
（或采用单一冻结终验 / 全程有效 e-process；但采用单一冻结终验时不自动保留“总能输出基线已认证解”的路径保护，不得混用两套论证）。

---

## 五、Theorem 4′：对抗隐藏外谷的全域访问、确定性基线保护与 OR 理论定位（P0-6 / P0-7）

### 5.1 渐近一致性：真正全域探索核与零测度可行集声明
仅靠 $R_{\mathrm{meta}}$ 内部逃逸 + 边界压力门无法发现与源域同上下文、位于 $R_{\mathrm{meta}}$ 外部的隐藏深谷（`hidden_external_valley`）。在确定性准确评估下，渐近一致性要求**实际进入评估的候选分布**满足：
$$
Q_k(A \mid \mathcal{F}_{k-1}) \ge e_k \nu(A), \qquad \sum_{k=1}^{\infty} e_k = \infty \text{ a.s.},
$$
且前提是 **$\nu(A_\varepsilon) > 0$**。对零测度等式可行流形（`thin_or_fragmented_feasible_set`），环境盒内均匀采样可能有 $\nu(A_\varepsilon) = 0$，此时必须使用具备可行支撑的核、有效可行 repair，或在接口与诊断报告中明确标记**一致性前提不适用（`assumption_not_applicable`）**。

### 5.2 有限预算确定性路径保护（严格限定协议与噪声边界，P0-6）
为完全独立的 `Target-Only` 分支保留预算 $B_0 = \lfloor \eta_B B \rfloor$（保持独立状态、原域访问权与相同评估流），最终从学习分支与基线分支的有效解中择优。**在确定性准确目标、有效候选持久保留且两分支执行完全一致协议与风险份额 $\delta_0$ 的前提下**，路径上严格成立：
$$
J\!\big(x_{\mathrm{output}}(B)\big) \le J\!\big(x_{\mathrm{baseline}}(B_0; \delta_0)\big).
$$
- **严禁将上述确定性不等式无条件搬到带噪目标的 Track B**：带噪目标下按样本均值择优不保证真实 $J$ 的路径不等式（若要扩展到带噪情形，须另行引入同时有效目标置信区间与额外目标比较风险预算）；
- 若基线分支只获得风险份额 $\delta_0 < \delta_{\mathrm{verify}}$，比较基准也必须是同 $\delta_0$ 协议下的基线，不得与独享总 $\delta_{\mathrm{verify}}$ 的基线混比。

### 5.3 `L1` vs. `L2` 假说与 OR 原创理论建设路径
- **L1 vs. L2 交叉降格为可证伪实验假设**：在 $M_{\mathrm{src}} \in \{8, 20, 50, 120\}$ 上由真实相图裁决；
- **诚实 OR 理论定位**：Theorem 1′–4′ 确立了框架的数学合法性与失败边界，但其本身属于基础共形/条件概率/择优命题，不足以单独撑起 *Operations Research* 顶刊方法论原创理论主体。进入 Phase 1–2 后，须结合 Track A 两阶段随机 MILP 结构或实际胜出的耦合更新机制，沉淀至少一条非平凡的 OR 原创贡献主线（例如结构化集合保留与计算复杂性性质、有界收益/恢复率的耦合更新策略，或困难运筹族上强且可归因的端到端计算突破）。
