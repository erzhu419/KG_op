# Bidirectional Meta-Pruner v1.2：定理、接口与 Phase 0–1 修正补丁

日期：2026-11-28  
性质：针对六份 v1.1 启动计划的建议替换文本与验收规格；不是已经完成的证明、实验或代码复验。  
保留的既定策略：Track S/A/B/C 全部进入诊断；L1/L2-Analytic/L2-Neural 同台；M_src ∈ {8,20,50,120}；阶段 II 按独立确认结果收束；目标仍为 Operations Research。

## 0. 总裁决与主张边界

v1.1 不通过实施冻结。可以继续修订后的 Phase 0；在本补丁中的数学对象、接口语义、比较契约及统计口径冻结之前，不宜按旧规格启动正式全矩阵验收。

论文的中心问题建议改为：

> 对跨实例参数化优化，在同一解质量与风险标准下，历史解诱导的统计局部化区域与条件候选分布何时提供互补信息，降低找到并认证高质量解的总成本；当互补消失或任务偏移时，能够提供什么可量化的恢复与预算保护？

下列语句应全部删除或降格为待检验假设：

- 通用且无条件的 d→r 查询复杂度分离；
- 投影交集等同于条件分布采样；
- 显式多面体自然支持精确均匀采样与毫秒级投影；
- 双触发 OOD 检测彻底防止错砍；
- L2 在 M*≈b_L1^(-2) 必然胜过 L1；
- SciPy milp 原生支持生成解的 MIP warm-start；
- 在未实际 profiling 前承诺 1–2 秒训练或 1–50 毫秒验证；
- 把 split conformal、CRC 与 PAC/RCPS 视为同一种保证。

严格区分四个事件：

1. 保留：搜索区域包含一个指定参考解或至少一个近优解；
2. 找到：有限预算算法实际找到这样的解；
3. 认证：部署解以规定错误概率满足约束；
4. 恢复：错误先验下仍有全域访问权或基线预算保护。

任何一个事件的保证都不能替代另外三个。

## 1. 统一数学对象与数据契约

令实例为 C，目标为 J(x;C)，真实可行域为 F(C)，最优值为 v*(C)。二元维数 d_b 与连续维数 d_c 分开记录。固定精度下的离散覆盖与连续覆盖不能统一写成 ε^(-(d_b+d_c))。

定义 η-近优集合：

\[
X_\eta(C)=\{x\in F(C):J(x;C)\le v^*(C)+\eta\}.
\]

当不存在可核验最优值时，定义同款参考求解器 A_ref 的输出：

\[
\widetilde X=A_{\rm ref}(C;U_{\rm ref},B_{\rm ref}).
\]

参考求解器、预算、随机化、可行性处理和失败回退必须在源任务与目标任务完全一致。不能删除没有找到好解的源任务后仍宣称对原任务总体有效。多精英记录不能增加共形校准的独立任务数。

### 1.1 三种风险参数

- δ_cut：任务级近优/参考解未保留的边际概率。
- β_cal：如使用 PAC/RCPS 版本，校准集产生高风险规则的概率。
- δ_verify：最终错误认证或错误部署的概率。
- 若使用统计硬排除，再单列 δ_online；参考解仅统计认证时还应说明 δ_ref。

这些参数的对象不同，不能全部以同一个“安全 δ”替代。

### 1.2 训练、校准与模型选择

训练模型、残差尺度、谱基、模式数、潜空间秩及分数形式在校准前冻结。模型选择在训练内层或独立开发集完成。源实例按任务或真正独立的生成簇分割；同一实例的多解、同一轨迹中的多步均不能跨 train/cal/test。

若多个候选几何规则使用同一校准集之后再挑最窄者，标准单规则保证不自动保留。应预先固定选择规则、对完整选择过程校准，或使用独立再校准集。

## 2. Theorem 1′：参考解或近优集合的边际保留

### 2.1 可直接采用的定理草稿

条件于独立训练集，固定一个可测分数 S(C,x) 及嵌套区域

\[
R_\lambda(C)=\{x\in X(C):S(C,x)\le\lambda\}.
\]

选择以下一种校准对象，并对所有源任务与目标任务使用相同定义：

- 点标签模式：Y(C) 是固定可测规则选择的最优解、数值 η-最优解，或固定参考求解器输出；令 S_i=S(C_i,Y_i)。
- 集合模式：令 S_i=min_{x∈X_η(C_i)}S(C_i,x)。要求集合非空紧致且分数下半连续，或用其他条件保证极小值达到且随机变量可测。

假设校准对象与新目标对象条件于训练集可交换。令 n=M_cal，

\[
k=\lceil(n+1)(1-\delta_{\rm cut})\rceil,\qquad
\widehat q=
\begin{cases}
S_{(k)},&k\le n,\\
+\infty,&k=n+1.
\end{cases}
\]

则点标签模式有

\[
\Pr\{Y_{n+1}\in R_{\widehat q}(C_{n+1})\}
\ge1-\delta_{\rm cut},
\]

集合模式有

\[
\Pr\{X_\eta(C_{n+1})\cap R_{\widehat q}(C_{n+1})\ne\varnothing\}
\ge1-\delta_{\rm cut}.
\]

概率对校准档案与目标任务的随机性联合取值；不是固定校准集后的条件风险保证，也不是每个上下文或每种维数的条件覆盖。

证明要点：交换性给分数的保守秩覆盖；集合模式利用极小值达到，将分数事件转成存在一个近优见证的事件。

### 2.2 PAC 版本必须另列

在条件 i.i.d. 假设下，如需

\[
\Pr_{\rm cal}\left[
\Pr_{\rm target}\{Y\notin R_{\widehat q}(C)\mid H_{\rm cal}\}
\le\delta_{\rm cut}
\right]\ge1-\beta_{\rm cal},
\]

应使用有效 RCPS/UCB 过程，或选择容忍区间次序统计量 k，使

\[
\Pr\{\operatorname{Bin}(n,1-\delta_{\rm cut})\ge k\}
\le\beta_{\rm cal}.
\]

没有满足条件的有限 k 时，回退全域。对连续分数，使用校准最大值时，δ_cut=β_cal=.05 需要 n≥59。n=19 的最大值给95%边际覆盖，但其部署条件误砍率超过5%的概率为 .95^19≈37.7%。

此处59是上述非平凡最大值容忍区间规则的样本量，不是说利用确定结构或直接输出全域也必须有59个样本。

### 2.3 混合分数与正确变量固定

先在训练集确定正尺度 a_b,a_c。用一个联合分数：

\[
S(C,x)=\max\{s_{\rm bin}(C,x)/a_b,\ s_{\rm cont}(C,x)/a_c\}.
\]

也可分配 δ_b+δ_c≤δ_cut；不可将两部分分别按5%校准后宣称交集仍为5%。

二元坐标必须直接按集合定义实现：

\[
B_j(C)=\{b\in\{0,1\}:|b-\widehat q_j(C)|\le q_b\}.
\]

当 q_b≥1/2：预测概率小于1−q_b时固定0，大于q_b时固定1，其余保留两值。q_b<1/2时可能出现空集合，必须有显式处理；q_b≥1时完全放行。不得把相同不等式同时写成“自由”和“固定0”。

### 2.4 多重最优与档案质量

多重最优有两个合法方案：

1. 固定规范选解规则，校准一个代表解；容易实现，但可能因对称性非常保守。
2. 校准近优集合最小分数；直接保护“至少一个近优解”。Track A可在已知最优值/数值界基础上，追加目标值约束并最小化分数。此额外求解计入离线成本。

点标签为可行参考解时，保留该点可推出区域中存在不劣于它的可行点；不推出本算法会找到这个点，也不推出超过参考求解器。若参考解仅以概率1−δ_ref可行，支配式存在性保证至少需扣除对应参考错误项。

删除原来的未定义 h-距离加法。合法的阈值膨胀条件应直接是：

\[
S(C,x^*)\le S(C,\widetilde x)+e
\]

在目标分布以至少1−δ_arch概率成立。此时膨胀到 q+e 给出至少1−δ_cut−δ_arch的点保留。目标值误差、低维表示误差和该分数误差不等价，除非另有可识别性、增长条件及分数 Lipschitz 推导。

### 2.5 任务偏移

总变差降解式必须作用于校准参考对象相应的联合任务分布。仅改变新目标分布时，可由 TV 得到边际覆盖下界1−δ_cut−Δ_TV；这通常只是理论比较界，不是可从 Mahalanobis 距离直接计算的证书。

仅在小尺寸训练、校准而只在大尺寸测试时，若尺寸是上下文的一部分，支持集可以不相交、TV=1。CrossDim必须标成外推；若要该尺寸的共形保证，需要同尺度可交换校准或明确可验证的迁移假设。

## 3. Theorem 2′：逼近与候选命中成本，分开陈述

### 3.1 潜空间覆盖上界

假设 G:Z⊂R^r→X 为 L_G-Lipschitz，Z紧致，J为 L_J-Lipschitz；存在 z* 满足 ||G(z*)−x*||≤e_m。对Z的h-net，若相应候选确实可行，或有误差受控且保持可行的repair，则有

\[
J(\widehat x)-v^*\le L_J(e_m+L_Gh)
\]

（repair引入的距离/目标误差应另加）。若可计算缩减潜域Z_R仍保留相应近优见证，可将覆盖数N(Z,h)换成N(Z_R,h)。

不能仅凭体积比写N(Z_R,h)=ρN(Z,h)。需要控制直径、边界、连通分支、薄片、条件数；精度h必须小于相关几何尺度。等式可行集与机会约束边界还需要可达/可认证条件。

环境维数的 Ω(ε^(-d)) 只可作为指定连续 Lipschitz 黑箱类、指定信息模型下的最坏情况基准。不得用于所有 MILP、所有无先验算法，或同样拥有档案且能自行学子空间的强基线。跨实例最优解映射低维也不自动给固定任务的可搜索解域低维。

### 3.2 条件采样的命中率命题

固定任务与冻结模型。确定性验证时令A_ε为可行近优候选事件，Q为生成分布；随机验证时，若计数“成功认证之前的验证尝试”，必须将Q扩展为候选与独立验证随机性的联合律，将A_ε定义为真实可行、近优且本次认证实际通过的事件。仅属于可认证点集合不等于本次认证通过。以下假设η>0：

\[
p=Q(A_\varepsilon)>0,\quad
\rho=Q(R)>0,\quad
\eta=\frac{Q(A_\varepsilon\cap R)}{Q(A_\varepsilon)}.
\]

若实际能够从Q(·|R)独立采样，则

\[
p_R=Q(A_\varepsilon\mid R)=\frac{\eta p}{\rho}.
\]

因此第一次命中的期望验证尝试数由1/p变成ρ/(ηp)。置信失败不超过β所需独立尝试可用

\[
N\ge\frac{\log\beta}{\log(1-p_R)}
\]

的向上取整给出（0<p_R<1）。p_R=1时一次即可；p_R=0时无有限命中保证。若未将认证随机性纳入事件，以上只能解释为候选命中次数。

注意：保留一个最优点不意味着η=1；最优点可以是零Q测度，几乎全部近优质量却被删除。若η<ρ，条件筛选反而降低命中率。

设一次未约束生成成本为c_G，一次条件生成成本为c_R，一次验证成本为c_V；在独立、稳定的成本模型下：

\[
\frac{T_{\rm conditioned}}{T_{\rm generator}}
=\frac{\rho(c_R+c_V)}{\eta(c_G+c_V)}.
\]

这是可以审查的互补条件。若用拒绝生成实现条件化，通常c_R=c_G/ρ，于是条件化只可能节省验证成本，不能宣称消除了生成成本。原始生成、精确条件采样及投影推前分布必须分开。

### 3.3 投影可保留的真实性质

一般有：

\[
\Pi_R(M)\ne M\cap R,\qquad
(\Pi_R)_\#Q\ne Q(\cdot\mid R).
\]

对闭凸R，Euclidean projection 是1-Lipschitz；若x*∈R，

\[
\|\Pi_R(x)-x^*\|\le\|x-x^*\|.
\]

它给出逼近稳定性，不给出ρ倍命中加速。对混合整数或多模式非凸域不自动成立。

如果实现选择投影，应直接估计投影后Q^proj(A_ε)，不要套条件采样公式。投影/repair成本计入c_R或完整总成本。

## 4. Theorem 3′：分层证书及最终认证

### 4.1 元区域与在线硬割

保持冻结初始区域R_0。任意依赖历史的外扩R_meta,k⊇R_0保留初始边际覆盖，不因外扩次数增加而额外花费δ_cut。

在线额外硬割必须保持一个共同近优见证，或保证搜索域与保存incumbent的并集仍有不劣于该见证的可行解。确定可行incumbent提供合法上界；随机未认证候选不能直接当确定上界。严格目标改善cut可能删除所有最优点时，必须把已保存incumbent纳入保证对象。

一个(x_bin,x_cont)不可行，只能排除有证据覆盖的对象；只有证明固定x_bin下所有连续补全均不可行，才能排除整项binary configuration。

### 4.2 认证内缩必须更改位置或评价对象

若原问题为p(x)≤α，不能硬删p(x)>α−m_K后仍承诺保留原最优。

反例：J(x)=−x，p(x)=x，x∈[0,1]。原最优x*=α；任何正内缩m_K都会将它删除。

默认实施：认证成功概率或裕度只用于软排序。若采用硬内缩，则明确优化基准为

\[
v^*_K=\min\{J(x):p(x)\le\alpha-m_K\}
\]

并单列v*_K−v*的保守性代价，或假设有最优解具有足够slack。p未知时，该约束并非天然已知、线性、可直接投影的几何约束。

### 4.3 三态以上验证结果

最小结果类型：

~~~python
VerificationResult(
    decision,  # VERIFIED_FEASIBLE / PROVEN_INFEASIBLE /
               # NOT_CERTIFIED / NUMERICAL_FAILURE
    validity_kind,  # deterministic / finite_sample / model_based
    scope,  # full_point / binary_configuration / region
    objective_interval,
    risk_level,
    sample_count,
    certificate_id,
    cost_ledger,
)
~~~

NOT_CERTIFIED 不授权硬排除。统计排除还必须有相应有效证书及δ_online账本。

### 4.4 终端部署协议

采用以下之一：

1. 先选一个候选；用完全独立、固定K的终端数据检验一次，失败回退已知安全基准。
2. 候选逐个认证，分配可预测δ_j，满足Σδ_j≤δ_verify。
3. 对候选选择与时间同时有效的置信序列/e-process协议。

每次新数据独立并不免除多重比较。N次各按δ测试，总错误机会可达1−(1−δ)^N。

与固定K最终判定完全路径等价的提前停止可以保留；普通固定时点CI反复窥视不可以。最终认证数据不得再反馈到选择器并挑另一个候选，除非纳入上述整体协议。

部署可行性风险与剪枝质量风险分账；可对联合事件使用union bound，但不得把两者都叫FWER。

## 5. Theorem 4′：全域访问与基线预算保护

### 5.1 真正的全域探索

对实际被评估的候选核要求

\[
Q_k(A\mid\mathcal F_{k-1})\ge e_k\nu(A),
\qquad \sum_k e_k=\infty,
\]

其中ν能访问原搜索域中每个相关近优集合；这些集合对ν有正质量。e_k须为可预测的[0,1]权重且其和几乎处处发散；采用确定性探索日程是最直接实现。不是候选池里放入全域样本后又让采集函数全部过滤。

再加目标连续性、准确目标评估、确定性正确可行性检查及保留历史最佳等条件，可得相应最优值的几乎必然一致性。等式约束需要域内采样或有效repair。随机认证有固定非零总体错误预算时，不自动得到无条件几乎必然一致性；应在联合认证正确事件上给高概率结论，并另证可认证近优解的可达性、增长的认证预算及适当误差控制。

仅有R_cut内探索与边界触发外扩不满足此条件。隐藏外部谷底反例：R=[−1,1]内J=x²，目标在x=3附近有更低光滑谷底；上下文及域内反馈与源域相同。协变量门与边界门永不触发。

### 5.2 有限预算的可实施保护

为独立Target-Only分支保留B_0=floor(η_B B)预算；它保持完整状态、随机流及原域访问，不受学习分支改变。被比较的baseline必须具有相同B_0、随机流、风险级别和终端认证协议；其有效输出始终保留为可选输出。最终从两分支有效且可比较的已验证解中选优。

确定性准确目标下有路径上关系：

\[
J(x_{\rm output}(B))
\le J(x_{\rm baseline}(B_0)).
\]

它保护的是折损预算下的baseline，不是同预算零负迁移。时间调度、修复、验证和输出选择都必须计费。若目标J带噪声，需正确的比较置信界并添加选择误差；若候选需分别随机认证，必须分配整体错误预算。

保留OOD检测作为提高预算使用效率的经验机制。若另证KL检测延迟，必须写出可观测反馈模型、有效序贯检验、正条件信息率、探索频率与误报控制；解流形变了不代表观测KL大于零。

### 5.3 L1/L2交叉改为假设

可以研究某个明确损失上的示意风险：

\[
R_1(M)=b_1^2+a_1p_1/M_{\rm trn},\qquad
R_2(M)=b_2^2+a_2{\cal C}_2M_{\rm trn}^{-\beta}.
\]

只有在假设类、容量、优化误差、可识别性及b_2<b_1成立时才可能交叉；不保证在M_src≤120内交叉，甚至不保证存在交叉。几何/预测误差到优化损失还需单独连接。相图作为重要实验交付保留。

## 6. 三版生成器与几何实现共同契约

### 6.1 StructuredContext

~~~python
StructuredContext(
    global_features,
    item_features,
    edge_features_or_incidence,
    variable_types,
    bounds,
    masks,
    semantic_coordinate_map,
)
encode_solution(context, solution) -> latent
decode_solution(context, latent, rng) -> candidate
repair_candidate(context, candidate, budget) -> RepairResult
~~~

- DCT仅用于存在公共语义坐标的时间/空间序列，显式定义跨分辨率归一化。
- 图谱基须处理符号与重特征值子空间旋转；无序设施不能按任意索引做DCT。
- 不同维残差先映射到共同系数/函数空间，不能直接堆叠SVD。
- 残差可估计秩受训练矩阵秩限制；多精英和多上下文的有效样本量分开。
- 设施—客户运价和关联关系必须可表示；只给逐项特征和全局池化可能不足。
- “等变”必须经重编号测试；等变及可变形状不等于尺寸外推保证。
- 三模型共享信息、decoder与repair做受控比较；另可报告各自最佳表示，但不得将其差异全归因于生成模型。

### 6.2 CutDomain

~~~python
CutDomain(
    geometry,  # box / continuous_polytope / mixed_integer / union
    protected_reference_rule,
    sampling_semantics,
)
contains(x)
project_continuous(x) -> result_with_residual_iterations_cost
sample(n, rng) -> result_with_sampling_semantics
export_solver_constraints()
repair_discrete(x, budget) -> result_with_status_cost
~~~

盒可clip及精确均匀抽样。一般polytope投影需要迭代/QP；一次Dykstra sweep不等于完成。盒抽样后投影得到的是pushforward，不能标uniform。混合整数投影/repair可能需要再求优化。谱能量为二次量时不能写成aᵀx线性约束。

多峰几何可研究少量盒的并集，分数取训练冻结各模式分数的min；依旧在任务级统一校准。模式并集的求解、采样及repair成本必须计入。

### 6.3 L1

共享参数解律 + 共同潜空间残差子空间。在线SVD只用允许的目标反馈。若只保留“获胜者”，应记录模式坍缩、有效样本量和模式淘汰；从选择偏置样本更新的模型不得自动解释成真实条件解分布。

### 6.4 L2-Analytic

主版本使用Conditional GMM直接采样：条件混合权重→分量条件高斯。短程Langevin、score ODE不是精确采样，作为可关闭的独立refinement对照。

冻结协方差类型、shrinkage、特征值下界、最小分量权重、模式数选择和失败回退；不承诺“零梯度爆炸”。上下文与latent联合完整协方差在小M下非常容易过参。

### 6.5 L2-Neural

锁定CPU PyTorch版本、intra/inter-op线程与训练步数/提前停止规则。明确网络是在共同r维latent上做CFM，还是在d维决策上做CFM；后者从满维基分布生成时不能直接套用r维流形覆盖定理。报告冷启动、训练、调参、ODE函数调用、投影和在线更新成本。每步投影改变输出分布；训练流的密度保证不能直接移植。离散变量采用共同的显式离散decoder或离散模型，不以任意舍入冒充有效二元生成。

## 7. Benchmark与真值规格

| 赛道 | Phase I建议 | 真值/参考对象 | 必须避免 |
|---|---|---|---|
| S | 单峰、多峰、对称最优、隐藏外谷、薄/碎片可行域、增长有效秩 | 构造真值或枚举真值 | 只设计适合低秩生成的正例 |
| A | 有限支持两阶段容量设施选址；二元开厂+可选连续扩容；连续运输LP recourse | 冻结有限场景deterministic equivalent的数值最优界 | 把SAA最优当未知随机总体最优；把整数recourse叫快验证 |
| B | Staffing或Joint-Stockout一个族，新源档案与新目标留出 | 冻结参考求解器；部署成本与认证率 | 把Paper1已使用目标池再当独立确认集；无真值画global regret |
| C | 明确参数化的黑箱控制/工程族；可用SCBO任务或MOPTA08的公开参数化扩展 | 冻结预算的参考解，无全局最优声明 | 单函数换随机种子伪装多个任务；padding制造维度；给隐藏最优坐标作context |

A建议先用12/24设施、8/32场景做profile，再试48设施与更大场景数。数值只是启动建议，不是预期性能。

TruthRecord至少保存：

~~~python
TruthRecord(
    instance_hash, scenario_hash, solver_name, solver_version,
    status, primal_value, dual_bound, mip_gap,
    feasibility_residual, integrality_residual,
    optimality_tolerance, verification_cost,
)
~~~

极小枚举台用于严格数学核验。HiGHS大例使用注明容差的数值参考；超时只能报告上下界。审计“是否还存在近优解”时，附加目标阈值再求可行性；未完成证明记unknown，不可当安全通过。

若全问题真值满足L≤v*≤U，且U−L≤ε_opt，则用J≤U+η定义的可行集合只能保证其点至多(η+ε_opt)-最优；直接以J≤L+η证明某个可行点可给η-最优证书。未收敛incumbent加η不能冒称真X_η。缩减MILP得到的dual bound只属于缩减问题，不能当作原问题的全局下界；其gap=0只说明缩减问题求解完成。原问题概率性质量结论需要另外使用有效的保留事件，不能与确定性全局gap证书混写。

SciPy 1.15.3 milp无MIP-start接口。需要warm-start时使用锁版highspy并记录setSolution接收状态，所有A臂共享后端版本；否则改称incumbent objective cutoff，不能继续叫warm-start。

B中所有模拟、认证失败、重试计费。若K次全无违约，用二项上界认证p≤α也至少需K≥ceil(logδ/log(1−α))；α=.05、δ=.01时为90次。

## 8. Phase 0–1实验及定量验收

### 8.1 不变的扫描策略与校准分裂

保留M_src={8,20,50,120}。一个透明的默认分裂为：

| M_src | M_trn | M_cal | 95% split conformal状态 |
|---:|---:|---:|---|
| 8 | 4 | 4 | 有效但通常必须全域；EB另列 |
| 20 | 10 | 10 | 有效但通常必须全域；EB另列 |
| 50 | 25 | 25 | k=25，使用最大校准分数 |
| 120 | 60 | 60 | k=58；若做95%-95%最大值PAC版本用k=60 |

小M的EB作为模型依赖分支保留，并同时报告strict/full-domain基准。LOO max residual不是天然Student-t。必须给联合预测模型及尾部构造；模型失配压力测试不能省略。

M学习曲线同时展示M_trn、M_cal与每任务elite数。校准方法切换会影响曲线，另做固定几何/固定校准规则的小型归因对照。

### 8.2 核心臂与归因

旧“8臂”应更正为9臂：Target-Only、Static-Prior、cut-only、3个generator-only、3个bidirectional。

九臂漏斗用于广度筛查；进入确认的候选另做：

- 相同恢复、信息、solver与预算的cut on/off × generator on/off；
- static cut+generator与完整在线闭环；
- 只更新几何、只更新生成器；
- 相同生成器warm-start的完整域HiGHS；
- nearest-context retrieval+相同repair；
- 固定各半预算的cut-only/gen-only portfolio；
- generator-only+相同全域恢复通道。

“无恢复纯生成器”可保留为机制失败对照，不作为唯一强基线。所谓2×2×2中若生成器有无/静态/在线三态，应写2×3×2=12。

若损失越小越好，超加性交互可定义

\[
I=L_{10}+L_{01}-L_{11}-L_{00}.
\]

同时赢两个单模块不自动证明I>0。应预先固定损失尺度、配对单位与检验族。

### 8.3 诊断与独立确认分开

每格12–20个目标只用于开发诊断，不能验收5%错误率。零失败时单侧95%二项上界为：

| n_test | 上界 |
|---:|---:|
| 12 | 22.09% |
| 20 | 13.91% |
| 59 | 4.95% |
| 100 | 2.95% |

该表针对独立Bernoulli试验。固定一次校准后的目标样本评估的是该规则的条件风险；边际共形审计必须纳入源档案/校准集重抽。重复种子不增加独立任务数。档案重复作为统计簇；若要直接应用二项界，应设计真正独立的外层重复。

当宣称“已确认风险≤5%”时，要求正确抽样单位下的预注册单侧上界≤.05；未达到应标为证据不足。若目标只是检验理论一致性，则正确估计对象下显著高于.05才构成反证，不能混用两种判据。

至少一种方法、至少某个格子显著胜出属于选择过程。开发后冻结主方法、主对比、效果阈值、OOD类与停止规则，再用未触碰确认集检验；对固定比较族做Holm或预注册同等控制。

### 8.4 建议的Kill Gates

以下10%/20%/5%为建议预注册的实质效应阈值，不是普适数学常数；可按应用替换，但必须在确认数据前锁定。

| Gate | 通过条件 | 未通过处置 |
|---|---|---|
| G0 数学与接口 | 反例测试、证书语义、采样标签、预算账本、离散repair、最优容差均明确且无矛盾 | 停止正式派发，修协议 |
| G1 保留有效 | 正确的边际/PAC对象、混合覆盖、逐层见证审计通过；对宣称已验收的风险给合格置信上界 | 查泄漏/交换性/错用硬割；区分理论违背与证据不足 |
| G2 剪枝有用 | 相同搜索器下，保留约束满足且净time-to-quality有实质改善；体积比仅诊断 | 重做分数/几何，不以体积缩小替代效用 |
| G3 双向价值 | 至少一类非合成OR族，在独立确认中同时优于强单腿与静态组合；例如时间比95%上界≤.80，或预选损失比上界≤.90 | 撤回双向优越主张，保留胜出的实际机制 |
| G4 OOD | 指定shift族上相对同预算baseline做5%界的非劣效区间；另验证隐藏外谷的恢复访问权 | 收窄适用域、增加预算保护；不能用p>.05当非劣 |
| G5 经济性 | 全部离线/在线/认证成本计入，报告可解释的回本任务数及源档案已存在情景 | 不宣称端到端加速或普遍经济价值 |

确认比较的未达到质量阈值运行必须保留为删失/失败，不能只计算成功者平均耗时。适合使用restricted mean time-to-target或预先固定的失败惩罚，并另报告成功率。

### 8.5 相图轴与预算

ID、固定维协变量偏移、CrossDim、同context机制偏移必须区分。保留三档偏移标签时，也至少将CrossDim独立成诊断侧栏，避免把尺寸和偏移原因混在一格。

旧最基础矩阵实际已有4×4×3×9×(12–20)=5,184–8,640次目标运行，尚未乘档案重复、目标种子、维数、有效秩和模式数。CPU core-hours按所有任务成本相加；除以576仅是无内存、I/O、调度瓶颈时的理想墙钟下界。

先冻结一个native dimension做全模型/M扫描；再做必要维数及偏移切片，不铺满所有机制轴的笛卡尔积。基础Target-Only运行可以缓存复用，但相应配对相关性应正确处理。

### 8.6 必须输出的机制账本

1. 规范参考点覆盖与近优集合存在性分开；
2. R_meta、额外硬割、最终保留域逐层误砍；
3. box log-volume、固定率与真正可行域/生成概率质量分开；
4. 原生成、投影、repair、验证后的近优命中率；
5. 对最优集合/近优集合的距离，不能只对任意求解器代表点；
6. oracle、生成、投影、repair、子求解、认证、失败重试的成本；
7. detector误报、漏报、延迟；λ、γ及实际全域评估次数；
8. 区域保留质量、生成质量、联合命中与最终部署质量；
9. 模型/数据/后端版本及任务/档案/随机流ID。

源档案投资回本：

\[
N_{\rm BE}=
\left\lceil
\frac{T_{\rm archive}+T_{\rm fit}}
{T_{\rm base}-T_{\rm online}}
\right\rceil
\]

仅在分母为正时有有限回本点。对自然已有档案与需要专门生成档案分别报告。

## 9. 六份文档的替换清单

| 文档 | v1.2必须改动 |
|---|---|
| README | 删除通用维度灾难突破和普遍抗OOD宣言；加入四种保证对象及待证中心命题 |
| 01 | 重写功能矩阵“真空白”；补直接近邻并比较其保证对象、信息权限、成本及证书等级 |
| 02 | 使用T1′–T4′，删除未定义h、错误变量固定、投影=条件采样、认证失败硬no-good |
| 03 | 删除过时隐式hφ水平集/黑箱在线LCB硬割规格；开发与独立确认分开；修正析因计数 |
| 04 | 保留锁定战略；将“精确交叉相变必然发生”改成可检验假设；列明胜负未定 |
| 05 | 改9臂；扩展StructuredContext；添加sampling semantics、证书scope、highspy与cost ledger |

禁止把这些修改降格为“之后补证明”：确定保证对象、反例与实际接口属于Phase 0前置任务。

## 10. 必补最近邻与原始资料

以下资料用于核对相关工作和接口，不表示它们已完整解决本项目。

1. Predict-and-Search：<https://arxiv.org/abs/2302.05636>
2. ConPaS，ICML 2024：<https://proceedings.mlr.press/v235/huang24f.html>
3. Bertsimas–Stellato，IJOC 2022：<https://dspace.mit.edu/entities/publication/adfb20a8-ce06-4cea-ac8f-18473088fbc1>
4. Learning Search Spaces，NeurIPS 2019：<https://papers.neurips.cc/paper_files/paper/2019/hash/6ea3f1874b188558fafbab78e8c3a968-Abstract.html>
5. LA-MCTS，NeurIPS 2020：<https://papers.neurips.cc/paper_files/paper/2020/hash/e2ce14e81dba66dbff9cbc35ecfdb704-Abstract.html>
6. RCPS：<https://arxiv.org/abs/2101.02703>
7. CRC：<https://arxiv.org/abs/2208.02814>
8. Conformal Prediction for Early Stopping in Mixed Integer Optimization，ICML 2026：<https://proceedings.mlr.press/v306/clarke26a.html>
9. Conformal Mixed-Integer Constraint Learning with Feasibility Guarantees，NeurIPS 2025：<https://proceedings.nips.cc/paper_files/paper/2025/hash/73b0f567e5471e73261853dc962c92bf-Abstract-Conference.html>
10. Conformal Policy Control，ICML 2026：<https://proceedings.mlr.press/v306/prinster26a.html>
11. SP-BO，ISEDA 2026：<https://ieeexplore.ieee.org/abstract/document/11751404>
12. Volume Optimality in Conformal Prediction with Structured Prediction Sets，ICML 2025：<https://proceedings.mlr.press/v267/gao25k.html>
13. Theoretical Challenges in Learning for Branch-and-Cut，ICML 2026：<https://proceedings.mlr.press/v306/cheng26a.html>
14. SciPy 1.15.3 milp：<https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.optimize.milp.html>
15. HiGHS Python接口：<https://ergo-code.github.io/HiGHS/stable/interfaces/python/example-py/>
16. HiGHS可行与最优容差：<https://ergo-code.github.io/HiGHS/stable/guide/kkt/>
17. Neur2SP作者代码：<https://github.com/khalil-research/Neur2SP>
18. SCBO，AISTATS 2021：<https://proceedings.mlr.press/v130/eriksson21a.html>

最近邻对照的中心应是“是否保护近优集合、是否量化候选质量与验证成本的耦合、是否有真实预算保护”。不能以某个方法没有同时覆盖六列功能就宣布学术空白。

