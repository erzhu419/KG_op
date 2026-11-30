# 总裁决

**当前版本不建议提交《Operations Research》。本轮裁决为 needs_major_theoretical_and_claim_revision：2 项 P0、8 组 P1。**

最严重的问题有三处：

1. **Theorem 2 的指数缩减结论缺少必要前提，存在直接反例；而且本批八个档案全部不满足该定理的关键 pair 半径条件。**因此，稿件目前最重要的正面机制解释——“YA 的实测加速验证了 $4^m\to2^m$ 的替代对机制”——没有成立。
2. **Theorem 4(a) 把“错误证书概率受控”写成了“以至少 $1-\delta_{\rm cut}$ 的概率交付合格解”。**前者能证明，后者需要额外的停止与交付假设。
3. **Round-9 足以支持硬停，却不足以支持稿件反复宣称的“LP gap 小于 2%，所以检索在根节点直接认证”。**这个推论数学上不成立，现有记录也有明显反例。

这些问题**不要求撤销 Phase 1B 的冻结结果、重开已结算的执行审计，或追加第五个困难度网格**。需要修正的是论文中的定理、机制归因与贡献定位。

我核对了完整稿件文本、关键公式与图表渲染，以及固定提交 ca501c2d 的 LaTeX、Round-8 reporting addendum、Round-9 48 实例汇总，并抽查了实际聚合域实现。下文页码均指本次 35 页 PDF；例如 **PDF 第 30 页 = EC 的 ec1**。审阅对象：main_round0.pdf

---

# 1. 最强 200-word 拒稿 Kill-Argument

以下为 **200 个英文单词**，按空白分词计数：

> I recommend rejection. The manuscript’s bookkeeping does not establish an optimization advance. Its preregistered superiority hypotheses remain unconfirmed, and the remaining positive result is a restricted-domain method delivering weaker statistical certificates at similar reported mean speed to simple retrieval with deterministic global certification. The theoretical package does not resolve this deficit: witness dominance largely transfers standard conformal order-statistic arguments; the combinatorial separation assumes calibrated radii and counts binary configurations rather than establishing solver complexity; nonredundancy does not imply bound improvement; and the cost and baseline propositions are accounting identities under stipulated conditions. The structural diagnosis is overstated. A small relaxation gap alone does not guarantee rapid certification without a sufficiently good incumbent, and observations from cold and rounding experiments do not establish why retrieval certified in the confirmation cohort. Nor does one incumbent’s pair occupancy verify a theorem about every near-optimal solution. The paper distinguishes its objects from conformal early stopping and constraint learning, but offers neither a matched-risk comparison nor a structural theorem establishing an advantage over these alternatives. Finally, claims about neural generation, scheduling, and distribution shift rest on one constructed family and diagnostic gates. Honest negative findings merit preservation; they do not substitute for the missing contribution.

这条拒稿意见最难防守的部分是：**目前尚未识别出，集合级局部化相对于简单检索与同风险完整域停止策略，究竟提供了什么足够重要、可推广的独特增量。**

修复数学错误是投稿的必要条件。单纯修复错误，还不足以回答这个原创性问题。

---

# 2. Theorem 1–4 与 EC.1：逐步证明审查

本节对应固定提交中的 [理论正文](https://github.com/erzhu419/KG_op/blob/ca501c2df8779d112fb942dc7fede08f56e353ca/Bidirectional_Meta_Pruner/paper/sections/03_theory_and_contracts.tex) 与 [EC 完整证明](https://github.com/erzhu419/KG_op/blob/ca501c2df8779d112fb942dc7fede08f56e353ca/Bidirectional_Meta_Pruner/paper/sections/09_electronic_companion.tex)。

## 2.1 Theorem 1：主证明成立，应保留；正则性与措辞需补齐

**定位：PDF 第 9–10 页，§3.2；EC.1.1，PDF 第 30 页。P1-1。**

### 逐步核查

| 证明步骤 | 裁决 | 需要明确的边界 |
| --- | --- | --- |
| 用集合最小分数定义 $S^\star(C)$ | 成立，但依赖明确假设 | $S^\star$ 必须是可测随机变量，且有限最小值确实取得 |
| $K_r(C_i)\subseteq X_r(C_i)$ | 正确 | $L_i$ 必须是同一实例、同一场景实现的合法全域下界 |
| 合法见证产生 $\overline S_i\ge S_i^\star$ | 正确 | 无见证时记 $+\infty$，不能丢任务，也不能代入 score-MIP 的对偶下界 |
| 坐标逐点支配推出排序统计量支配 | 正确 | 不需要见证算法之间交换，也不需要相同预算 |
| 交换性 rank lemma | 正确 | 非严格不等式正确处理 ties；不需要连续分布 |
| PAC 的二项随机支配 | 正确 | 需要理想分数条件 i.i.d.；尾概率方向没有写反 |
| $k>n$ 或无可用 PAC rank 时用 $+\infty$ | 正确 | 此时保留保证成立，但局部化退化 |

### A. 不要把已经正确的“非对称见证计算”重新限制死

证明中真正起作用的是路径逐点关系：

$$
\overline S_i\ge S_i^\star
\quad\forall i
\quad\Longrightarrow\quad
\overline S_{(k)}\ge S^\star_{(k)}.
$$

因此，以下操作都可以合法：

- 不同校准任务使用不同求解预算；
- 优先细化当前分位点附近的任务；
- Pool-only、Short-MIP 和其他合法见证算法自适应组合；
- 在多个合法见证分数中逐项取最小值；
- 无见证的任务保留为 $+\infty$。

**不必要求 $\overline S_i$ 相互交换，也不必要求在测试时重演同一种见证求解器。**这是当前理论包中最值得保留的部分。

但必须继续冻结分数函数、预测器、分块尺度和几何定义。**调整见证求解努力，与利用 calibration 重新选择 scorer，是两件不同的事。**后者改变了理想分数序列，不能沿用原来的支配证明。

### B. 可测性与取得性：补一句明确假设即可，不应误判为致命漏洞

正文的“闭可行集 + 可测目标”本身不能保证最优值取得，也不能自动保证集合值函数可测。

不过，Theorem 1 已经显式加入了 finite-attained 假设，因而最常见的空近优集反例已经被排除。最小修改是直接写：

> Conditional on the training fold, $S^\star(C)$ is a measurable, finite-valued random variable, and its defining minimum is attained.

如果希望给容易核验的充分条件，可使用：

- 参数与决策空间为 standard Borel；
- $C\mapsto X_r(C)$ 为可测、非空紧值多函数；
- $S$ 联合可测，且对决策变量下半连续。

对本稿有界 MILP 与所用分段线性分数，这些条件并不难满足。

随机见证算法的随机数也应进入概率空间。PAC 版本可明确条件于

$$
\mathcal A
=
\sigma(\mathcal H_{\rm trn},\mathcal H_{\rm cal},\Omega_{\rm witness}),
$$

其中新任务独立于离线随机化。这样“archive-conditional”的语义完整。

### C. PAC 二项证明是对的

令

$$
t_0=\inf\{t:F^\star(t)\ge1-\delta_{\rm cut}\}.
$$

稿件正确地使用

$$
F^\star(t_0^-)\le1-\delta_{\rm cut}
$$

以及

$$
\#\{i:S_i^\star<t_0\}
\preceq
\operatorname{Bin}(n,1-\delta_{\rm cut}).
$$

这一论证包含有原子的分布，不需要再假设无 ties。

当前数字也正确：

$$
n=60,\quad \delta_{\rm cut}=\beta_{\rm cal}=0.05
$$

对应：

$$
k_{\rm marginal}=58,\qquad k_{\rm PAC}=60.
$$

因此，60 个校准任务中至少 3 个 $+\infty$ 会使 marginal quantile 退化为 $+\infty$。这是真实且有操作意义的离线可计算性约束。

### D. p.3 的 tie-breaking 二分论断必须删除

引言声称，围绕一个 tie-broken optimizer 的点预测，要么破坏交换性，要么膨胀到所有替代变量都无法固定。这个二分不成立。

**对 i.i.d. 实例使用固定、可测、相同的 tie-breaking 规则，仍产生 i.i.d. 标签。**多重最优本身不会破坏交换性，也不必然使预测集全域化。

正确说法应是：

> 点标签可能对细小扰动或求解器选解规则敏感，从而损害预测效率。集合级理想目标避免了这种任选标签依赖；实际保守见证的紧度仍可能依赖求解器取得了哪些解。

这是效率动机，不能写成交换性必然失效的定理。

---

## 2.2 Theorem 2：当前无条件指数比例不成立

**定位：PDF 第 11 页，Theorem 2(a)；Figure 1，第 9 页；EC.1.2，第 31 页。P0-1。**

### A. 关键逻辑跳跃：混淆了两个不同的校准半径

定理假设给出：

$$
s_{\rm ind}\widehat q_{YA}
\ge \frac12+\epsilon,
$$

却没有给出：

$$
s_{\rm ind}\widehat q_Y
\ge \frac12+\epsilon.
$$

Y 保留至少一个近优见证，只能推出

$$
s_{\rm ind}\widehat q_Y
\ge\frac12-\epsilon.
$$

正文先使用了一个正确的条件句——**当 Y 自己的半径至少为 $1/2+\epsilon$ 时**，其包含全部 $4^m$ 个二进制状态——随后却无条件得出至少 $2^m$ 倍缩减。

EC.1.2 第 56 行直接使用 $4^m/2^m$，正是这个跳步。

### B. 可复现的两变量反例

令 $m=1$，近优二进制集合为

$$
\operatorname{proj}_y(X_r)=\{(0,1),(1,0)\}.
$$

取

$$
\widehat p=(0.4,0.6),\quad
\epsilon=0.1,\quad
\widehat\mu^{\rm pair}=\widehat\mu^{\rm tot}=1,
$$

$$
s_{\rm ind}=s_{\rm pair}=s_{\rm tot}=1,\qquad
\widehat q_Y=0.4,\quad
\widehat q_{YA}=0.6,\quad \eta=0.
$$

则：

- Y 的半径 $0.4$ 只保留 $(0,1)$；
- YA 的 individual block 保留四个角；
- YA 的 pair 与 total block 排除 $(0,0),(1,1)$；
- 两个域都保留了近优解；
- $q_{\rm pair}=0.6<1-\eta$，且 $q_{\rm ind}=0.6=1/2+\epsilon$。

然而，

$$
|R_Y|=1,\qquad |R_{YA}|=2.
$$

**YA 更大，没有至少两倍的缩减。**

这些阈值也可以由合法的保守见证产生：Y 获得贴近预测的近优见证，YA 获得另一个分数较大的合法见证。Theorem 1 本来就允许这种计算差异。

### C. 排除 0 和 2，不等于保证 1 被保留

条件

$$
q_{\rm pair}<1-\eta
$$

能够证明：**若有整数 pair sum 通过，那么只能是 1。**

它并不单独证明域非空。例如 $\mu=1.2,q_{\rm pair}=0.1$，没有整数 pair sum 能通过。

若要证明恰好保留全部 $2^m$ 个 one-open-per-pair 几何状态，还需要：

$$
\max_k|\widehat\mu_k^{\rm pair}-1|
\le q_{\rm pair},
$$

以及

$$
|\widehat\mu^{\rm tot}-m|
\le q_{\rm tot}.
$$

还要明确：计数对象是**几何域中的二进制候选向量**。定理只假设“近优解都每对开一个”，没有假设“每对开一个的配置都近优”。Figure 1 将留下的 $2^m$ 个状态直接称为 near-optimal states，也应修正。

### D. 最小可证明版本

将该结果降为条件几何命题，并明确加入：

$$
r_Y=s_{\rm ind}\widehat q_Y\ge\frac12+\epsilon,
\qquad
r_{YA,\rm ind}\ge\frac12+\epsilon,
$$

$$
\max_k|\mu_k^{\rm pair}-1|
\le q_{\rm pair}<1-\eta,
\qquad
|\mu^{\rm tot}-m|\le q_{\rm tot}.
$$

随后可证明：

$$
|R_Y|=4^m,\qquad |R_{YA}|=2^m
$$

——针对原始二进制几何域，不包括原 MILP 的其他可行性限制。

Theorem 1 提供的 retention 是另一个、**边际的**概率结论。不能将其变成“条件于本实例出现这些几何性质，每个实例都保留近优解”。

### E. Predictor 条件目前含混，不能从等变性自动推出

Theorem 2(i) 将单个实例上的 $y^\star$、跨分布的 balanced marginals、以及冻结预测器接近 $1/2$ 混写在同一条假设中。

以下推导并不成立：

$$
\text{总体标签平衡}
+
\text{预测器等变}
\quad\Longrightarrow\quad
\widehat p_j(C)\approx 1/2
\ \text{对当前实例成立}.
$$

上下文可能准确识别两个替代设施间的小差异，条件概率完全可以远离 $1/2$。最小修订是把预测器接近 $1/2$ 直接列为实例级假设，删掉未经证明的“so that”。

若想提高理论重量，需要从明确的对称性、可辨识性或预测误差条件推出这一性质。

### F. LP 非冗余证明漏写了整数闭包

原始 slab

$$
|y_i+y_j-\mu|\le q
$$

即使在整数点上只允许 $y_i+y_j=1$，也不等于在 LP 中已经加入等式。例如 $\mu=1,q=0.4$ 时，连续点 $y_i+y_j=0.8$ 仍然满足 slab。

需要显式使用：

$$
\left\lceil\mu-q\right\rceil
\le y_i+y_j
\le
\left\lfloor\mu+q\right\rfloor.
$$

**实现已经有这一步。**固定提交中的 explicit_cuts.py:1412 使用了 ceil/floor 整数闭包；缺口在数学表述与实现之间，而不是当前执行代码。[实现源码](https://github.com/erzhu419/KG_op/blob/ca501c2df8779d112fb942dc7fede08f56e353ca/Bidirectional_Meta_Pruner/src/stalactite/explicit_cuts.py)

闭包之后，“一个违反新行的 LP 最优点被排除，所以新行非冗余”成立，但理论含量很有限。

它不意味着 LP 最优值严格改善。若另一个同值最优点满足新行，目标下界可以保持不变。严格改善至少需要排除整个原最优面：

$$
\operatorname{argmin}_{x\in P_{\rm LP}}c^\top x
\;\cap\;P_{\rm new}
=\varnothing,
$$

并满足最优值取得等条件。

更不能由此推出 B&B 树或运行时间改善。稿件第 12 页对此已有明确提醒，应保留。

### G. 固定 $r_{\rm cut}$ 的渐近规模问题

对 $m$ 个独立、同费替代对，假设每对开一个的成本为 $f$，最优成本为 $mf$。多开一个设施只增加 $f$，相对损失为

$$
\frac1m.
$$

当

$$
m\ge \frac1{r_{\rm cut}},
$$

双开一个 pair 的配置也属于近优集合。因此，不能固定 $r_{\rm cut}>0$，令 $m\to\infty$，同时默认“所有近优解都每对恰开一个”。

需要给出类似

$$
r_{\rm cut}
<
\frac{\text{最小结构违例成本}}{z^\star}
$$

的经济条件，并解释它如何随规模变化。

---

## 2.3 Theorem 3：主要等式成立，最后一个边界结论错误

**定位：PDF 第 12 页，§3.4；EC.1.3，第 31–32 页。P1-2。**

### A. 应补充联合 trial 假设，而不只是“候选独立”

令每次 trial 的增广随机变量为

$$
(X_i,H_i,C_i),
$$

分别表示候选、成功指示与完整生成验证成本。若这些 trial 联合 i.i.d.，且

$$
p=\Pr(H_i=1)>0,\qquad
0<\mathbb E C_i<\infty,
$$

则对首次成功时刻 $N$：

$$
\mathbb E\!\left[\sum_{i=1}^{N}C_i\right]
=
\sum_{i\ge1}\Pr(N\ge i)\mathbb EC_i
=
\frac{\mathbb EC_i}{p}.
$$

**当前 trial 的成本可以与当前 trial 的成功相关。**不应额外要求两者独立。需要的是当前 trial 与过去之间的独立性或适当的条件均值性质。

因此，主公式

$$
\frac{\mathbb E T_{\rm cond}}{\mathbb E T_{\rm gen}}
=
\frac{\rho(c_R+\bar c_{V\mid R})}
{\kappa(c_G+\bar c_V)}
$$

可以保留。

### B. $\kappa=\rho$ 的边界写错了

在理想 rejection sampling 下：

$$
\mathbb E T_{\rm cond}-\mathbb E T_{\rm gen}
=
\frac{(1-\kappa)c_G+(\rho-\kappa)c_V}{\kappa p}.
$$

正确分类是：

| 情形 | 验证次数 | 总成本差 |
| --- | --- | --- |
| $\kappa<\rho$ | 严格增加 | 严格为正，且随 $c_V$ 线性增长 |
| $\kappa=\rho<1$ | 相同 | 严格为正，但与 $c_V$ 无关 |
| $\kappa=\rho=1$ | 相同 | 为零 |

主文最后一句将以上三种情况全部写成“验证次数与总成本严格增加，且损失随验证成本增长”，是错误的。

EC.1.3 已经把线性增长正确限定为 $\kappa<\rho$，所以这是主文与证明的直接不一致。

### C. 该结果的适用范围需要收紧

它描述的是：

- 冻结的 $Q,R$；
- 平稳重复试验；
- 直到首次成功的无限时域期望成本；
- 真正的条件抽样。

它没有覆盖当前实验中的有限候选池、无放回 NN 检索、动态模型更新、epoch restart、后续 MILP 或 30 秒截尾终点。

随机验证时，“通过验证器”也应定义在 $(x,\omega_{\rm verify})$ 的增广空间上，不能同时把它当作仅由 $x$ 决定的集合 $A_\varepsilon$。

若把区域判定成本 $c_F$ 纳入 rejection，每次原始 proposal 都要支付它，获益条件变为：

$$
(\kappa-\rho)c_V>(1-\kappa)c_G+c_F.
$$

建议把 Theorem 3 降为 **cost proposition**。它有解释价值，但目前不足以承担 OR 主理论贡献。

---

## 2.4 Theorem 4：证书传递正确，交付概率承诺错误

**定位：PDF 第 13 页，§3.5；EC.1.4，第 32 页。P0-2、P1-3。**

### A. 点态代数正确

在 retention event 上：

$$
L_R
\le z_R^\star
\le (1+r_{\rm cut})z^\star.
$$

因此，任意原模型可行 incumbent $U$ 若满足

$$
U\le
\frac{1+r_{\rm target}}{1+r_{\rm cut}}L_R,
$$

就满足

$$
U\le(1+r_{\rm target})z^\star.
$$

这里允许 incumbent 来自受限域之外，是正确且有价值的。

对 $r_{\rm cut}=0.01,r_{\rm target}=0.02$：

$$
\frac{U-L_R}{U}
\le
1-\frac{1.01}{1.02}
\approx0.00980392.
$$

正文阈值计算正确。

### B. 从有效性到交付率的推导不成立——P0-2

原文接着声称，停止规则以至少 $1-\delta_{\rm cut}$ 的概率交付合格解。证明没有提供这个结论。

反例非常直接：令初始域永远等于全域，retention 概率为 1；求解器在预算内没有取得足够好的 incumbent 或下界，交付概率仍可为 0。

令：

- $D_\tau$：截止 $\tau$ 前发出了统计质量证书；
- $B_\tau$：所发证书对应的解不满足目标近优要求。

实际能证明的是：

$$
D_\tau\cap B_\tau
\subseteq E_{\rm ret}^c,
$$

所以

$$
\boxed{
\Pr(D_\tau\cap B_\tau\mid\mathcal H_{\rm trn})
\le\delta_{\rm cut}.
}
$$

不能推出：

$$
\Pr(D_\tau\cap B_\tau^c)\ge1-\delta_{\rm cut}.
$$

也不能推出条件于交付后的错误率不超过 $\delta_{\rm cut}$。从联合界最多得到：

$$
\Pr(B_\tau\mid D_\tau)
\le
\min\!\left\{1,\frac{\delta_{\rm cut}}{\Pr(D_\tau)}\right\}.
$$

**最小修补是把定理改成允许未交付的错误证书控制，并单独报告交付率。**这也会消除一个潜在的 selective-inference 误读。

### C. 单调外扩的 simultaneous retention 正确，但不依赖删除旧 bound

若所有域满足

$$
R^{(k)}\supseteq R^{(0)},
$$

则

$$
E_{\rm ret}
\subseteq
\bigcap_k
\{R^{(k)}\cap X_{r_{\rm cut}}\neq\varnothing\}.
$$

这个同时保证是对的，允许数据依赖的外扩，也不需要逐次消耗 $\delta_{\rm cut}$。

但“旧域下界必须失效”不是 retention 的必要条件。应拆开两个命题：

1. **旧域 bound 不能被改标为新域或全域的确定性 dual bound。**
2. **旧域 bound 仍可能是合法的统计质量证据。**

后者是本稿很值得发展的理论机会，见第 4 节。

### D. $B_0$ floor 必须绑定实际执行的那一条基线分支

若输出取两条已执行分支的较好可行解，则：

$$
J_{\rm out}
=
\min\{J_{\rm learn},J_{B_0,\rm actual}\}
\le J_{B_0,\rm actual}.
$$

这是正确的。

它不能自动比较另一条独立重跑、随机路径或系统负载不同的 cold-start；也不保证胜过完整 30 秒 Cold、找到隐藏谷底，或恢复 OOD 下的近优覆盖。

建议明确写成：

> $x_{B_0,\rm actual}$ is the incumbent returned by the realized protected branch on the same execution path.

无 incumbent 时，将**服务目标值**定义为 $+\infty$，不要形式上把 $+\infty$ 写成可行点。

### E. 随机验证不能仅靠“预算相加”获得有效性

如果候选、样本量或停止时刻自适应，需要各次检验本身有效，例如：

$$
\Pr(E_{{\rm FC},j}\mid\mathcal F_{j-1})
\le\delta_j,
\qquad
\sum_j\delta_j\le\delta_{\rm verify}\quad\text{a.s.}
$$

其中 $\delta_j$ 可预测。

重复使用验证数据再选择候选，不会因为写了 $\sum_j\delta_j$ 就自动合法。若最终声明同时依赖 retention 与随机可行性验证，还要明确两个风险账户如何合成。Track A 的确定性模型验证不受这一问题影响。

---

# 3. 科学主张、近邻定位与证据解释

## 3.1 最危险的理论—实证断裂：八个档案全部不满足 Theorem 2

**定位：PDF 第 21 页，§6.3 Mechanism 1；第 33 页，EC.3 Table EC.1。P1-4。**

按论文和代码共同使用的定义：

$$
q_{\rm pair}=s_{\rm pair}\widehat q_{YA}.
$$

我从 reporting addendum 重新计算得到：

| 档案 | Primary $q_{\rm pair}$ | Mixed $q_{\rm pair}$ |
| --- | --- | --- |
| 0 | 1.5742 | 1.4898 |
| 1 | 2.0426 | 1.6176 |
| 2 | 1.6868 | 1.7007 |
| 3 | 1.4633 | 1.6509 |

**全部大于 1。**

而 Theorem 2 要求：

$$
q_{\rm pair}<1-\eta\le1.
$$

所以，**本批 0/8 档案属于该定理的适用范围。**数值来源为固定提交的 [八档案校准 addendum](https://github.com/erzhu419/KG_op/blob/ca501c2df8779d112fb942dc7fede08f56e353ca/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v2_reporting_addendum.json)。

而且，若 $\mu\in[0,2]$ 且 $q_{\rm pair}>1$，该 pair slab 不可能单独留下整数集合 $\{1\}$：同时排除 0 和 2 要求

$$
\mu>q_{\rm pair},
\qquad
\mu<2-q_{\rm pair},
$$

两者需要 $q_{\rm pair}<1$。

这意味着，正文以下解释必须撤回：

- YA 的实测收益“confirming the geometric prediction of Theorem 2”；
- 当前实验实际实现了每对恰开一个的 $4^m\to2^m$ 削减；
- Round-9 已将经济结构推进到 Theorem 2 的完整适用区。

目前证据支持的是：

> 联合聚合几何 YA 在本族上明显优于坐标几何 Y。

**它尚未识别 pair 行、total-cardinality 行以及两者共同校准分别贡献了多少。**开发筛查中 YP 接近 Y、YA 明显更快，反而提示 total-cardinality 行可能很重要；确认批次没有 YP 臂，不能事后把全部收益归给 pair 行。

---

## 3.2 Round-9：硬停成立，“根节点自动认证”解释不成立

**定位：摘要；第 23–24 页 §7.1、Figure 4；第 26 页 operational guideline 1；第 27 页结论。P1-5。**

### A. LP gap 小于目标容忍度不是充分条件

设

$$
g_L=\frac{z^\star-L_0}{z^\star},
\qquad
g_U=\frac{U-z^\star}{z^\star}.
$$

则实际可用的全局证书 gap 为：

$$
\frac{U-L_0}{L_0}
=
\frac{g_U+g_L}{1-g_L}.
$$

要通过目标 $r$，必须：

$$
\boxed{
g_U\le r-(1+r)g_L.
}
$$

当 $r=0.02,g_L=0.013$ 时，要求：

$$
g_U\le0.00674.
$$

具体反例：

$$
z^\star=100,\qquad L_0=98.7,\qquad U=101.
$$

虽然 LP gap 为 1.3%，incumbent 也在真实最优的 1% 内，但：

$$
\frac{101-98.7}{98.7}=2.3303\%>2\%.
$$

此外，足够好的 incumbent 与合法下界都必须已经在预算内取得。独立 LP 诊断得到一个很强的下界，不等于该下界已在在线求解轨迹的相应时刻可用。

### B. 现有数据有直接的非零分离例子

在 Round-9 JSON 中：

- item_index = 7
- grid_id = G1_scale36_prim_xi0p01
- seed = 20400007

记录为：

$$
T_{K,2\%}=1.925625\text{s},
\qquad
T_{\rm global,2\%}=22.148152\text{s}.
$$

两者相差：

$$
20.222527\text{s}.
$$

因此，Figure 4 和正文的“Zero 2% Primal–Dual Separation”不能作为全样本结论。G1 的平均值也分别为 20.50 秒与 22.18 秒。[Round-9 固定汇总](https://github.com/erzhu419/KG_op/blob/ca501c2df8779d112fb942dc7fede08f56e353ca/Bidirectional_Meta_Pruner/experiments/path2a_dev_gate_summary.json)

这不推翻硬停：48 个实例全部完成，四格均未通过预设闸门，cold 在 47/48 个实例上于 30 秒内认证，继续寻找第五个网格没有得到现有协议的支持。

### C. Round-9 没运行 NN，不能直接解释 NN 的根节点行为

Round-9 运行的是：

- continuous LP；
- instance-native rounding + Fixed-$y$ LP completion；
- full-domain cold reference。

它明确没有 NN、YA 或 archive peeking。

因此，它可以支持“这四个原生格没有形成预期的 2% 对偶困难区”，但不能直接证明“Phase 1B 中 NN 是在根节点完成认证的”。

**47/48 在 30 秒内认证，也不等于 47/48 在根节点认证。**

如果已有 callback 日志保存 first-certificate 时的节点数、当时有效 bound 和 incumbent，可以零求解器重算补证；如果没有保存，就删除 root-node 因果断言。

### D. 两个进一步的过读

**第一，表中的 LP gap 是相对参考 incumbent 的 gap。**

$$
\frac{U_{\rm ref}-z_{\rm LP}}{U_{\rm ref}}
$$

不应被称为所有实例的“exact integrality gap”。在正目标与合法参考 incumbent 下，它是一个有用的保守上界，但 $U_{\rm ref}$ 不必等于精确 $z^\star$。

**第二，180 秒总节点数不能定位这些节点发生在哪个 gap 区间。**

“重分枝严格发生在 sub-1% tail”需要节点随时间和 gap 的轨迹。终点 residual gap 小于 1%，不足以证明此前的所有分枝都处于该精度带。

同样，G1 warm 只有 7/12 成功，不能无匹配反事实地归因为“solely because the 4s rounding budget”。准备开销与暖启动引发的求解路径变化都可能有关。

### 建议替换的核心结论

> 在四个预先指定的开发格上，LP 相对参考解的差距均较小，多数实例的 2% 全局认证在 30 秒内完成；该诊断未找到预期的对偶困难区，因此按规则停止扩张。紧松弛为高质量 incumbent 留下较大认证余量，但不会单独保证快速检索、根节点认证或零发现—证明间隔。

---

## 3.3 表格和质量指标中仍有可直接修正的错误

**P1-6。**

### A. EC.4 的 Monolithic “Cert <4s”列不可能正确

**定位：PDF 第 34 页，Table EC.3。**

表中 Monolithic：

- Primary：91.3%；
- Mixed：99.0%。

它们恰好等于交付率。

若 Primary 真有 91.3% 的运行在 4 秒内认证，则 30 秒截尾均值至多为：

$$
0.913(4)+0.087(30)\approx6.26\text{s}.
$$

但实际均值约为 9.84 秒。

Mixed 同样得到最多约 4.26 秒，与实际 7.02 秒矛盾。

最小修补：

- 从真实 $T_{\rm stat}$ 重算 <4s；或
- 该列对 Monolithic 标为 N/A。

如果该指标原本是“首次 update 前认证”，对没有 update 的臂就不能把它重标成“四秒前认证”。动态臂的 64.2% / 68.1% 不因此自动失效。

### B. “1% 比 5% 更严格”比较了不同量纲

**定位：第 21 页，Mechanism 1。**

- 1%：目标值误差容忍度；
- 5%：跨任务 retention failure 概率。

不能把“所有观测解 gap ≤1%”称为比“5% mis-pruning allowance”更严格。

应分别报告：

1. 1152/1152 个已执行 YA 运行的参考下界质量审计；
2. ID 下的名义 retention 风险；
3. OOD 上的经验质量，不恢复 ID 共形保证。

并把 $(U-L_{\rm ref})/L_{\rm ref}$ 称为**基于参考下界的质量上界**，不要称精确真实 gap。

### C. $N_{\rm BE}$ 不能同时被称为“已计入全部档案成本”和“sunk archive”

当前 334、346 等数字使用了完整的每档案离线秒数。这是一个明确、可复算的成本口径，但不是纯 sunk-archive 口径。

建议区分：

$$
N_{\rm BE}^{\rm full}
=
\left\lceil
\frac{C_{\rm archive}+C_{\rm fit/cal}}
{\bar Y_{\rm cold}-\bar Y_{\rm method}}
\right\rceil,
$$

和

$$
N_{\rm BE}^{\rm incremental}
=
\left\lceil
\frac{C_{\rm new\ work}}
{\bar Y_{\rm cold}-\bar Y_{\rm method}}
\right\rceil.
$$

若历史解已完全沉没，就不能仍把全部历史求解成本放入 incremental 分子。

另外，NN 在形式上只需要可行历史解，并不意味着可以换成廉价、较差的历史解后，继续沿用当前 5.414 秒的性能和 334 的 break-even。**认证合法性与检索性能必须分开。**

Table 3 的 Neural-60 交付率也建议直接写 99.7%，避免主表显示 100%，脚注再解释其未达到支配门槛。

---

## 3.4 统计结论总体诚实，但几个标题与概括仍越界

**P1-7。**

### 应保留的部分

当前正文已经正确做到：

- 主检验单位是 target，而不是把四次 archive 评估当独立样本；
- 推断条件于四个已实现外层档案；
- 三个原始 superiority hypotheses 全部未确认；
- YA–NN 对比明确标为 exploratory；
- OOD 的 ID 共形统计证书标为 N/A。

这些不应被重新包装或修改。

### 必须校准的部分

**第一，未检出差异不是等价。**

按当前 addendum 的同一 Welch–Satterthwaite 口径：

$$
\widehat\Delta
=
\bar Y_{\rm NN}-\bar Y_{\rm YA}
=
0.2703\text{s},
$$

$$
{\rm SE}=0.3504,\qquad
\nu=118.7,\qquad
p_{\rm two-sided}=0.4419.
$$

相应 95% 区间约为：

$$
\boxed{[-0.4235,\ 0.9641]\text{s}.}
$$

建议摘要写“没有检出池化差异”，不要写成已经确立的等价。两个 regime 的方向相反，也应保留。

**第二，H1–H3 是 Dynamic 的 superiority family。**

第 19 页 §6.1 标题与第 27 页结论将其概括为“Dynamic and Neural superiority hypotheses”不准确。神经方法与检索的比较是另一组经验结果，不能写成原先就预注册了一整组 neural superiority 检验。

**第三，神经失败只限于实际冻结的实现与资源条件。**

可说当前 CFM、当前训练档案、当前特征和 CPU 预算下，检索表现更好；不应上升为“非参数方法普遍支配神经生成”。

**第四，Round-9 是后续预注册开发诊断，不是新的确认性胜利。**

四格硬停提高了研究可信度，但不把后验提出的全部机制解释变成已确认因果结论。

---

## 3.5 与三篇近邻和 Paper 1 的区分度

**P1-8。**

### Clarke–Stellato，ICML 2026：对象不同，但同风险竞争价值仍未回答

该文从 solver state 预测真实 optimality gap，再用 conformal calibration 决定提前停止；官方版本已发表于 ICML 2026。[proceedings.mlr.press](https://proceedings.mlr.press/v306/clarke26a.html?utm_source=chatgpt.com)

可成立的区别是：

| 项目 | Clarke–Stellato | 本稿 |
| --- | --- | --- |
| 校准对象 | 求解过程中的停止判断 | 搜索前的近优集合保留域 |
| 主要操作 | 提前停止完整域求解 | 限制搜索域，再传递受限界 |
| 计算误差问题 | solver-state gap prediction | 合法但可能不紧的离线见证上界 |
| generator 是否必要 | 否 | retention 保证也不依赖 generator 成功 |

但正文第 7 页称现有实验直接揭示 conformal stopping、conformal localization 与 deterministic certification 的三方竞争边界，过强。

**本稿没有运行同风险的完整域 conformal stopping。**当前只识别了 localization 与确定性完整域策略的比较。

最小替换：

> 当前证据识别了一个确定性完整域认证仍具有竞争力的区域；局部化相对于同风险完整域统计停止的增量价值尚未得到比较。

这不是要求现在追加集群实验。它是要求论文承认尚未回答的核心竞争问题。

### Cheng–Basu，ICML 2026：应当约束本稿解释，而非替本稿背书

该文分别证明了：局部 LP-bound 改善指标可能与整体树规模错位，root cut RHS 的微小扰动可能改变最小树规模，branching score 与 tie-breaking 的微小差异也可能造成指数级树规模差异。[proceedings.mlr.press](https://proceedings.mlr.press/v306/cheng26a.html?utm_source=chatgpt.com)

稿件应精确区分 cut RHS 扰动和 branching score 扰动。

更重要的是：这篇文献强化了对本稿的限制——**配置数减少、某个 LP 最优点被切掉，都不是树规模或运行时间改善的充分证据。**

此外，本稿的 calibrated localization 可以删除原模型可行整数点；它不是传统意义上保留全部原可行整数点的 valid inequality。两类“cut”不能混用。

### Maragno et al.，OR 2025：问题不同，不宜制造一个并不存在的保证优势

该文学习未知约束和目标关系，将学习模型嵌入 MIO，并使用数据凸包 trust region 和 ensemble 处理外推及模型稳健性。在线发表时间为 2023 年，正式卷期为 OR 73(2), 2025。[Operations Research](https://pubsonline.informs.org/doi/10.1287/opre.2021.0707?utm_source=chatgpt.com)

真正区别是：

- **Maragno：模型中的部分关系未知，需要从数据学习。**
- **本稿 Track A：原模型已知，学习的限制用于减少搜索工作，并保留至少一个近优点。**

Table 1 应改为比较“学习对象／操作机制／正式保证”，不要将 learned-constraint fidelity、ensemble robustness 与本稿 retention probability 填进同一种保证栏，形成表面上的全面优越性。

### Paper 1：独立性边界基本成立，最大问题已经转向 Paper 2 自身的贡献重量

Paper 1 的核心是公开摘要、有限样本认证通过概率、CA-TS / Cascade KG、独立终端检验和可选档案先验；Paper 2 当前可独立主张的是跨任务近优集合保留、已知 MILP 上的搜索限制、受限与全局下界语义，以及不精确见证的保守校准。

这个边界足以形成两篇不同的问题定义。**目前最强拒稿理由已经不是 LPU。**

仍要守住四条线：

1. $\psi(x)$、DCT 模板、谱先验、Mallows 收缩和认证纪律，不能重新作为 Paper 2 的原创贡献收费。
2. Track B 的八任务结果不能称作完整 Paper 1 残余确认。当前第 25 页已经诚实披露：它使用 single-slot Gaussian-margin prototype，并未完整比较 multi-slot Cascade KG 与 archive-free CA-TS。
3. Track A 的“确定性全局证书”针对声明的有限场景 MILP，不自动变成底层随机系统的分布外或总体期望保证。
4. 参考文献中的 “under double-anonymous review” 必须符合实际投稿状态；若仍待投，就不能这样写。

还有一个历史数值表述应纠正：**Paper 1 正文 Table 5 的 $+0.012$ SD 是 CA-TS 与 Cascade KG 的差额，不是被单独识别的档案先验净效应。**同表 $+0.572$ SD 是 full-pool cKG 下 raw-to-summary 的表示效应。不能继续将二者当作两个已经干净分离的“迁移贡献”和“摘要贡献”。Paper 1 正文

---

# 4. 最高杠杆升级路径：零新增集群求解

## 4.1 先确定论文能够承担的主问题

建议把核心问题收敛为：

> **在重复求解已知混合整数模型时，如何用不精确离线见证构造合法的近优保留域；这种局部化在什么结构和服务要求下，能够提供检索暖启动之外的价值？**

可采用标题方向：

> **Set-Level Localization in Repeated Mixed-Integer Optimization: Guarantees and Limits**

动态与神经生成继续保留为预注册实验臂和未确认机制。它们目前不适合继续占据标题和贡献清单的中心位置。

正文应有两条清晰论证链：

- **数学链：**不精确见证 → 保留事件 → 带作用域的质量证书；
- **实证链：**聚合局部化有真实收益 → 简单检索提供强竞争 → 动态增量未确认 → 原生困难度扩张按规则停止。

当前“four foundational theorems + unified framework + structural root cause”比证据承担得更多。

---

## 4.2 理论升级一：任意时刻的保守见证细化

Theorem 1 的支配论证可以直接扩展为一个有用推论。

对可数个离线计算阶段 $t$，若始终有：

$$
\overline S_i(t)\ge S_i^\star,
\qquad
q_t=\overline S_{(k)}(t),
$$

则路径上：

$$
q_t\ge q^\star=S^\star_{(k)}
\quad\forall t.
$$

因此：

$$
\Pr\!\left\{
\forall t,\,
X_{r_{\rm cut}}(C_{\rm new})
\cap R_{q_t}(C_{\rm new})
\neq\varnothing
\;\middle|\;
\mathcal H_{\rm trn}
\right\}
\ge1-\delta_{\rm cut}.
$$

这意味着：

- 可以根据当前校准结果自适应分配见证求解预算；
- 可以在任意数据依赖的离线时刻停止；
- 可以保留多个合法算法中的最佳见证；
- 不需要为每次 refinement 再分配覆盖风险。

其适用前提仍然是**同一个被冻结的理想 scorer**。

进一步的 OR 问题是：如何分配总离线预算以降低第 $k$ 个上界，而非平均改善所有任务。对给定目标阈值 $q_0$：

$$
\overline S_{(k)}\le q_0
\iff
\sum_i\mathbf 1\{\overline S_i\le q_0\}\ge k.
$$

这可以形成有实际运筹含义的校准计算分配问题。但分配算法的最优性、近似比或下界尚需真正证明，不能仅将问题写出来就算新增定理贡献。

---

## 4.3 理论升级二：保留带作用域的历史统计证据

这是比“扩域后所有旧 bound 都必须删除”更精确的结论。

假设每个已执行域都包含初始保留域：

$$
R^{(k)}\supseteq R^{(0)}.
$$

在同一个 $E_{\rm ret}$ 上，每个合法、保留原域标签的下界都有：

$$
L^{(k)}(s)
\le z^\star_{R^{(k)}}
\le (1+r_{\rm cut})z^\star.
$$

因此定义：

$$
\boxed{
\underline L_{\rm stat}(t)
=
\max_{k,s\le t}
\frac{L^{(k)}(s)}{1+r_{\rm cut}}.
}
$$

则它在同一个 retention event 上，对所有时刻同时满足：

$$
\underline L_{\rm stat}(t)\le z^\star.
$$

任意原模型可行 $U_t$ 满足

$$
U_t\le(1+r_{\rm target})\underline L_{\rm stat}(t)
$$

即可发出统计质量证书。

同时另存：

$$
\underline L_{\rm det}(t)=\max_{s\le t}L_{\rm full}(s),
$$

只有依赖此全域下界的 crossing 才称为确定性全局证书。

这条结果清楚地区分：

- 旧下界不再是扩张域的确定性 dual；
- 旧下界仍是带原始域标签的统计质量证据。

**现有代码丢弃旧界是保守、合法的实现，不需要撤销旧实验。**若从现有 callback 日志重算新规则的 crossing，只能标为事后证书规则分析，不能替换冻结 Phase 1B 主结果，也不能称为已经执行过的新算法加速。

---

## 4.4 理论升级三：让几何定理对应真实实现

### A. 用真实 pair interval 与 total-cardinality 计数

对第 $k$ 个 disjoint pair，令：

$$
n_{ks}
=
\#\{(y_i,y_j)\text{ 满足实际坐标和 pair 限制，且 }y_i+y_j=s\},
$$

其中 $s\in\{0,1,2\}$。定义：

$$
P_k(t)=n_{k0}+n_{k1}t+n_{k2}t^2.
$$

若总开度为 $L\le\sum_j y_j\le U$，则：

$$
\boxed{
|R_{\rm binary}|
=
\sum_{h=L}^{U}
[t^h]\prod_{k=1}^{m}P_k(t).
}
$$

这能处理当前真正可能出现的：

- pair 允许 $\{0,1\}$；
- pair 允许 $\{1,2\}$；
- pair 行不限制；
- total-cardinality 提供主要约束；
- 坐标固定和闭包扩大。

**你们已经实现了对应的一维动态规划**：`explicit_cuts.py:1540` 的 _count_feasible_binary_patterns。因此，最高杠杆的动作是把论文理论与既有实现对齐，而不是把一个八档案均不满足的理想特例放在中心。[计数实现](https://github.com/erzhu419/KG_op/blob/ca501c2df8779d112fb942dc7fede08f56e353ca/Bidirectional_Meta_Pruner/src/stalactite/explicit_cuts.py)

这里计的是几何候选数，不是原 MILP 可行点数，也不是 B&B 时间复杂度。生成函数和动态规划本身也不应被声称为新的组合算法。

### B. 若要保留 one-open 定理，必须从经济条件推出

例如，在一个明确限定的可分离替代簇模型中：

- 每对设施只服务自己的客户簇；
- 任一设施容量足以覆盖该簇所有场景需求；
- 两设施单位运输成本相同为 $c_k$；
- 开设费为 $F_k>0$；
- 未满足需求惩罚为 $\pi_k>c_k$。

则每簇零开、一开、双开的最优成本分别为：

$$
\pi_k\mathbb E D_k,\qquad
F_k+c_k\mathbb E D_k,\qquad
2F_k+c_k\mathbb E D_k.
$$

若

$$
(\pi_k-c_k)\mathbb ED_k>F_k,
$$

一开最优；结构违例的成本增量至少为：

$$
\Delta_k
=
\min\left\{
F_k,\,
(\pi_k-c_k)\mathbb ED_k-F_k
\right\}>0.
$$

于是

$$
r_{\rm cut}z^\star<\min_k\Delta_k
$$

才推出所有近优解每对一开。

这个结果清楚展示了经济 margin 与 $r_{\rm cut}$、规模的关系。随后才能研究跨簇运输、连续扩容、非对称成本和耦合容量如何改变 margin。**不能将这个限定模型当成当前 CFLP 已满足的事实。**

---

## 4.5 只做三类既有记录派生分析

| 派生分析 | 要回答的问题 | 严格边界 |
| --- | --- | --- |
| NN 首次证书时的 $U,L,$ node count、时间 | 实际有多少运行在 root 闭合？ | 未保存字段就承认未测量 |
| YA 实际整数域计数、pair 与 total 行作用 | 实测几何到底削减了什么？ | 几何分析不等于运行时间因果分解 |
| 各 epoch 的有效求解时间与 bound 进展 | 动态劣势与调度、准备、重启如何对应？ | 不能把相关性写成全部损失的唯一原因 |

同时修正 EC.3 的列、补上 YA–NN 的区间，并把所有比较标清：

- 原始确认；
- 冻结数据上的探索性对比；
- 后续开发诊断；
- 事后机制分析。

这些动作无需重新调用科学求解器。

---

## 4.6 结构与表达的直接修改

建议按以下顺序重写：

1. **引言：**提出“局部化是否增加检索之外的价值”，删除对整片文献“经常混淆保证／使用弱基线”的无证据泛化。
2. **相关工作：**按学习对象、操作、保证区分三篇近邻；明确同风险 stopping 尚未比较。
3. **理论：**Theorem 1 与修正后的证书传递为主；几何计数、成本恒等式、$B_0$ 最小值性质分别按贡献重量降级。
4. **方法：**保持与实际冻结代码一致，明确原始 score 域、整数闭包、非空闭包之间的包含关系。
5. **实验：**先报告三个主假设未确认，再报告 YA 与 NN 的真实竞争格局。
6. **诊断：**Round-9 作为未找到目标机制区的硬停结果；Track B/C 保留为小样本边界诊断。
7. **讨论：**给出适用条件和未识别问题，删除普遍的 root-certification 与 sub-1% branching 定律。

摘要目前约 334 个空白分词，信息负担很重。建议压到约 200–220 词，聚焦一个数学贡献、一组确认结果和一个适用边界；这是一项编辑建议，不是我已核验的 OR 字数硬门槛。

AI disclosure 中“所有定理和证明直接对照实验账本验证”的说法也应拆开：数学证明通过数学核验，实验结果通过账本与代码复核。实验账本不能验证一般定理。

### OR 路线的最终判断

完成上述修改，可以使稿件显著更准确，也能保住已有研究中最有价值的部分：

- 合法上界见证允许不对称离线计算；
- retention、discovery 与不同层级证书的清晰分离；
- restart-matched static control 揭示的动态归因问题；
- 真实、透明且按规则停止的负确认结果。

**但如果修订后仍只有短篇支配证明、条件几何计数、成本恒等式和单族性能排名，OR 的原创性拒稿风险仍然很高。**

下一步应是一次限于数学与稿件的实质修订。若无法形成更强的结构结果或具有独立方法价值的校准计算问题，应调整投稿定位；现有证据不支持继续通过寻找更有利的第五个实例格来挽救 OR 叙事。

---

# 5. 结构化收敛裁决

以下 goal_achieved 指 **“达到 OR 投稿就绪、核心论证闭环”**；本次审阅本身已经完成。`new_direction_proposed: false` 表示不另开实验赛道或集群扩张，理论与稿件重构仍然必要。

YAML

`verdict: needs_major_theoretical_and_claim_revision
audit_completed: true
audited_commit: ca501c2df8779d112fb942dc7fede08f56e353ca
manuscript: main_round0.pdf
or_submission_ready: false

p0_count: 2
p1_count: 8

new_direction_proposed: false
theoretical_reconstruction_required: true
new_cluster_computation_authorized: false
round9_hard_stop_preserved: true
frozen_phase1b_conclusions_preserved: true

disagreement_status: unresolved_with_current_mathematical_and_mechanistic_claims
goal_scope: OR_submission_readiness_and_core_argument_closure
goal_achieved: false

p0_items:
  - id: P0-1
    issue: "Theorem 2 的无条件指数缩减比例缺少 Y 自身半径条件，存在 YA 域反而更大的反例。"
    anchors:
      - "PDF p.11, Theorem 2(a)"
      - "PDF p.9, Figure 1 caption"
      - "PDF p.31/ec2, EC.1.2"
      - "03_theory_and_contracts.tex:78,82"
      - "09_electronic_companion.tex:56"
    minimum_fix: "补齐半径、非空和总基数条件；明确原始几何计数与边际 retention 的区别；理想特例降为条件命题。"

  - id: P0-2
    issue: "Theorem 4(a) 将错误证书概率界误写成至少 1-delta 的合格解交付概率。"
    anchors:
      - "PDF p.13, Theorem 4(a)"
      - "PDF p.32/ec3, EC.1.4(a)"
      - "03_theory_and_contracts.tex:118"
      - "09_electronic_companion.tex:91"
    minimum_fix: "改为 P(delivery AND incorrect quality) <= delta_cut；交付率与交付条件下错误率分别处理。"

p1_items:
  - id: P1-1
    issue: "Theorem 1 的可测性与随机化条件需明确；引言关于 tie-breaking 必然破坏交换性或完全退化的二分不成立。"
    anchors:
      - "PDF p.3, Introduction"
      - "PDF pp.9-10, Section 3.2 and Theorem 1"
      - "PDF p.30/ec1, EC.1.1"
    minimum_fix: "补 S_star 可测与完整概率空间；保留保守上界支配证明；将 tie-breaking 主张限定为效率问题。"

  - id: P1-2
    issue: "Theorem 3 对 kappa=rho 的边界结论错误，且 Wald 使用条件与实验适用范围未充分写清。"
    anchors:
      - "PDF p.12, Theorem 3(b)"
      - "PDF pp.31-32/ec2-ec3, EC.1.3"
    minimum_fix: "区分 kappa<rho、kappa=rho<1、kappa=rho=1；补联合 trial 假设；限定为平稳首次命中成本命题。"

  - id: P1-3
    issue: "Theorem 4 混淆旧域 dual 的作用域失效与统计证据失效；B0 比较对象和自适应随机验证条件需精确化。"
    anchors:
      - "PDF p.13, Theorem 4(b)-(c)"
      - "PDF p.32/ec3, EC.1.4(b)-(c)"
    minimum_fix: "区分确定性 dual 与带域标签的统计证据；B0 绑定实际执行分支；明确逐次验证有效性和风险合成。"

  - id: P1-4
    issue: "全部八档案的实际 pair 半径大于 1，均不满足 Theorem 2，却将 YA 收益归因为该定理的 one-open 机制。"
    anchors:
      - "PDF p.21, Section 6.3 Mechanism 1"
      - "PDF p.33/ec4, Table EC.1"
      - "PDF pp.23-25, Section 7.1 and Table 5"
    minimum_fix: "删除已确认 4^m-to-2^m 机制的解释；使用实际 pair 区间与 total-cardinality 几何；承认组成部分贡献未被因果分离。"

  - id: P1-5
    issue: "LP-tightness 被过度解释为自动根节点认证、零 primal-dual 分离及所有重分枝位于 sub-1% 尾段。"
    anchors:
      - "PDF p.2, Abstract"
      - "PDF pp.23-24, Section 7.1 and Figure 4"
      - "PDF p.26, Section 7.3 guideline 1"
      - "PDF p.27, Conclusion"
    minimum_fix: "加入 incumbent 精度与时间可用性条件；承认 G1 非零分离；无节点轨迹证据时删除 root 和 strictly-tail 断言。"

  - id: P1-6
    issue: "EC.3 Monolithic 四秒前认证率错误；质量容忍度与失败概率混比；参考 gap 和 N_BE 成本口径需校准。"
    anchors:
      - "PDF p.34/ec5, Table EC.3"
      - "PDF p.20, Table 3"
      - "PDF p.21, Section 6.3 Mechanisms 1-2"
    minimum_fix: "零重算更正时间列；分开误差与风险；标明参考下界 gap；区分完整离线成本与沉没档案增量成本。"

  - id: P1-7
    issue: "未检出差异的表述、神经泛化结论和原始确认假设标签仍有越界。"
    anchors:
      - "PDF pp.2-5, Abstract and Introduction"
      - "PDF pp.18-22, Sections 5.3 and 6"
      - "PDF p.27, Conclusion"
    minimum_fix: "补 YA-NN 区间；不宣称等价；H1-H3 限于 Dynamic；将神经结果限定于冻结实现与预算。"

  - id: P1-8
    issue: "与同风险 conformal stopping 的竞争价值未识别；文献比较与 Paper 1 边界需要更准确；贡献重量仍不足。"
    anchors:
      - "PDF pp.3-7, Sections 1-2 and Table 1"
      - "PDF p.25, Section 7.2"
      - "PDF p.27, Section 8"
      - "PDF p.28, Companion-paper reference"
    minimum_fix: "明确未比较的竞争问题；按学习对象区分近邻；不把 Track B prototype 当完整前作残余确认；重构主理论与贡献清单。"

next_action: "零新增科学求解：先修复两项 P0 和八组 P1，完成作用域证书、保守见证细化与真实聚合几何的数学重构，再复审 OR 投稿就绪性。"`
