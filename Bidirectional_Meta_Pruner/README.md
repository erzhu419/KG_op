# Bidirectional Meta-Pruner（钟乳石–石笋双向元剪枝器）研究启动包（v1.2.2）

> **版本**：v1.2.2（已吸收 2026-11-28/29 ChatGPT 6 Pro 四轮数学、Paper 1 独立性与真实源码审查的全部核心修正；G0 契约代码硬化与 48 实例原生难度 Pilot 已落地，正执行 Option-B 18 实例连续扩容配对小扫并进入 Phase 1A）  
> **定位**：Paper 2 独立研究目录（与已封板待投 *Operations Research* 的 Paper 1 `SC-OLH-KG/` 与 `OR_Submission_GP_FTA_Final_20261120/` 保持代码与确认数据严格隔离，并在学术定位上采用**诚实技术继承 + 明确独立核心问题**策略）

---

## 一、中心研究问题与主张边界

面向“**求解代价高、但验证相对可控（Hard to solve, tractable to verify）**”的跨实例参数化运筹与仿真优化族，本文研究的新增映射对象是：
$$
C \longmapsto \big(R(C),\, Q(\cdot \mid C)\big),
$$
核心研究问题为：

> **在承认并固定已有公开运营摘要与单任务认证后端的前提下，由历史解诱导的统计局部化区域（钟乳石：任务级集合 $\varepsilon_{\mathrm{opt}}$-近优保留区域 $R(C)$）与直接条件解分布（石笋：参数化解律 / 直接条件 GMM / 条件流匹配 $Q(\cdot\mid C)$）在相同信息、质量、风险和预算条件下何时提供独立互补信息，能在计入全部离线训练/校准/见证构造与在线生成/投影/修复/子求解/验证成本后实质降低求解成本；当互补消失或任务发生分布偏移时，能够提供何种可审计的恢复与基线预算保护？**

### 严格分离的四个保证对象（使用无碰撞符号 $\varepsilon_{\mathrm{opt}}, \kappa, \eta_B$）

1. **保留（Retention）**：剪枝区域是否以规定概率保留指定参考解或至少一个 $\varepsilon_{\mathrm{opt}}$-近优解（$\delta_{\mathrm{cut}}$；若做 PAC/RCPS 另列 $\beta_{\mathrm{cal}}$）；
2. **找到（Discovery）**：有限预算搜索算法是否实际命中并输出高质量可行解；
3. **认证（Certification）**：控制错误认证事件 $E_{\mathrm{FC}} = \{\text{被声明认证通过的候选实际违约}\}$ 的概率 $\Pr(E_{\mathrm{FC}}) \le \delta_{\mathrm{verify}}$（四态部署输出：`DEPLOY_CERTIFIED / DEPLOY_KNOWN_SAFE / ABSTAIN / DEPLOY_UNCERTIFIED_OVERRIDE`；学习与基线分支共享 $\sum_{b,j}\delta_{b,j} \le \delta_{\mathrm{verify}}$）；
4. **恢复（Recovery）**：在源先验失配或分布偏移（含隐藏外部谷底）下，是否仍保留真正全域访问权或确定性协议下的独立基线预算保护（$B_0 = \lfloor \eta_B B \rfloor$）。

---

## 二、目录结构与阅读顺序（v1.2.1）

| 文件 | 内容定位 | v1.2.1 核心内容 |
|---|---|---|
| [`01_literature_survey.md`](01_literature_survey.md) | 2019–2026 前沿文献调研 | 覆盖 6 篇 2025–2026 直接近邻与诚实的 Paper 1 技术继承对照（按“保证对象 × 信息权限 × 成本耦合 × 恢复契约”对比） |
| [`02_problem_formulation_and_theory.md`](02_problem_formulation_and_theory.md) | 数学建模与四大基础契约（Theorem 1′–4′） | 修正 P0-1..P0-7：内子集 $K_i(\varepsilon_{\mathrm{opt}})$ 见证上界 $\overline{S}_i$、联合阈值 $q_b=a_b\hat{q}, q_c=a_c\hat{q}$、一般全成本比 $\frac{\rho(c_R+\overline{c}_{V\mid R})}{\kappa(c_G+\overline{c}_V)}$ 与拒绝采样双条件、$E_{\mathrm{FC}}$ 与共享风险账本、确定性 $B_0$ 作用域 |
| [`03_research_plan_and_experiments.md`](03_research_plan_and_experiments.md) | 两阶段漏斗计划与定量 Kill Gates | 统一 6 类 Track S 反例 ID、完整 Paper 1 暴露数据排除清单、Track B 冻结前作后端残余归因表、档案双口径公平比较、12 设施 `highspy` 7 项 profiling 与 G0–G5 |
| [`04_open_questions_and_decisions.md`](04_open_questions_and_decisions.md) | 顶层战略决策记录（Locked v1.2.1） | 保留 S/A/B/C 全测、`L1`+`L2-Analytic`+`L2-Neural` 全测、$M \in \{8,20,50,120\}$ 扫描、直冲 *OR*；诚实技术继承定位与投稿贡献披露矩阵承诺 |
| [`05_phase0_1_architecture_spec.md`](05_phase0_1_architecture_spec.md) | 工程接口与 Phase 0–1 规格书（待执行核验） | 明确继承模块 vs. 新增模块、7 种 `SamplingSemantics`、4 态 `VerificationResult` 与 `DeploymentOutcome`、`MetricAvailability`、完整 `TruthRecord` 与 9 项成本账本 |
| [`reviews/`](reviews/) | 外部审稿档案 | 首轮 GPT-6 Pro 审查（v1.1 $\to$ v1.2）及第二轮基于 Paper 1 真实文稿/源码的独立性与 v1.2.1 复核报告 |
| [`workflow/ROADMAP.md`](workflow/ROADMAP.md) | 研发执行北极星 | 实时追踪 Phase 0–4 里程碑、门禁证据与实验账本 |

---

## 三、与 Paper 1（*Certification-Aligned Search*）的真实技术继承与独立科学界限

遵循 INFORMS / *Operations Research* 出版伦理要求，本项目**放弃“与 Paper 1 在各方面严格正交”或“Paper 1 仅使用静态模板”等不准确表述**，明确定位为：**具有清晰技术继承关系、但解决不同核心问题的独立研究**。

1. **必须诚实承认 Paper 1 已经包含的能力与实证事实**（依据 Paper 1 30 页主稿、27 页电子附录及源码）：
   - Paper 1 不仅建立了单任务有限样本认证理论（$O(K^{-1/2})$ 边界失配、多槽级联对抗认知风险相变、路径等价早停 FWER 安全），而且在算法系统中**已经包含**：公开运营摘要 $\psi_C(x)$、逆占有率去偏与 8 个正交响应谱模态、$r_{\mathrm{dct}}=12$ 跨维 DCT-II 暖启动模板、目标精英候选池、目标残差驱动的 Mallows $\eta$ 收缩及源模板在线释放（172 条流中有 145 条在首次自适应查询前即触发释放）、以及源档案回本分析 $N_{\mathrm{BE}}$（EC Table EC.27，$B_{\mathrm{src}}=1428$，Staffing 相对同摘要 `CA-TS` 的 full break-even 为 11 个任务）。
   - Paper 1 Table 4 中 `CA-TS` 与 `warm Cascade KG` 的 `0.0123` SD 差异（95% CI `[-0.1014, 0.1260]`, $p=0.830$）是**两个完整配置的对比**，**不代表**“静态档案净效应只有 0.012 SD”或“历史档案已被证伪”；而 Table 5 中 raw$\to$summary 的 `+0.572` SD 则是强烈的**同 $\psi$ 残余增益预警**，意味着 Paper 2 必须在相同公开信息下证明超越完整 Paper 1 的净收益。
2. **Paper 2 的真实新增研究对象与独立发表门槛**：
   - Paper 1 的 8 个谱模态是**响应函数特征**，DCT 模板也不等于完整的上下文条件多峰解分布；Paper 1 中不存在**任务级共形/PAC 集合保留区域 $R(C)$**（以规定概率**至少保留一个预定质量的近优解**，从而对抗多重与对称最优），也不存在**直接条件多峰解分布 $Q(\cdot\mid C)$ 与 $R(C)$ 之间的全成本验证互补理论** $\frac{\mathbb{E} T_{\mathrm{cond}}}{\mathbb{E} T_{\mathrm{gen}}} = \frac{\rho(c_R+\overline{c}_{V\mid R})}{\kappa(c_G+\overline{c}_V)}$ 及**确定性独立基线预算保护**（$B_0 = \lfloor \eta_B B \rfloor$）。
   - **Track A（二元开厂 + 连续扩容 + 连续 LP recourse 两阶段随机选址）** 在数学结构上显著区别于 Paper 1 的连续容量 joint-stockout 仿真，是建立独立 OR 科学重量的重要入口；**Track B** 将完整 Paper 1（`CA-TS` + 完整 `warm Cascade KG` + 匹配二项 Model B 似然）作为强基线并增设“冻结前作后端的残余贡献对照表”，排除 Paper 1 全部已触碰数据池，投稿时主动提交 Paper 1 关联稿与一页《继承与新增贡献对照矩阵》。
