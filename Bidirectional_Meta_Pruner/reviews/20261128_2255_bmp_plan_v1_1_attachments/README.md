# Bidirectional Meta-Pruner（钟乳石–石笋双向通用剪枝器）研究启动包

> **创建日期**：2026-11-28  
> **定位**：Paper 2 / 长期主线研究规划目录（**完全独立于已封板待投的 Paper 1** `SC-OLH-KG/` 与 `OR_Submission_GP_FTA_Final_20261120/`）

---

## 一、核心构想一句话

面向“**求解极难、但验证相对容易/可控（Hard to solve, easy/tractable to verify）**”的大规模参数化优化与随机仿真优化问题族，与其试图在大空间里硬构造全局精确代理模型，不如利用大类问题的**元先验（Meta-Prior）**与历史源域数据构造一个**双向夹击的通用剪枝器**：

1. **钟乳石（Stalactite，自上而下砍空间）**：借助跨实例元表示（商空间压缩）、结构性先验与共形/PAC 校准的统计割平面，从全空间 $\mathcal{X}_t$ 快速、安全地剔除高概率次优或不可认证的大片区域，得到缩减核 $\mathcal{R}_{\mathrm{cut}}(c_t) \subset \mathcal{X}_t$；
2. **石笋（Stalagmite，自下而上长解域）**：从历史或当前已验证的最优/精英解 $\{x_m^\star\}$ 出发，显式归纳解与实例上下文 $c_m$ 之间的函数规律 $x = G_\theta(z; c_t)$，生成式地扩张出一个高概率含最优解的低维条件流形 $\mathcal{M}_{\mathrm{gen}}(c_t)$；
3. **钟乳柱汇合（Verification-Driven Rendezvous）**：由验证器反馈实时驱动两端——新验证通过的优解同时向下收紧剪枝界、向上生长局部流形；验证失败或分布偏移（OOD）检测触发安全退火与局部排除割平面，从而在分布内打破维度灾难、在分布外防止负迁移。

---

## 二、目录结构与阅读顺序

| 文件 | 内容定位 | 核心产出 |
|---|---|---|
| [`01_literature_survey.md`](01_literature_survey.md) | 2019–2026 前沿文献系统调研 | 4 大技术流派梳理、已核实核心文献表、竞品对比矩阵与精确“真空白”论证 |
| [`02_problem_formulation_and_theory.md`](02_problem_formulation_and_theory.md) | 数学建模与理论蓝图（**v1.1 加固版**） | 显式可投影几何钟乳石（零拒绝采样）、双模式 Theorem 1、双轴互补 Theorem 2、双触发 OOD 外扩与 `L1` vs. `L2` 理论交叉 |
| [`03_research_plan_and_experiments.md`](03_research_plan_and_experiments.md) | 完整执行计划与实验设计（**v1.1 两阶段漏斗**） | 阶段 I 全赛道/全石笋/全 $M$ 快速诊断相图 + Kill Gate $\to$ 阶段 II *Operations Research* 正刊聚焦收敛 |
| [`04_open_questions_and_decisions.md`](04_open_questions_and_decisions.md) | 顶层路线决策记录（**Locked v1.1**） | 已敲定「A+B+纯黑箱全测、`L1`+`L2-Analytic`+`L2-Neural` 全测、$M$ 不锁死做双模式校准扫描、直冲 *OR*」 |
| [`05_phase0_1_architecture_spec.md`](05_phase0_1_architecture_spec.md) | 模块化代码架构与 Phase 0–1 规格书（**v1.1**） | 变维统一 `StructuredContext` 接口、8 臂诊断漏斗、5 大机制指标与 `scheduleurm` 集群对接规范 |

---

## 三、与 Paper 1（*Certification-Aligned Search*）的边界与承接关系

- **零干扰原则**：Paper 1（`OR_Submission_GP_FTA_Final_20261120/`）已达到可直投 *Operations Research* 状态，本目录所有后续调研、原型代码与实验均与 Paper 1 严格隔离。
- **科学承接关系**：
  - Paper 1 已经攻克了**商空间元表示 $\psi$（`+0.572` SD）** 与 **随机验证侧数学割平面（Theorem 1 认证内缩 `+0.159` SD + Theorem 2 等预算多槽级联 `+0.124`～`+0.201` SD）**；
  - 同时，Paper 1 诚实暴露了一个极具研究价值的事实：**静态历史档案模板（初级石笋）在 86 任务总池上相对无档案 `CA-TS` 仅带来 `+0.012` SD（$p=0.830$），在分布偏移场景下甚至存在负迁移风险**。
  - 本项目直接从 Paper 1 的实证天花板出发，回答更深一层的问题：**如何把“自上而下带概率保证的元割平面”与“自下而上可在线生长且抗偏移的解流形生成器”闭环结合，实现可证明的双向复杂度压缩？**
