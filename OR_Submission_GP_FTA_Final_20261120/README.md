# Operations Research 评审包（可投稿收敛版）

*Certification-Aligned Search for Chance-Constrained Simulation Optimization*

[Claude 审稿逐条回复](response_to_claude_round14.md) · [匿名主稿](upload/manuscript.pdf) · [电子附录](upload/electronic_companion.pdf) · [匿名代码与数据](upload/code_and_data.zip)

主稿共 33 页（PDF 摘要 190 词，零未展开缩写），扣除第 27–29 页共 3 页参考文献后为 **30 页非参考文献页**（严格满足 *Operations Research* 非参考文献页 $\le 30$ 页上限：第 1–26 页为正文与图 1，第 27–29 页为参考文献，第 30–33 页按期刊规范集中排布后置主表 `Tables 1–8`）。电子附录共 33 页（含 Plan B 新增的 `Table EC.10` `FACSIZE-Ext` 五臂归因与搜索诊断表）。全稿共 66 页，编译零错误、零未定义引用、零 `Overfull \hbox`。稿件按 *Operations Research* 常规论文的 Simulation 方向双盲规范准备。[OR 作者指南](https://pubsonline.informs.org/page/opre/submission-guidelines)

| 读者要查的问题 | 依据 |
| --- | --- |
| 同摘要轻量后端（`CA-TS`）、热启动内部对照（`Latent NEI`）、多槽 `Cascade KG` 与定理 1 收紧阈值基线（$\alpha' \in \{0.0149, 1/112\}$）的对比与归因 | [收紧阈值边际 KG 344 单元实证](../SC-OLH-KG/paper_artifacts/tightened_marginal_kg_baseline/summary.json) · [Plan B B2 设施选址五臂归因与停滞遥测](../SC-OLH-KG/paper_artifacts/v2_or_plan_b_facsize_diagnostics_v1/summary.json) · [Latent NEI 取证报告](../SC-OLH-KG/workflow/03_diagnosis/plan_b_latent_nei_forensics.md) |
| 统一架构、四大数学定理（认证代价与小样本有限-$K$ 桥接、两槽级联相对单槽的有限预算充要阈值与渐近主导、无筛选一致性、验证律族错误率控制与逐路径截尾）及完整证明 | [统一框架与算法](../SC-OLH-KG/manuscript_v2_or/sections/04_tempered_hvd_vkg.tex) · [数学理论](../SC-OLH-KG/manuscript_v2_or/sections/05_theory.tex) · [电子附录证明与 28 条后备救援逐流明细](../SC-OLH-KG/manuscript_v2_or/sections/09_electronic_companion.tex) |
| 同一候选生成器上，公开运营摘要表示与查询规则各贡献多少 | [86 个任务的析因读数](../SC-OLH-KG/paper_artifacts/v2_or_claude14_factorial_v1/factorial_readout.json) |
| 只剩一次查询时，两种规则是否会选不同策略 | [冻结的边界问题与内部对照](../SC-OLH-KG/paper_artifacts/v2_or_boundary_one_query_v1/README.md) |
| 等预算与上限预算下（$K \in \{59,\dots,386\}$），冻结轨迹单槽重放、Plan B 公平单槽重提名（$a_0\ge 0.55$ 无后备折现）及带保护阈值闭环联合设计单槽 KG（$K \in \{253, 260\}$）vs. 三槽级联 | [Plan B B1 公平单槽对照套件](../SC-OLH-KG/paper_artifacts/v2_or_plan_b_fair_single_slot_v1/summary.json) · [等预算 172 流曲线重放](../SC-OLH-KG/paper_artifacts/equal_budget_single_slot_replay/summary.json) · [闭环联合设计单槽 KG](../SC-OLH-KG/paper_artifacts/codesigned_single_slot_equal_budget/summary.json) |
| 第三方原生二值设施模型（`SimOpt FACSIZE-1`）、同候选池同随机流 Model B（Probit-GP）二值链接验证与 9/97 节点高斯–埃尔米特及自适应积分敏感性 | [高斯链接原基线](../SC-OLH-KG/paper_artifacts/v2_or_round14_native/README.md) · [Model B 同候选池主实证](../SC-OLH-KG/paper_artifacts/v2_or_model_b_matched_pool/README.md) · [Model B 早期对照留档](../SC-OLH-KG/paper_artifacts/v2_or_model_b_native_facsize/README.md) |
| 复现当前表图及辨认历史命名 | [匿名复现手册](../SC-OLH-KG/manuscript_v2_or/replication/README_REVIEW.md) |

最终交付文件校验摘要：
- 匿名代码与数据包 [`code_and_data.zip`](upload/code_and_data.zip)：SHA-256 为 `3f7993922581f3aab33dd4f612be93be17499880b0ffa65133991deace68da4a`（`8,342,816` B）；
- 匿名主稿 [`manuscript.pdf`](upload/manuscript.pdf)：SHA-256 为 `b4060c9bf0c27d60a2817f6fd33259b500fddc98192d937d08d688a096e7afe1`（`616,478` B）；
- 电子附录 [`electronic_companion.pdf`](upload/electronic_companion.pdf)：SHA-256 为 `6aa716fea5190cfaaa9a4bededf691c6e0d03ff03ca3e5b55d8f8fa8fe0eb608`（`610,212` B）。

从交付 ZIP 在空白目录独立解压后，**819 个清单条目**全部通过 SHA-256 校验（完整内部导出实验执行快照 `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b` 记录于清单；匿名评审包省略 2 个站点专用集群启动脚本 `run_v2_lean_cluster.py`、`sync_v2_cluster.py`，并对 3 个活跃运行脚本 `campaign_runner.py`、`run_eckg_prefix_audit.py`、`run_p1_diagnostics.py` 中的集群节点名执行匿名化替换——均登记于 `REPLICATION_MANIFEST.json` 的 `report_and_deployment_metadata_adapted_for_review` 字段——得到由 `verify_review_supplement.py` 校验的评审包代码哈希 `review_supplement_python_sha256.prospective_active = 36feb2e88e4d50221fa50cc4015c05c2303eb8682f41feb268fa19f430bb5648`），零作者身份、集群节点名或调度器任务号泄露；29 张 LaTeX 表与 3 幅矢量图逐字节一致重建，`verify_plan_b_readouts.py`（含尺度不变性回归测试 `scale_invariance_regression: PASS`）独立零仿真复算全部 24 项 B1 对比、7 臂 9 项 B2 设施选址对比（含 `rev10` `CA-TS` 与 `Marginal KG` 原始账本）及 300 行步级遥测全部通过。

旧批次、失败及已有费用完整保留。上传目录仅用于送审上传文件核验，作者身份与相关声明见 `author_only/` 私有草稿。
