# GP-FTA 第九轮投前精修定稿包（Operations Research, Simulation Area）

[匿名主稿，34 页（正文不含参考文献严格 30 页）](upload/manuscript.pdf) · [电子附录，17 页](upload/electronic_companion.pdf) · [匿名代码与数据包](upload/code_and_data.zip)

在 100% 原封不动保留 `SC-OLH-KG/v2_or` 密封代码（`fe8df9098424...`）与全部既有科学批次（零新仿真运行）的前提下，本定稿包完成了 `GPT_revise_v8` 的全部 6 项投前统计标注、归因拆分、设计披露、置信区间措辞、附录校对与表格字号升级：
1. **无偏性严格绑定于配对均方误差差值（`Gate SE vs. \widehat{C}_U` vs. `Unbiased Paired \Delta\mathrm{MSE}`）**：显式区分含公共审计参考方差 $\operatorname{Var}(\widehat{C}_U)$ 的单模型水平量 `Gate SE vs. \widehat{C}_U` 与精确消去 $\operatorname{Var}(\widehat{C}_U)$ 的无偏配对差值 `Unbiased Paired \Delta\mathrm{MSE}`（`unbiased_target_preserves_mse_diff`）；将辅助选择指标统一更名为 `Audit Pos.-Part Slot-0 Impr.`（$\max\{\hat{J}_{\mathrm{SQ}}-\hat{J}_{\mathrm{sel}},0\}\widehat{C}_U$）并注明其非无偏性。
2. **谱模态方差形状归因与完整在线先验校准归因严格拆分**：将 `Table 8A`（零均值、等迹、固定基底与 HVD）的约束形状预测增益归因于源任务学习的模态特定方差（Holm $p < 0.001$），将 `Table 8B` 的配对门控功率均方误差风险下降归因于完整在线先验模型 `Online-FullSURE`（5 对照 Holm $p = 0.042$）；第 3.2 节四项离线假设统一表述为结构归纳假说（structural inductive hypotheses）。
3. **实验协议细节、Holm 族与近似边界完整披露**：明确 `Table 8A`（128 候选池、4 次复制/探针）与 `Table 8B`/`Table EC.4`（160 源基底候选池、2 次复制/探针）共享同一批 72 个未见任务实例但采用独立预指定协议；明确 5 对照主校准 Holm 族、独立边际自助法排序加权集成 `RGPE-BootstrapRank-on-Psi` 的平局/剪枝规则、`TermOnly-UnthreshMaxU` 的前 14 已评估候选范围及逐复制串行流式截尾计时设置（`Table EC.2`）。
4. **非显著置信区间严谨措辞与因果软化**：修正 `TermOnly-AllowUnvisited`（`[-0.0811, +0.0119]` SD 仍相容于松弛资格的适度潜在收益，已评估资格源于工程变更治理规则而非统计损失优势）、`TermOnly-UnthreshMaxU`（无统计显著合并损失差异，子标题改为 `unthresholded triple nomination`）与交通流 `LatentNEI`（`consistent with`）。
5. **主文表格原生可读字号（`7.97 pt >= 7.8 pt`）与 `EC.1.3` 证明精校**：精简聚焦主文 `Table 8B` 并将完整 16 变体校准、4 组件消融、辅助指标与精确 $\omega_M$ 扩展表移入 `Table EC.4`，使 `Table 6` 与 `Table 8` 均在不缩放原生 `7.97 pt`（`\scriptsize`）下零 `Overfull \hbox` 排版，正文严格保持 30 页（摘要 195 词 $\le 200$）；同步修复 `EC.1.3` 中 `Part 2` 标签、移除 $\xi_k^2/\xi_k^2$、修正 `\eqref{eq:sure_uniform_path}` 引用并直接调用定理条件 $\widehat{R}_{\mathcal{I}}(\hat{\lambda}) \le \widehat{R}_{\mathcal{I}}(1)$。

## 复查入口

- [第九轮投前精修收据](../SC-OLH-KG/docs/gp_fta_referee_rev9_results_20261121.md) · [第八轮终极核验报告](../SC-OLH-KG/docs/gp_fta_referee_rev8_results_20261121.md) · [第七轮修订报告](../SC-OLH-KG/docs/gp_fta_referee_rev7_results_20261121.md)
- [第八轮终极核验协议](../SC-OLH-KG/manuscript_v2_or/replication/PREREGISTRATION_REV8_DEFINITIVE_AUDIT_20261121.json) · [第八轮单因素/流式截尾/无偏校准/精确 $\omega_M$ 读数](../SC-OLH-KG/paper_artifacts/v2_or_rev8_definitive_v1/rev8_definitive_readout.json)
- [第七轮预注册协议](../SC-OLH-KG/manuscript_v2_or/replication/PREREGISTRATION_REV7_OR_PANEL_20261121.json) · [闭环读数](../SC-OLH-KG/paper_artifacts/v2_or_rev7_or_panel_v1/rev7_closedloop_readout.json) · [Lean 4.31.0 24 声明验证收据](../SC-OLH-KG/paper_artifacts/v2_or_eckg_lean_receipt.json)
- [匿名审稿复现说明](../SC-OLH-KG/manuscript_v2_or/replication/README_REVIEW.md) · [论文源码](../SC-OLH-KG/manuscript_v2_or/) · [第三方数据与模板许可](../SC-OLH-KG/docs/gp_fta_rights_audit_20261120.md)
