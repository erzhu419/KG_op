# 裁决：`phase1b_stage3_go`

**同意立即按 23d74a80 / e6fb8610 启动 phase1b_tracka_v2 的完整 Stage 3。正式采用 Attempt-1 结转费用 9.10104525 core-hours。**

已直接核查固定提交：唯一可执行代码变更确为缓冲常量 0.50 → 2.00；其余十一模块未变；更新绑定的十二个模块哈希匹配，绑定文件 SHA-256 为 0c6a7de0d168da75c2380da2e850fe6b73b1c5e504fe271faf015b69f12e32ed。本次窄范围核查没有发现新增执行阻断项。[代码变更](https://github.com/erzhu419/KG_op/blob/23d74a8057858202526b7c5e568592ad88d28add/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L87-L100)；[启动绑定](https://github.com/erzhu419/KG_op/blob/e6fb86103bc7ab548e0f7a3260b59ca261a3f933/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_launch_binding.json)。

## 1. 缓冲修正：认可，但准确界定“无科学偏差”

**认可为由健康门禁和时延证据触发、对四个 $B_0$ 保护臂统一实施的工程修订。**新的工作截止为：

$$
t_{\mathrm{work\ cutoff}}=t_0+24-2=t_0+22,
$$

完整六秒 $B_0$ 预约及三十秒服务截止继续保持。无需因此重新训练、重新校准或更换测试实例。

但应将“零科学偏差”改成更准确的表述：

> 缓冲依据运行时延与预约失败进行统一修订，未依据算法胜负或显著性选择配置；最终确认结果全部来自修订后的统一执行版本。

**学习工作窗口减少了 1.5 秒，性能和轨迹可能变化，不能宣称科学效果完全不变。**同样，源码注释中的 “guarantees zero … violations” 和 handoff 的“478/478 都会成功”过强：把既有超时量平移只是敏感性计算，不能保证新轨迹或未来负载下零违约。现有证据支持“返回／收尾时延超过原缓冲”，也不足以唯一归因于纯 HiGHS teardown。

这些是**说明口径修正，不构成新增启动门禁**；继续保留现有 latch 即可。

## 2. v2 复用与重跑：同意完整方案

批准以下执行边界：

- **v1 永久只读归档**：保留全部 1,200 条 Stage 3 记录、原 latch、失败账本及终止记录。
- **Stage 1A／1B／2 零重跑复用**：原 artifact 和十七份成功回执原样复用，既有费用只结转一次。
- **v2 全量执行 1,152 个 block／11,520 次 arm-run**，统一采用 2.00s 缓冲。Attempt-1 的成功行也不混入确认统计。
- **v2 使用独立 ledger 和健康状态**，在提交前显式结转历史费用及来源；不能复制旧 latch 使新 attempt 永久停机，也不能把历史失败费用清零。

已提交账本确实记录了前三阶段全部完成、Stage 3 为 failed_health_gate、失败数为 10，且没有未结算 reservation。[Attempt-1 归档账本](https://github.com/erzhu419/KG_op/blob/23d74a8057858202526b7c5e568592ad88d28add/Bidirectional_Meta_Pruner/experiments/phase1b_tracka_v1_attempt1_aborted_ledger.json)。

## 3. 结转记账：正式选择 9.10104525h

**优先沿用已签收的 eff_workers × elapsed wall 口径。**前三阶段、Attempt-1 和后续 Stage 3 保持同一计量体系；`20.93348117h` 并列披露为 scheduler declared-slot 占用上界。

| Attempt-1 计费方式 | 前三阶段费用 | Attempt-1 结转 | 新 Stage 3 预留 | 合计 | 距 130h 余额 |
| --- | --- | --- | --- | --- | --- |
| **推荐：原定 effective-worker 口径** | 10.12862507 | **9.10104525** | 97.60000000 | **116.82967032** | **13.17032968** |
| Attempt-1 改按 declared-slot 保守收费 | 10.12862507 | 20.93348117 | 97.60000000 | 128.66210624 | 1.33789376 |

因此，v2 提交前应已有：

$$
H_{\mathrm{carried}}
=10.12862507+9.10104525
=\boxed{19.22967032\ \text{core-hours}}.
$$

第二行的算术也成立，但它只改变 Attempt-1 的计费，**不能据此声称全项目 scheduler declared-slot 总消耗也已证明低于 130h**。

另外，`97.6h` 应称为 admission **预留额**，不要称为不可突破的物理墙钟上界。实际费用仍按回执结算，130h 上限继续约束整个 campaign。此次失败费用结转也不替代上一轮 P2 的精度处理：最终仍按原始逐笔费用求和，不把舍入误报当成科学失败。

YAML

`round: 7A
verdict: phase1b_stage3_go
phase1b_launch_authorized: true

code_commit: 23d74a8057858202526b7c5e568592ad88d28add
binding_commit: e6fb86103bc7ab548e0f7a3260b59ca261a3f933

run_id: phase1b_tracka_v2
learning_teardown_buffer_sec: 2.0
learning_work_cutoff_sec: 22.0
protected_b0_sec: 6.0
total_service_horizon_sec: 30.0

reuse_stage1a_stage1b_stage2_without_rerun: true
stage3_target_blocks: 1152
stage3_arm_runs: 11520
mix_attempt1_stage3_into_confirmation: false

accounting_basis: effective_workers_times_elapsed_wall
attempt1_carryover_core_hours: 9.10104525
pre_stage3_reused_cost_core_hours: 10.12862507
carried_spend_before_stage3_core_hours: 19.22967032
stage3_reserved_core_hours: 97.6
campaign_spent_plus_reserved_core_hours: 116.82967032
campaign_remaining_headroom_core_hours: 13.17032968
campaign_hard_cap_core_hours: 130.0
attempt1_declared_slot_upper_bound_core_hours: 20.93348117

authorized_nodes:
  - node001
  - node002
  - node003
  - node004
  - node005
  - node006

new_direction_proposed: false
disagreement_status: resolved
goal_achieved: true`
