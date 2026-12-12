# Paper 1 补充研究的执行与回收

本方案只覆盖四域的 688 条结构对照和 FACSIZE 的 96 条回退对照。复用历史 708 条参考流。两组比较分别作四项 Holm 校正。主要解释边界、冻结种子、条件和费用见 [方案](README.md)。候选论文对四项先验的解释不依赖这些未来结果。

## 本地接线

从本目录上一级执行以下命令。依赖 Python 3.10 或更高、NumPy、SciPy 和仓库历史。隔离模式需要在该解释器的环境内安装这些依赖。独立检出时只从已有受控输入目录取原始 OPSD 的 NPZ 和 Rev10 的 FACSIZE 默认先验，两者只校验字节摘要。脚本顺序检查当前源码和从两个历史提交临时恢复的封存源码。个别日志中的 12 项是旧版子集。

```bash
python -B -m controlled_extensions.verify_controls --input-root "$EXISTING_SC_ROOT"
```

测试使用固定数组、模拟接口桩和临时文件。它们可以发现回执被修改、重复计费、并发重复认领、旧阶段替换、配对丢失和统计口径不一致等问题。它们不能验证真实远端模型或集群上的断电恢复。

## 启动条件

1. 独立复核具体执行版本，并核实真实控制器对该提交的确认实验放行结果。稿件签核覆盖文稿和复核工具。实验版本须有自己的审查与放行。
2. 在已封存的共享 SC-OLH-KG 目录核验执行环境。对照模块单独部署，保留既有 v2_or、原始 NPZ、源档案、脚本、证书与所有历史结果。不得复制新的活动根或重建同一已付队列。不得使用匿名包中的重打包输入。实际生产代码摘要必须是 `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b`。作业开始前逐一核实目标节点能见相同共享根、同一解释器和同一源码。旧的部署路径只供溯源。
3. 先根据调度器任务签名、活动编号、唯一目录及回执核查有无已在运行或已完成的工作。任何失败、在途、已有认领或签名冲突都先对账。所有科研步骤包括预检、归约和封存均限 scheduleurm，固定节点池 `node001,node002,node003,node004,node005,node006`，纯 CPU，vram 为 0。每工人 OMP、MKL、OpenBLAS 及 NumExpr 均一线程。独立项通过 `submit-cpu-batch`，用当前空闲物理核，不指定单一节点。使用 `--no-auto-requeue` 禁用自动重新排队。确认所有目标节点都已能读取同一份部署后，使用 `--skip-launch-staging` 保持共享根。作业结果、锁及原始数据留在共享文件系统，不配置自动回传目录。

## 阶段与回执

以下列的是调度任务内的命令参数。工作目录为服务器上对应的 SC-OLH-KG。解释器的 `-B -m` 后接模块名。用 `A=paper_artifacts/v2_or_controlled_ab_v1`。所有单项动作同样通过调度器，单项只分一个工人。检查每个动作的退出码，分别持久保存调度签名、实际任务 ID、返回摘要和费用。

| 动作 | 模块和参数 | 成功后保存 |
|---|---|---|
| 身份、历史复用及回退数值检查 | `controlled_extensions.historical --directory "$A/history"` | historical_sha |
| 唯一注册 | `controlled_extensions.execution init --root "$A/run" --historical "$A/history/historical.json" --historical-sha "$INDEX"` | run_sha |
| 确认范围 | `controlled_extensions.execution describe --root "$A/run" --run-sha "$RUN" --stage "$STAGE" --parent "$PARENT"` | 原始作业顺序、pending、n_jobs |
| 分片 | `controlled_extensions.execution run --root "$A/run" --run-sha "$RUN" --stage "$STAGE" --parent "$PARENT" --start {start} --end {end} --workers {workers}` | 分片独立的任务编号、已完成和复用项 |
| 对账 | `controlled_extensions.execution status --root "$A/run" --run-sha "$RUN" --stage "$STAGE"` | 成功实费、未决上界和失败项 |
| 封存 | `controlled_extensions.execution seal --root "$A/run" --run-sha "$RUN" --stage "$STAGE" --parent "$PARENT"` | 当阶段摘要及逻辑和物理费用 |
| 验收 | `controlled_extensions.execution verify --root "$A/run" --run-sha "$RUN" --stage "$STAGE" --seal "$SEAL"` | 独立留存摘要与实物的全链比对 |
| 统计 | `controlled_extensions.analysis --root "$A/run" --run-sha "$RUN" --seal "$TRUTH" --output "$A/diagnostics.json"` | 报告摘要和最终费用 |

按 `source_fit → search → terminal → verification → truth` 依序推进。第一阶段的父摘要是 run_sha，其余为前一阶段全体回执的受信摘要。先核对 16 个域与臂的身份，预期核验并复用 9 个已有模型、拟合剩余 7 个。任何被指定复用的模型缺失或摘要、配置、档案均值和标准差不匹配都终止。其余每阶段恰为 784 个身份。禁止先给部分任务提名、认证或访问真值。

调度模板使用 `--items` 指定该阶段逻辑项数。签名包含运行摘要、阶段、父摘要及区间。若只调度缺项，还要加入有序索引清单的 SHA-256。只有在确认所有历史任务均已退出、无失败、无未决收费时，才可针对没有认领过的缺项用 `--indices` 提供固定的原始索引清单，并按清单长度重新计算半开分片。禁止按新顺序重编号。不得移除已登记目录、锁、失败、费用事件或 STOP 文件。现场中断后读 status 及原始尝试回执，未决请求不能当作零费用或自动补跑。费用上限包含失败和在途请求。

## 历史范围与解释

预检只读取档案和现有证据，并用固定候选核查回退分支。核对 Rev7、Rev8、Rev10、Rev12、Rev13、Round14、两份前瞻研究和 Plan B 等同分布任务。Rev12 的设施任务种子不同，排除。只有汇总值的 oracle 和探针结果不作完整策略审计。历史命中必须匹配任务身份、网络、完整策略、抽数、种子和分布。历史 Grid 验证分布有些只保留违规率，须带受信来源与明确缺失标识，禁止填造目标值或将其替代运营目标。

历史真值索引与搜索元数据分开存储。先验和搜索工人不读真值索引。所有已执行抽数、历史复用及当前批内命中分开核对。每个任务两次重复不能算成两个独立任务。设施分析使用已封存的 12 位有效数字，同时报告 CSV 八位小数的敏感性。历史五臂审计费用无法精确拆给复用的四臂，该项保留空值。工人用时含持久化开销，不能当作自然时长或原算法的等硬件速度比较。未获证时必须报告锚点后果。

### 旧证据的边界

先核对终端提名、选槽和账表中的部署结果。Plan B 的 FACSIZE 审计先按原脚本的 12 位有效数字与固定摘要的全部条目比对，再按原始全精度入索引。B1 同时核对搜索、认证和审计的父摘要。Rev7、Rev8、Rev12 和 Rev13 的一些审计回执没有包含原策略向量的独立摘要。这些回执依赖服务器存档中同一任务的原决策文件及其与汇总结果的交叉验证。当前索引只能从本次预检起记录这些原始文件的字节身份，不能证明其在历史执行时的精确字节。

若已付项目录、认领记录或外部见证缺失，状态中的 unaccounted 会列出受影响身份，费用总值和上界为空。known_lower_bound 只包含仍能核实的费用。发现此状态必须停下核账。
