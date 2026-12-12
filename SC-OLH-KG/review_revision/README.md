# Paper 1 离线复现与候选稿构建

`build.py` 只读取历史交付包、`article.patch` 和本项目的离线复算脚本及说明。先核对历史 ZIP 的 SHA-256 和原始 819 个条目。随后在临时目录应用补丁，替换说明与核验脚本并新增三份文件。最终只输出新的匿名 ZIP。旧投稿包、原 TeX、已封存实验与历史账本保持原状。正常导出器也已纳入三份新脚本，**它不会自动应用候选稿补丁**。

在仓库根目录执行以下命令。两个命令都需要新的输出目录，完整验证已经包含构建过程。

```bash
python3 -B SC-OLH-KG/review_revision/build.py /tmp/paper1-zip-check
bash SC-OLH-KG/review_revision/verify.sh /tmp/paper1-full-check
```

`verify.sh` 解压新包后核查清单、重建 Plan B、提取 86 个任务的配对结果、运行破坏性输入的临时副本测试并重建表图。最后拷入仓库中现有的出版模板、编译四遍、拆分 PDF 并用 `audit.py` 核查页文本、链接目标范围、文件变更和舍入差。模板与作者材料不会写入 ZIP。依赖 Linux、GNU patch、unzip、pdfLaTeX 和 BibTeX。`PYTHON_REPLAY` 默认指向 /usr/bin/python3.10，使用匿名包 requirements.txt。`PYTHON_PDF` 默认使用系统路径上的 python3，需要 PyMuPDF 1.27.2.2。默认不下载依赖，不发送任何材料。

离线复核以已存在的结果为输入，未运行模型拟合、模拟、原始历史轨迹恢复或 Lean 重编译。输出的 ZIP 在本次环境重复构建时字节相同。PDF 由拆分工具生成，文件标识符可能变化，按页核对与合编版的文本和目标页。脚本还会核对当前候选目录的三个 SHA-256，逐字节比对 ZIP，逐页对照两份 PDF 的文本、渲染、书签和链接。上游数据与完整重演条件在包内的 README_REPLICATION.md 和 U3_REPLAY.md 中。

未来独立对照不在本次审查范围。文稿只使用已经冻结的结果。
