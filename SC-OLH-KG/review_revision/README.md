# Paper 1 离线复现与候选稿构建

在仓库根目录运行。每次都要指定全新的输出目录。第一条命令只生成匿名 ZIP，第二条包含构建和完整验收。

```bash
python3 -B SC-OLH-KG/review_revision/build.py /tmp/paper1-zip-check
bash SC-OLH-KG/review_revision/verify.sh /tmp/paper1-full-check
```

`build.py` 核对历史 ZIP 的 SHA-256 和清单中的 819 个条目，在临时目录应用 `article.patch`，替换说明、核验脚本和图 1 的图例，新增十二份文件（四份 Plan B / 历史归档 / 决策回执核验脚本、两份补充真值核验脚本、两份封存真值 JSON，以及两幅新增纯矢量示意图 `fig0_framework_overview.{pdf,png}` 与 `fig_ec1_theorem_geometry.{pdf,png}`）。旧投稿包、原 TeX、已封存实验与历史账本保持原状。本版通过 `build.py` 应用补丁，加入跨实现核验脚本、补充真值核验与修订图件。

`verify.sh` 解压新包、核查清单、重建 Plan B、提取 86 个任务的配对结果，核对 172 条流及 1,632 条历史对照的选槽、核验补充真值与 8 条隔离复核记录、用临时副本测试损坏输入并重建表图。随后从仓库拷入出版模板，运行四遍 pdfLaTeX 和一遍 BibTeX，拆分 PDF 并调用 `audit.py` 验收。模板和作者材料不写入 ZIP。验证过程不下载依赖或外发数据。

## 作者端排版环境

基准为 Ubuntu 22.04.5 LTS x86_64、Python 3.10.12、PyMuPDF 1.27.2.2、pdfTeX 1.40.22（TeX Live 2022/dev/Debian）、LaTeX2e 2021-11-15 patch level 1、newtxtext 1.705 和 newtxmath 1.7。两套 Python 默认均使用 `/usr/bin/python3.10`。可分别设置 `PYTHON_REPLAY` 和 `PYTHON_PDF` 为解释器的绝对路径。

[layout-lock.json](layout-lock.json) 记录实际安装的系统包版本、程序与模板的 SHA-256，以及最后一遍 `pdflatex -recorder` 读取的外部文件摘要，覆盖 `pdflatex.fmt`、宏包、字体、编码和 `pdftex.map`。模板核对范围为 `informs4.cls`、`informs_Logo.pdf` 和 `informs2014.bst`。脚本为每次编译创建空的个人 TeX 目录，并固定 `SOURCE_DATE_EPOCH=1797033600` 和 `FORCE_SOURCE_DATE=1`。

在独立的 Ubuntu 22.04 环境中，可用以下命令安装依赖。软件源需要提供清单中的版本，必要时使用保留对应版本的 Ubuntu 存档。验证脚本本身不运行这些安装命令。

```bash
lock=SC-OLH-KG/review_revision/layout-lock.json
mapfile -t tex_packages < <(python3 - "$lock" <<'PY'
import json
import sys
for package, version in json.load(open(sys.argv[1]))["distribution_packages"].items():
    print(f"{package}={version}")
PY
)
sudo apt-get install patch unzip diffutils python3.10-venv "${tex_packages[@]}"
python3.10 -m venv /tmp/paper1-venv
export PYTHON_REPLAY=/tmp/paper1-venv/bin/python PYTHON_PDF=/tmp/paper1-venv/bin/python
"$PYTHON_REPLAY" -m pip install -r SC-OLH-KG/manuscript_v2_or/replication/requirements.txt 'PyMuPDF==1.27.2.2'
```

## 如何判断复现结果

`stages.tsv` 逐步记录执行状态，提前中止时可定位失败步骤。进入最终验收后，查看 `checks.json` 的 `stages` 字段。

| 检查项 | 验收内容 |
| --- | --- |
| `candidate_checksums` | 核对仓库候选 ZIP 和两份 PDF 的 SHA-256 |
| `manifest_and_scope`、`zip_identity` | 检查清单、改动范围和匿名性，核对重建 ZIP 的全部字节 |
| `offline_statistics` | 检查配对复算状态、样本数量、汇总值、逐步统计和允许的舍入差 |
| `table_and_figure_bytes` | 逐文件比对重建的表格与图件 |
| `split_integrity` | 按本次合编 PDF 的附录标题确定分界，核对日志、分册页数、文本、匿名性、链接数量和目标范围 |
| `original_pdf_identity` | 分别与仓库候选两份 PDF 比较页数、页面尺寸、原始文本、栅格摘要、书签和链接，允许 PDF 文件标识符变化 |
| `layout_inventory` | 将环境清单写入 `layout-current.json`，并与锁定清单比较 |

默认严格验收仅在所有检查通过时返回 0。环境清单中的 `environment.matches_reference` 和 `environment.differences` 单独报告版本或文件差异。编译安装时生成的格式和映射文件摘要可能因系统而异，最终对版结论取决于实际 PDF。

在其他排版环境诊断差异时可执行以下命令。

```bash
bash SC-OLH-KG/review_revision/verify.sh /tmp/paper1-other-tex --portable
```

仅当对版已完成且原始 PDF 一致性是唯一失败项时，诊断模式返回 2，状态为 `PDF_DIFFERENCES`。查看 `checks.json` 中的 `candidate.documents`，每份 PDF 分列页数、书签差异和尺寸、文本、渲染、链接不同的页码，页码从 1 起算。诊断模式仍保留逐页严格比较。其他验收失败返回 1。提前中止的构建命令保留自身退出码。

本流程只复核冻结结果，不执行模型拟合、模拟、历史轨迹恢复或 Lean 重编译。上游数据和完整重演条件见包内 `README_REPLICATION.md` 和 `U3_REPLAY.md`。
