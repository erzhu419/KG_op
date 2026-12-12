# 第 10 轮匿名成稿复核

对应隔离提交 `26eda48d46a74db85bbde92779d158b34fa59de9`。树中只有 PDF 和两个 ZIP。工作区成稿对应 `6e525a3065dbc359dbb8fabde43a8cf560eb1bc2`。可从本项目的 Bidirectional_Meta_Pruner/paper 目录对照 [文件校验清单](anonymous_readback.json) 检查副本。

## 复现说明

使用 Python 3.10.12、NumPy 2.2.6、SciPy 1.15.3、pandas 2.3.1 和 Matplotlib 3.10.5。编译器为 pdfTeX 1.40.22 和 latexmk 4.76，字体沿用本机 TeX Live。以下检查只使用已存档的明细和汇总，全部在新目录进行。已在当前环境完成。若另换环境，字体、工具链和依赖版本都可能改变输出字节。

```bash
set -eu
export SOURCE_DATE_EPOCH=1797033600 TZ=UTC PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
revision=26eda48d46a74db85bbde92779d158b34fa59de9
test "$(git ls-tree -r --name-only "$revision" | wc -l)" -eq 3
tempdir="$(mktemp -d)"
for f in main.pdf manuscript_source.zip replication_package.zip
do
    git show "$revision:$f" > "$tempdir/$f"
done
cd "$tempdir"
unzip -q manuscript_source.zip
unzip -q replication_package.zip
cd replication_package
python3 -BO reproduce_all_tables_and_figures.py
for f in output_figures/fig*.pdf
do
    cmp "$f" "../paper/figures/$(basename "$f")"
done
cd ../paper
mkdir ../build
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$tempdir/build" main.tex
cmp ../main.pdf ../build/main.pdf
sha256sum ../build/main.pdf
```

## 已查到的范围

- 逐项核对 21 个论文源码成员和 44 个复现包成员。29 个输入与第 9 轮一致。对照正文及附录，新增 `pilot_contrasts` 以外的旧数值均未变化。
- 生成 9 个 CSV、1 个 JSON 和 4 张图的 PDF 及预览。4 张 PDF 与解压的论文图逐字节一致。当前环境的第二次独立解压编译得到的完整 PDF 哈希为 `9b60320b7e4cb289f08ddeadc53bf44bccfd8d88d2ab7bfbf25a8c8801af82df`。60 页均检查边界、正文匿名标识与引用。其中正文、参考文献与主表共 32 页。
- Gemini 收到论文和第 23、60 页的整页图。ChatGPT 补核包内为同一 PDF、证明和查询算法源码摘录、8 张论文表和检查汇总。第 9 个 CSV 为由存档记录重建的计费明细，未附在审查数值摘录里。源码摘录和页面图已逐字节核对。
- [预算复核](verify_allowance.py) 仅在本地工作树使用，普通和优化模式输出与 [预算表](allowance.json) 一致。内部队列标识、工作流和审查回执不进入匿名提交。
- 这里的复现不能替代对原始求解器日志的重新取证、连续流量完整验算、重新抽样或独立计时。正式投稿和全量外部文献优先权认证均未发生。
