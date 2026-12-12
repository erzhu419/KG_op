#!/usr/bin/env bash
# Run only on a new disposable directory. Build from the pinned submission.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON_REPLAY:-/usr/bin/python3.10}"
pdf="${PYTHON_PDF:-python3}"
run="$(realpath -m "${1:?choose a fresh output directory}")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SOURCE_DATE_EPOCH=1797033600 FORCE_SOURCE_DATE=1
unset PYTHONPATH
mkdir "$run"
"$py" "$here/build.py" "$run/upload" > "$run/build.log"
cd "$run"
unzip -q upload/code_and_data.zip -d extracted
cd extracted
"$py" verify_review_supplement.py | tee ../manifest.json
"$py" verify_plan_b_readouts.py --output-dir ../plan_b | tee ../replay.json
"$py" verify_archive_contrasts.py --output ../archive.json | tee ../contrasts.log
"$py" -m pytest -q -p no:cacheprovider test_plan_b_replay.py test_archive_contrasts.py | tee ../tests.log
paper=SC-OLH-KG/manuscript_v2_or
"$py" "$paper/build_u4_tables_and_figures.py" --output-dir ../report > ../report.log
for d in tables figures; do
    diff -qr "$paper/$d" "../report/$d"
done
echo "All tables and figures match"
cd "$paper"
cp "$here"/../manuscript_v2_or/{informs4.cls,informs_Logo.pdf} .
pdflatex -interaction=nonstopmode -halt-on-error main_or.tex > "$run/tex1.log"
bibtex main_or > "$run/bib.log"
for pass in 2 3 4; do
    pdflatex -interaction=nonstopmode -halt-on-error main_or.tex > "$run/tex$pass.log"
done
"$pdf" split_review_pdf.py main_or.pdf "$run/upload"
cd "$run"
"$pdf" "$here/audit.py" "$run" | tee checks.json
(cd upload && sha256sum code_and_data.zip manuscript.pdf electronic_companion.pdf) | tee SHA256SUMS
