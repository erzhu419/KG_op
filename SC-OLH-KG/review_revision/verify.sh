#!/usr/bin/env bash
# Run only on a new disposable directory. Build from the pinned submission.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON_REPLAY:-/usr/bin/python3.10}"
pdf="${PYTHON_PDF:-/usr/bin/python3.10}"
if [[ $# -lt 1 || $# -gt 2 || "$1" == --portable || ($# -eq 2 && "$2" != --portable) ]]; then
    echo "Usage: bash verify.sh NEW_OUTPUT_DIRECTORY [--portable]" >&2
    exit 1
fi
run="$(realpath -m "${1:?choose a fresh output directory}")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SOURCE_DATE_EPOCH=1797033600 FORCE_SOURCE_DATE=1
unset PYTHONPATH
mkdir "$run"
export TEXMFHOME="$run/texmf-home" TEXMFVAR="$run/texmf-var" TEXMFCONFIG="$run/texmf-config"
mkdir "$TEXMFHOME" "$TEXMFVAR" "$TEXMFCONFIG"
step=build
trap 'status=$?; if ((status != 0)); then printf "%s\tFAIL\n" "$step" >> "$run/stages.tsv"; fi' EXIT
next_step() {
    printf "%s\tPASS\n" "$step" >> "$run/stages.tsv"
    step="$1"
}
"$py" "$here/build.py" "$run/upload" > "$run/build.log"
cd "$run"
unzip -q upload/code_and_data.zip -d extracted
cd extracted
next_step manifest
"$py" verify_review_supplement.py | tee ../manifest.json
next_step offline_replay
"$py" verify_plan_b_readouts.py --output-dir ../plan_b | tee ../replay.json
"$py" verify_archive_contrasts.py --output ../archive.json | tee ../contrasts.log
"$py" verify_decision_receipts.py | tee ../decisions.json
"$py" verify_controlled_truth_resolved.py | tee ../controlled_truth.json
next_step unit_tests
"$py" -m pytest -q -p no:cacheprovider test_plan_b_replay.py test_archive_contrasts.py test_controlled_truth_resolved.py | tee ../tests.log
next_step regenerate_assets
paper=SC-OLH-KG/manuscript_v2_or
"$py" "$paper/build_u4_tables_and_figures.py" --output-dir ../report > ../report.log
next_step table_and_figure_bytes
for d in tables figures; do
    diff -qr "$paper/$d" "../report/$d"
done
next_step typeset
cd "$paper"
cp "$here"/../manuscript_v2_or/{informs4.cls,informs_Logo.pdf} .
pdflatex -recorder -interaction=nonstopmode -halt-on-error main_or.tex > "$run/tex1.log"
bibtex main_or > "$run/bib.log"
for pass in 2 3 4; do
    pdflatex -recorder -interaction=nonstopmode -halt-on-error main_or.tex > "$run/tex$pass.log"
done
next_step split
"$pdf" split_review_pdf.py main_or.pdf "$run/upload"
cd "$run"
next_step audit
(cd upload && sha256sum code_and_data.zip manuscript.pdf electronic_companion.pdf) | tee SHA256SUMS
"$pdf" "$here/audit.py" "$run" "${@:2}" | tee checks.json
next_step complete
