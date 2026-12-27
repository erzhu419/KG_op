# Replication guide for double-anonymous review

*When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty*

Run the commands from the extracted package root in Bash. Steps 1–5 work offline
with the supplied summaries. Step 6 reruns the experiments and is optional.

Use Python 3.10+ with `numpy`, `scipy` (including `scipy.optimize.milp`),
`matplotlib`, `mpmath` and `pytest`. Use `python3` and `pytest` from the same
environment. Study 2 uses a POSIX system with `gcc` to compile
`src/metaprior_mmlib/scheduler_c.c` as C99. For the PDF build, install TeX Live
with `pdflatex`, `bibtex`, the New TX fonts and the packages in `paper/main.tex`.
For the frozen numerical tests and figure dimensions, use NumPy 2.2.6,
SciPy 1.15.3, Matplotlib 3.10.5 and fontTools 4.59.1. Different versions
can change floating-point results or the bounding boxes of the figures.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
```

## Step 1 — Verify the SHA-256 manifest

Check the original extraction before regenerating files. Every entry should report `OK`.

```bash
sha256sum -c MANIFEST.sha256
```

## Step 2 — Verify Proposition 4 and EC.2

```bash
python3 paper/scripts/verify_prop4_certificates.py
```

Keep Python assertions enabled. The 85-digit interval check requires no
external data. Allow about 1–10 seconds depending on the machine.
Successful execution ends with
`ALL 85-DIGIT INTERVAL CERTIFICATES PASSED.`

The 16 numerical checks for Proposition 4 and EC.2 include nine comparisons
from the verifier and seven derived quantities from the paper's formulas.
The verifier prints 13 intervals, including two conditional KL bounds and
three Fano slacks. It does not print a 16-row checklist. The remaining
quantities are the two purchase tolerances, depth sensitivity, unrestricted
advantage, depth-16 error, single-row risk and single-group likelihood-ratio risk.

## Step 3 — Regenerate four figures and seven tables

```bash
SOURCE_DATE_EPOCH=0 python3 paper/scripts/generate_figures_and_tables.py
```

The script overwrites PDFs in `paper/figures/` and generated LaTeX in
`paper/tables/`. It draws Figures 1 and 2 directly from the design and theory.
The other outputs use these files in `artifacts/`.

| Input | Figures | Tables |
| --- | --- | --- |
| `phase05_summary.json` | 4 | 3 |
| `mmlib_dev_summary.json` | 4 | 4, EC.3 |
| `study3_summary.json` | 3 | 1, 2, EC.1, EC.2 |

Keep the hand-authored synthesis `tab5_cross_study_synthesis.tex` in place.
`locked_dev_config.json` records Study 2 calibration and `code_check.json`
records the independent Study 3 decoder check. Neither is a plotting input.
The fixed epoch stabilizes PDF timestamps. The two scripts in `paper/scripts/`
take no options. They perform their normal work even when passed `--help`.

## Step 4 — Compile the manuscript and Electronic Companion

```bash
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
```

The combined `paper/main.pdf` has 30 body pages, three reference pages and
22 Electronic Companion pages (ec1–ec22).

## Step 5 — Run the offline tests

```bash
PYTHONPATH=src pytest -q --ignore=tests/test_mmlib_dev.py
```

The omitted module parses real development templates. The package contains
only the benchmark manifest. Run this module after the Step 6 download.

## Step 6 — Optional regeneration from scratch

Use a fresh, verified copy of the package for each study. Full runs require
a clean, committed Git checkout for the producer checks. The ZIP contains no
revision history. A new local revision will have its own provenance. Keep
outputs outside the checkout and retain the thread settings above. In each
shell, set `RUN` to a new directory on a volume with space for all shards.

```bash
RUN=$(mktemp -d)
```

### Study 1 — Replication design

Run all four experiments for blocks 32–63, then summarize the 128 shards.

```bash
python3 scripts/run_phase05_study.py --experiment all --block-start 32 --block-count 32 --out-dir "$RUN/study1"
python3 scripts/summarize_phase05.py --out-dir "$RUN/study1"
```

### Study 2 — MMLIB100 development sample

The fetcher downloads the public release
`MarioVanhoucke/MMLIB-Multi-Mode-Resource-Constrained-Project-Library@v2.1`.
It checks the SHA-256 digests of both archives and all 540 template files
against `data/mmlib100_manifest.json` before installation in `data/mmlib100/`.
This byte check covers the whole distribution. The study uses only the 150
development templates in 30 classes. The development runner calls
`manifest.guard()` with its default restrictions. All 390 confirmation
templates in the other 78 classes remain permanently excluded from evaluation.

```bash
python3 scripts/fetch_mmlib100.py
PYTHONPATH=src pytest -q tests/test_mmlib_dev.py
for stage in tune timing_cap run; do
  python3 scripts/run_mmlib_dev_gate.py --mode full_45cell --seed 0 --require-c-backend \
    --stage "$stage" --out-dir "$RUN/study2" || exit 1
done
python3 scripts/summarize_mmlib_dev.py --out-dir "$RUN/study2"
```

Each stage must finish before the next starts. Calibration writes a new
`locked_dev_config.json`. Machine speed can affect the time cap and timed results.

### Study 3 — Acquisition comparisons

For a local check of the workflow, run the following three commands. These
32-draw smoke results are separate from the official study.

```bash
python3 scripts/run_study3.py --smoke --run-code-check --out-dir "$RUN/smoke"
python3 scripts/summarize_study3.py --smoke --in-dir "$RUN/smoke"
python3 scripts/summarize_study3.py --smoke --in-dir "$RUN/smoke" --verify-only
```

**Official execution requires the approved environment** specified in
`docs/study3_preregistration.md`. The runner checks the host, clean revision,
source hashes and Python, NumPy and SciPy versions. An ordinary workstation
cannot run official shards. Create the freeze once in the intended runtime
before observing outcomes. The supplied study record reports Python 3.10.14,
NumPy 2.2.6 and SciPy 1.15.3.

```bash
FREEZE="$RUN/freeze.json"
python3 scripts/run_study3.py --freeze-manifest "$FREEZE" --num-shards 32
```

Independently review and approve the freeze and retain its checksum before
dispatch. Use the same file for all 32 shards, each covering 512 draws per
risk. Run the decoder check once. Preserve all attempted records.

```bash
for k in {0..31}; do
  python3 scripts/run_study3.py --manifest "$FREEZE" --out-dir "$RUN/study3" \
    --shard-index "$k" --num-shards 32 || exit 1
done
python3 scripts/run_study3.py --manifest "$FREEZE" --out-dir "$RUN/study3" --run-code-check
python3 scripts/summarize_study3.py --manifest "$FREEZE" --in-dir "$RUN/study3"
python3 scripts/summarize_study3.py --manifest "$FREEZE" --in-dir "$RUN/study3" --verify-only
```

The last command recomputes and compares both saved reports byte for byte.
It requires the freeze, shards and decoder record from the run. The compact
summaries alone support the figure and table rebuild in Step 3.
