#!/bin/bash
# reproduce.sh -- regenerate every number, table and figure in the paper from the shipped
# run artefacts. No GPU and no training required; this is the "single command" the paper's
# Code and Data Availability section refers to.
#
#   ./reproduce.sh            # datasets + all paper assets into paper_assets/
#
# Full re-runs (optional, slower, listed at the bottom of this script) recompute the
# artefacts themselves: retraining, the closed-form ablation, the rho diagnostic, the
# rendering evaluation and the greyscale check.
set -eu
cd "$(dirname "$0")"

echo "== 1/4  leave-one-recording-out datasets (symlinks into data/) =="
python make_loro_dataset.py --src data --train-clip rec02 --test-clip rec03 --out dataset_cu_A
python make_loro_dataset.py --src data --train-clip rec03 --test-clip rec02 --out dataset_cu_B

echo "== 2/4  leakage audit of the shipped splits =="
echo "   (expected verdict: '1 specimen group(s) span splits' -- train and val share the"
echo "    source recording BY DESIGN, as stated in the paper's protocol section; the"
echo "    held-out claim concerns test, which the audit should show shares nothing.)"
python audit_new_dataset.py --data dataset_cu_A --n 5 --k 10 || true
python audit_new_dataset.py --data dataset_cu_B --n 5 --k 10 || true

echo "== 3/4  every table, figure and number in the paper =="
mkdir -p paper_assets
# long-horizon qualitative figures first: they write the diagnostic JSON that the
# change-magnitude and out-of-gamut macros are generated from
python make_longhorizon_figure.py --runs runs_loro --out paper_assets
python make_pipeline_assets.py --runs runs_loro --out paper_assets

echo "== 4/4  the susceptibility-map figure (fig_rho) =="
python make_rho_figure.py --runs runs_loro --direction A --out paper_assets

echo
echo "done -- see paper_assets/"
echo
echo "Optional full re-runs (each recomputes a shipped artefact from scratch):"
echo "  ./run_loro.sh                                # retrain all five forecasters (GPU, hours)"
echo "  python ablate_closed_form.py --data dataset_cu_A dataset_cu_B --k 10   # Table 2 (CPU, minutes)"
echo "  python diagnose_rho.py --runs runs_loro      # rho transfer diagnostic (CPU)"
echo "  python run_rendering.py --runs runs_loro --data dataset_cu_A --out render_loro  # Table 3"
echo "  python check_grayscale.py                    # why the figures are in colour (CPU, minutes)"
