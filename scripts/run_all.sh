#!/usr/bin/env bash
# Run every experiment of the project and build the tables and figures.
#
# Usage (from the repository root):
#   bash scripts/run_all.sh                 # full run: 10 seeds, about 2 hours on a 4-core CPU plus a GPU
#   SEEDS_MAIN="0 1" SEEDS_SMALL="0" bash scripts/run_all.sh     # quick check
#
# PYTHON      interpreter for the experiments that do not need a GPU            (default: python)
# PYTHON_DP   interpreter for DP-SGD, which is about 4x faster with CUDA PyTorch (default: $PYTHON)
# WORKERS     parallel processes per experiment                                  (default: 4)
#
# Finished runs are skipped, so an interrupted script can simply be started again.
set -u

PYTHON="${PYTHON:-python}"
PYTHON_DP="${PYTHON_DP:-$PYTHON}"
WORKERS="${WORKERS:-4}"
SEEDS_MAIN="${SEEDS_MAIN:-0 1 2 3 4 5 6 7 8 9}"   # main experiments
SEEDS_SMALL="${SEEDS_SMALL:-0 1 2 3 4}"            # sensitivity, patient-level and cross-setting runs
PARALLEL="--workers ${WORKERS} --threads 1"

step() { echo "=== $* ($(date +%H:%M:%S))"; }

step "data"
"$PYTHON" scripts/download_data.py --with-uci --with-adult
"$PYTHON" -m experiments.dataset_study

step "undefended model and the attack ablation (readmission, adult, wider network)"
"$PYTHON" -m experiments.run_d1 --configs D0 D0_single_attack --seeds $SEEDS_MAIN $PARALLEL
"$PYTHON" -m experiments.run_d1 --configs D0 --seeds $SEEDS_MAIN $PARALLEL --dataset adult
"$PYTHON" -m experiments.run_d1 --configs D0 --seeds $SEEDS_MAIN $PARALLEL --hidden 512 256 128

step "D3 unlearning (readmission)"
"$PYTHON" -m experiments.run_d3 --seeds $SEEDS_MAIN $PARALLEL

step "D2 DP-SGD: epsilon grid (readmission)"
"$PYTHON_DP" -m experiments.run_d2 --seeds $SEEDS_MAIN $PARALLEL

step "D1 epoch sweep (readmission)"
"$PYTHON" -m experiments.run_d1_sweep --seeds $SEEDS_MAIN $PARALLEL

step "D2 sensitivity to clipping norm and epochs"
"$PYTHON_DP" -m experiments.run_d2 --configs D2_eps10_clip0.3 D2_eps10_clip3 D2_eps10_ep5 D2_eps10_ep50 \
    --seeds $SEEDS_SMALL $PARALLEL

step "record-level versus patient-level leakage"
"$PYTHON" -m experiments.run_patient_level --configs D0_record D0_patient D1a_record D1a_patient \
    --seeds $SEEDS_MAIN $PARALLEL
"$PYTHON_DP" -m experiments.run_patient_level --configs D2_eps10_record D2_eps10_patient \
    --seeds $SEEDS_MAIN --workers 3 --threads 1

for SETTING in "--dataset adult" "--hidden 512 256 128"; do
    step "key settings on: ${SETTING}"
    "$PYTHON" -m experiments.run_d1_sweep --configs plain --seeds $SEEDS_SMALL $PARALLEL $SETTING
    "$PYTHON" -m experiments.run_d3 --seeds $SEEDS_SMALL $PARALLEL $SETTING
    # The wider network needs about 1.4 GB of GPU memory per process: use two workers for DP-SGD.
    DP_PARALLEL="$PARALLEL"
    case "$SETTING" in *512*) DP_PARALLEL="--workers 2 --threads 1";; esac
    "$PYTHON_DP" -m experiments.run_d2 --configs D2_eps1 D2_eps10 D2_eps50 --seeds $SEEDS_SMALL $DP_PARALLEL $SETTING
done

step "tables and figures"
"$PYTHON" -m experiments.make_figures
echo "all done"
