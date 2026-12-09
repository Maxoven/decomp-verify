#!/bin/bash
# `decomp-verify assign` against the reference decompositions of all ten applications: the validator alone
# places every class into the reference services, given by name only and with three known classes each
# (scripts/assign_bench.py).
#
#     sbatch slurm/assign_bench.sbatch openjev=configs/openjev_4b.toml ft2qwen=configs/ft2_qwen4b.toml \
#            qwen=logit:configs/default.toml
#
#SBATCH --job-name=assign-bench
#SBATCH --account=project_2022875
#SBATCH --partition=gpumedium
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source slurm/env.sh
mkdir -p logs
OUT="$RUNS_DIR/assign_bench_${SLURM_JOB_ID}"
python scripts/assign_bench.py --out "$OUT" "$@"
mkdir -p "/projappl/$PROJECT/results"
cp -r "$OUT" "/projappl/$PROJECT/results/"
