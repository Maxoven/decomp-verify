#!/bin/bash
# Like-for-like energy and speed of the validators (scripts/energy_bench.py): no pipeline, no API calls.
#
#     sbatch slurm/energy.sbatch
#
# 1 GPU for at most 30 minutes = at most 100 GPU BU.
#
#SBATCH --job-name=energy
#SBATCH --account=project_2022875
#SBATCH --partition=gpumedium
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source slurm/env.sh
mkdir -p logs
OUT="$RUNS_DIR/energy_$SLURM_JOB_ID"
python scripts/energy_bench.py --out "$OUT" --n "${1:-400}" --repeats "${2:-3}"
mkdir -p "/projappl/$PROJECT/results"
cp -r "$OUT" "/projappl/$PROJECT/results/"
