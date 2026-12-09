#!/bin/bash
# Smoke test of Qwen3.5-4B with reasoning as a validator (scripts/think_smoke.py): 12 yes/no questions and
# 4 choice questions with reasoning, plus a check whether padded batches give the same probabilities.
# 15-minute test queue, 1 GPU: at most 50 GPU BU.
#
#     sbatch slurm/think_smoke.sbatch
#
#SBATCH --job-name=think-smoke
#SBATCH --account=project_2022875
#SBATCH --partition=gputest
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source slurm/env.sh
mkdir -p logs
python scripts/think_smoke.py
