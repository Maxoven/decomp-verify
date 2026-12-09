#!/bin/bash
# LoRA fine-tuning of a validator on the mined pairs (scripts/train_lora.py). The pairs and skeletons are not
# in git: upload the mined project files (data/train/mined/) and run `decomp-verify build-train` first.
#
# Second training set (153 projects, 39,483 training pairs; about 4 hours per model):
#     sbatch --time=06:00:00 slurm/train_lora.sbatch openjev4b-lora-v2 --base AlexWortega/openjev \
#            --subfolder qwen3.5-4b-nli-v5 --revision a20448012c213128955ca0c693e7c943865cab77 --eval-limit 2000
#     sbatch --time=06:00:00 slurm/train_lora.sbatch qwen4b-lora-v2 --base Qwen/Qwen3.5-4B \
#            --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --eval-limit 2000
# First training set (33 projects), as in the first run: add --rank-wording name --keep-last.
#
#     sbatch slurm/train_lora.sbatch openjev4b-lora --base AlexWortega/openjev --subfolder qwen3.5-4b-nli-v5 \
#            --revision a20448012c213128955ca0c693e7c943865cab77
#     sbatch slurm/train_lora.sbatch qwen4b-lora --base Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
#
# 1 GPU for at most 2 hours = at most 400 GPU BU.
#
#SBATCH --job-name=train-lora
#SBATCH --account=project_2022875
#SBATCH --partition=gpumedium
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source slurm/env.sh
mkdir -p logs
NAME="$1"; shift
OUT="/scratch/$PROJECT/ft/$NAME"
nvidia-smi --query-gpu=timestamp,power.draw --format=csv,nounits -l 5 > "logs/train-power-$SLURM_JOB_ID.csv" 2>/dev/null &
python scripts/train_lora.py --out "$OUT" "$@"
kill %1 2>/dev/null || true
mkdir -p "/projappl/$PROJECT/results/ft_$NAME"
cp "$OUT/train_log.jsonl" "$OUT/train_result.json" "/projappl/$PROJECT/results/ft_$NAME/" 2>/dev/null || true
