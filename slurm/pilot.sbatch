#!/bin/bash
# Pilot (the go/no-go gate): OpenJev on its own against the reference decompositions, no proposer involved.
#
#   yes/no task  532 labelled pairs: does this class belong in this service?  -> accuracy, AUROC, ECE, Brier
#   choice task  133 classes: which of the reference services?               -> top-1 accuracy
#
# Each task runs with two levels of context about a service: its name only, and name plus its classes.
# If AUROC is near 0.5 and choice accuracy is near chance, the pipeline experiments are pointless.
#
#     sbatch slurm/pilot.sbatch                                   # 2B checkpoint, skeleton-only class text
#     sbatch slurm/pilot.sbatch configs/openjev_4b.toml           # 4B checkpoint
#     sbatch slurm/pilot.sbatch "" <descriptions-tag>             # with LLM-written descriptions
#     sbatch slurm/pilot.sbatch "" "" logit                       # the untuned base model Qwen3.5-4B instead of OpenJev
#
# 1 GPU for up to 1 hour = at most 200 GPU BU; the job should finish in minutes.
#
#SBATCH --job-name=openjev-pilot
#SBATCH --account=project_2022875
#SBATCH --partition=gpumedium
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source slurm/env.sh
mkdir -p logs

CONFIG="${1:-}"
DESCRIPTIONS="${2:-}"
VERIFIER="${3:-openjev}"   # openjev, or logit = plain generative Qwen3.5-4B read through its answer-token probabilities
TAG="${VERIFIER}_$(basename "${CONFIG:-default}" .toml)_${DESCRIPTIONS:-skeleton}_$SLURM_JOB_ID"

for TASK in score-pairs score-choice; do
  for CONTEXT in name members; do
    decomp-verify "$TASK" --verifier "$VERIFIER" --context "$CONTEXT" \
        ${CONFIG:+--config "$CONFIG"} ${DESCRIPTIONS:+--descriptions "$DESCRIPTIONS"} \
        --out "$RUNS_DIR/pilot_${TAG}/${TASK}_${CONTEXT}"
  done
done
