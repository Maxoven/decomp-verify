#!/bin/bash
# The base model Qwen3.5-4B as a validator with reasoning switched off or on, on the tasks of the earlier
# experiments (skeleton-only class text, package names hidden, services shown with their classes):
#
#   pilot   the yes/no question on at most 250 reference pairs per application (the same random sample for
#           every validator) and the choice question on every class
#   inject  the injected-error experiment: reference services, 10 % and 30 % of the classes misplaced, seed 0
#
#     sbatch slurm/think_compare.sbatch pilot  qwen4b      configs/default.toml
#     sbatch --time=04:00:00 slurm/think_compare.sbatch pilot  qwen4bthink configs/qwen4b_think.toml
#     sbatch slurm/think_compare.sbatch inject qwen4b      configs/default.toml
#     sbatch --time=04:00:00 slurm/think_compare.sbatch inject qwen4bthink configs/qwen4b_think.toml
#
#SBATCH --job-name=think-compare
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
STAGE="$1"
TAG="$2"
CONFIG="$3"
OUT="$RUNS_DIR/think_${STAGE}_${SLURM_JOB_ID}_${TAG}"
APPS="jpetstore spring-petclinic partsunlimited demo acmeair passjava microservices-platform goodskill youlai-mall gulimall"
if [ "$STAGE" = pilot ]; then
  decomp-verify score-pairs --verifier logit --context members --hide-package --config "$CONFIG" --apps $APPS \
      --sample 250 --out "$OUT/score-pairs"
  decomp-verify score-choice --verifier logit --context members --hide-package --config "$CONFIG" --apps $APPS \
      --out "$OUT/score-choice"
else
  set -a; source "$HOME/.deepseek_env"; set +a
  python scripts/run_injection.py --tag "$TAG" --mode logit --config "$CONFIG" --hide-package --seeds 0 \
      --rates 0.1 0.3 --out "$OUT"
fi
mkdir -p "/projappl/$PROJECT/results"
cp -r "$OUT" "/projappl/$PROJECT/results/"
