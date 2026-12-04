#!/bin/bash
# Validators against the reference decompositions of all ten applications, skeleton-only class text, package
# names hidden: the yes/no question on every reference pair and the choice question on every class.
#
#     sbatch slurm/eval_ft.sbatch configs/openjev_4b.toml configs/ft_openjev4b.toml configs/ft_qwen4b.toml
#
#SBATCH --job-name=eval-ft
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
APPS="jpetstore spring-petclinic partsunlimited demo acmeair passjava microservices-platform goodskill youlai-mall gulimall"
for CONFIG in "$@"; do
  TAG="$(basename "$CONFIG" .toml)"
  for TASK in score-pairs score-choice; do
    echo "=== $TAG $TASK"
    decomp-verify "$TASK" --verifier openjev --context members --hide-package --config "$CONFIG" --apps $APPS \
        --out "$RUNS_DIR/eval_ft_${SLURM_JOB_ID}/${TAG}/${TASK}"
  done
done
mkdir -p "/projappl/$PROJECT/results"
cp -r "$RUNS_DIR/eval_ft_${SLURM_JOB_ID}" "/projappl/$PROJECT/results/"
