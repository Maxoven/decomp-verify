#!/bin/bash
# Injected-error experiment for one validator on all ten applications: reference services, skeleton-only class
# text, package names hidden, seeds 0-2. The model is loaded once (scripts/run_injection.py).
#
#     sbatch slurm/inject_ft.sbatch openjev4b   configs/openjev_4b.toml
#     sbatch slurm/inject_ft.sbatch ftopenjev4b configs/ft_openjev4b.toml
#     sbatch slurm/inject_ft.sbatch ftqwen4b    configs/ft_qwen4b.toml
#
# With a third argument "members" only one pass is run, in which the repair options list the member classes of
# every service (the wording of `decomp-verify assign`; rates 0.1 and 0.3):
#
#     sbatch slurm/inject_ft.sbatch ft2qwen4b configs/ft2_qwen4b.toml members
#
# Otherwise two passes: "desc" keeps the repair options as in the earlier runs ("The <name> microservice."), "name" uses
# the bare service name, the wording of the fine-tuning rows. The proposer's replies come from data/llm_cache
# (filled on a laptop), so every validator starts from the same assignment.
#
#SBATCH --job-name=inject-ft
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
set -a; source "$HOME/.deepseek_env"; set +a
TAG="$1"
CONFIG="$2"
OUT="$RUNS_DIR/inject_ft_${SLURM_JOB_ID}_${TAG}"
if [ "${3:-}" = "members" ]; then
  python scripts/run_injection.py --tag "$TAG" --config "$CONFIG" --hide-package --rank-members --rates 0.1 0.3 \
      --out "$OUT/members"
else
  python scripts/run_injection.py --tag "$TAG" --config "$CONFIG" --hide-package --out "$OUT/desc"
  python scripts/run_injection.py --tag "$TAG" --config "$CONFIG" --hide-package --rank-by-name --rates 0.1 0.3 \
      --out "$OUT/name"
fi
mkdir -p "/projappl/$PROJECT/results"
cp -r "$OUT" "/projappl/$PROJECT/results/"
