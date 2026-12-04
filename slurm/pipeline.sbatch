#!/bin/bash
# Full pipeline (steps 3 and 4) with a GPU validator, for all four applications.
# The proposer is called over its API, so the key must be in ~/.deepseek_env as DEEPSEEK_API_KEY=... (chmod 600).
#
#     sbatch slurm/pipeline.sbatch                          # seed 0, descriptions deepseek-flash-v1
#     sbatch slurm/pipeline.sbatch <seed> <descriptions-tag> "<modes>" <proposed|reference> <inject share> "<apps>"
#
# Modes: openjev (4B checkpoint) and logit (untuned Qwen3.5-4B). The modes without a GPU (none, random, llm)
# are run on a laptop with the same command line.
#
#SBATCH --job-name=pipeline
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
set -a; source "$HOME/.deepseek_env"; set +a

SEED="${1:-0}"
DESCRIPTIONS="${2:-deepseek-flash-v1}"
MODES="${3:-openjev logit}"
INJECT="${5:-0}"            # share of classes deliberately misplaced before validation
APPLIST="${6:-jpetstore spring-petclinic partsunlimited demo}"
EXTRA="${7:-}"               # extra options for decomp-verify run, e.g. --hide-package
SERVICES="${4:-proposed}"   # reference = assign into the engineers' reference services (step 4 only)
curl -sf -m 20 -o /dev/null https://api.deepseek.com/models -H "Authorization: Bearer $DEEPSEEK_API_KEY" \
  || { echo "cannot reach the proposer API from this node"; exit 1; }

for APP in $APPLIST; do
  for MODE in $MODES; do
    echo "=== $APP $MODE seed $SEED"
    OUT="$RUNS_DIR/pipeline_${SLURM_JOB_ID}/${APP}_${MODE}_s${SEED}"
    mkdir -p "$OUT"
    # GPU power once a second for this run: the basis for energy per decision (OpenJev vs the base model).
    nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used --format=csv,nounits -l 1 \
        > "$OUT/gpu_power.csv" 2>/dev/null &
    SAMPLER=$!
    decomp-verify run --app "$APP" --mode "$MODE" --seed "$SEED" --descriptions "$DESCRIPTIONS" --services "$SERVICES" --inject "$INJECT" $EXTRA \
        --config configs/openjev_4b.toml \
        --out "$OUT" \
      | python -c "import json,sys; t=sys.stdin.read(); r=json.loads(t[:t.rindex('}')+1]); print(json.dumps({'lists':[(a['attempt'],round(a['p_list'],3),len(a['services'])) for a in r['service_lists']],'initial':r['initial'],'final':r['final'],'history':r['history']}))"
    kill $SAMPLER 2>/dev/null || true
  done
done
# Results on scratch are deleted after 180 days: keep a copy in the project directory.
mkdir -p "/projappl/$PROJECT/results"
cp -r "$RUNS_DIR/pipeline_${SLURM_JOB_ID}" "/projappl/$PROJECT/results/"
