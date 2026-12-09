#!/bin/bash
# Stand-alone use of a fine-tuned validator, loaded from the Hugging Face Hub: place the classes of JPetStore
# into three given services and compare with the reference decomposition.
#
#     sbatch slurm/assign_smoke.sbatch [model folder, default openjev4b-lora-v2]
#
#SBATCH --job-name=assign-smoke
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
FOLDER="${1:-openjev4b-lora-v2}"
OUT="$RUNS_DIR/assign_smoke_${SLURM_JOB_ID}.json"
decomp-verify assign --src data/summaries/jpetstore.json --app jpetstore --services examples/jpetstore_services.json \
    --model-folder "$FOLDER" --hide-package --out "$OUT"
python - "$OUT" <<'PY'
import json, sys
from decomp_verify.reference import load_reference
result, ref = json.load(open(sys.argv[1])), load_reference("jpetstore")
scored = [c for c in ref.scored_classes if c in result["assignment"]]
hits = sum(result["assignment"][c] in ref.allowed[c] for c in scored)
print(f"agreement with the reference: {hits}/{len(scored)}; doubtful: {result['doubtful']}; history: {result['history']}")
PY
