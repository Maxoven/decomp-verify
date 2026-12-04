#!/bin/bash
# Smoke test: does OpenJev load and score on a Roihu GPU node (ARM + GH200)?
# 15-minute test queue, 1 GPU: costs at most 50 GPU BU.
#
#     sbatch slurm/smoke_gpu.sbatch
#
#SBATCH --job-name=openjev-smoke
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

nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'EOF'
import platform, torch
print("machine:", platform.machine(), "| torch:", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
EOF

# 1) The authors' own example must give a sensible answer (their README reports about 0.07 for the 4B model).
python - <<'EOF'
import time
from decomp_verify.cli import load_config
from decomp_verify.verifiers import OpenJevVerifier

cfg = load_config(None)
start = time.perf_counter()
verifier = OpenJevVerifier(**cfg["openjev"])
print(f"model loaded in {time.perf_counter() - start:.1f}s:", verifier.meta)
answer = verifier.jev.decide(
    "Policy: refunds require a receipt and purchase within 30 days. The customer bought 12 days ago "
    "but has no receipt.",
    [{"type": "noul", "instructions": "Under the stated policy, is a refund permitted?", "options": ["no", "yes"]}])
print("refund example, P(yes) =", answer)
assert answer[0]["noul"] < 0.5, "the refund example should be answered 'no'"
EOF

# 2) A few real items through the thesis code path, one run per question type.
decomp-verify score-pairs --verifier openjev --apps jpetstore --limit 12 --out "$RUNS_DIR/smoke_$SLURM_JOB_ID/pairs"
decomp-verify score-choice --verifier openjev --apps jpetstore --limit 6 --out "$RUNS_DIR/smoke_$SLURM_JOB_ID/choice"

# 3) The service-list question (step 3 of the pipeline) on the reference services of one application.
python - <<'PY'
from decomp_verify.cli import get_classes, load_config
from decomp_verify.reference import load_reference
from decomp_verify.verifiers import OpenJevVerifier

verifier = OpenJevVerifier(**load_config(None)["openjev"])
classes, ref = get_classes("jpetstore"), load_reference("jpetstore")
good = {s: f"Everything about {s}." for s in ref.services}
bad = {"utilities": "Miscellaneous helper code.", "strings": "String handling."}
print("P(list suitable) reference services:", verifier.score_list("jpetstore", classes, good).p_yes)
print("P(list suitable) nonsense services :", verifier.score_list("jpetstore", classes, bad).p_yes)
print(verifier.usage())
PY
