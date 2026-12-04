# Sourced by every batch script: modules, virtual environment, cache locations.
PROJECT="${CSC_PROJECT:-project_2022875}"

module purge
module load python-pytorch/2.13
source "/projappl/$PROJECT/venv/bin/activate"

# Model weights (4-9 GB per checkpoint) go to scratch, not to home or projappl (15 GiB quota).
export HF_HOME="/scratch/$PROJECT/hf_cache"
export RUNS_DIR="/scratch/$PROJECT/runs"
export TOKENIZERS_PARALLELISM=false
