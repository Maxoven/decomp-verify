# Fine-tuned validators (runs of 3-4.12.2026 and 9.12.2026)

The weights are not in git (9.1 GB per model). The permanent copy is the Hugging Face model repository
https://huggingface.co/maxoven/decomp-validators-qwen3.5-4b (public; uploaded
4.12.2026 with `scripts/upload_hf.py`, checksums of the weight files verified against `SHA256SUMS`; its
model card is `MODEL_CARD.md` here). The working copy is on CSC Roihu in `/scratch/project_2022875/ft/`
(scratch is cleaned after 180 days without access); training logs, configs and checksums are also in
`/projappl/project_2022875/results/ft_models/`.

| Folder | Started from | Job |
|---|---|---|
| `openjev4b-lora` | `AlexWortega/openjev`, `qwen3.5-4b-nli-v5`, commit `a204480` | 3696974 |
| `qwen4b-lora` | `Qwen/Qwen3.5-4B`, commit `851bf6e`, fresh 3-way head | 3696976 |

Each folder on Roihu holds the merged model (`model.safetensors`, LoRA folded into the weights, bfloat16),
its config and tokenizer, `train_log.jsonl` and `train_result.json`. The LoRA adapters were not saved
separately. `SHA256SUMS` lists the checksums of the weight and config files; `train_result.json` here is a
copy of the file next to the weights. Trained with `scripts/train_lora.py` at commit `bb02c04` on
`data/train/pairs.jsonl` (rebuild with `decomp-verify build-train`).

## Second run (9.12.2026)

| Folder | Started from | Training set | Job | Kept step |
|---|---|---|---|---|
| `openjev4b-lora-v2` | `AlexWortega/openjev`, `qwen3.5-4b-nli-v5`, commit `a204480` | 153 projects, 39,483 pairs | 3802975 | 2,400 of 4,218 |
| `qwen4b-lora-v2` | `Qwen/Qwen3.5-4B`, commit `851bf6e`, fresh 3-way head | 153 projects, 39,483 pairs | 3802976 | 2,800 of 4,218 |
| `openjev4b-lora-msr-mixed` (control, not on the Hub) | the same OpenJev checkpoint | 33 projects, 7,436 pairs | 3812985 | 300 of 758 |
| `qwen4b-lora-msr-mixed` (control, not on the Hub) | `Qwen/Qwen3.5-4B`, fresh head | 33 projects, 7,436 pairs | 3812986 | 600 of 758 |

Trained with `scripts/train_lora.py --eval-limit 2000` (mixed option wordings, best step kept) on
`data/train/pairs.jsonl` of the second training set; the controls with
`--pairs data/train/pairs_msr.jsonl --eval-every 150`, a file with the training pairs of the 33 MSR 2024
projects and the validation pairs of the second set. The two `-v2` folders were uploaded to the Hub on
9.12.2026 with `python scripts/upload_hf.py maxoven/decomp-validators-qwen3.5-4b openjev4b-lora-v2 qwen4b-lora-v2`;
checksums (also in `SHA256SUMS` on the Hub):

    4e1c0d750aa3879d023308c90df09375c6e0414775e884e35114f2cf36d3dd7f  openjev4b-lora-v2/model.safetensors
    22a1785a0b47964a5f5a8a6c5f78189e2273723aeb4ff440a6969876662e6e7f  qwen4b-lora-v2/model.safetensors

Results: section 5 and 7 of the top-level README, `runs/ft_inject/roihu_table_v2.txt`.
