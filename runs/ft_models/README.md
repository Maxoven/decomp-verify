# Fine-tuned validators (run of 3-4.12.2026)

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
