---
license: apache-2.0
base_model:
- Qwen/Qwen3.5-4B
- AlexWortega/openjev
library_name: transformers
pipeline_tag: text-classification
language:
- en
tags:
- nli
- lora
- microservices
- software-architecture
---

# Validators for microservice decompositions (thesis artifact)

Two 4B sequence classifiers fine-tuned to judge one step of a monolith-to-microservices migration: does a
Java class belong in a given microservice? They are the models evaluated in the master's thesis "Can a Small
Calibrated Model Verify LLM Microservice Decompositions? A Case Study with OpenJev" (LUT University).
Code, data and results of the experiments: https://github.com/Maxoven/decomp-verify.

| Folder | Started from | What was trained |
|---|---|---|
| `openjev4b-lora` | `AlexWortega/openjev`, `qwen3.5-4b-nli-v5`, commit `a204480` (MIT) | LoRA + the existing 3-way head |
| `qwen4b-lora` | `Qwen/Qwen3.5-4B`, commit `851bf6e` (Apache-2.0) | LoRA + a fresh 3-way head |

Both folders hold a complete model in `transformers` format (LoRA merged into the weights, bfloat16, 9.1 GB),
the tokenizer, `train_log.jsonl` and `train_result.json`. `SHA256SUMS` lists the checksums.

## Use

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo, folder = "maxoven/decomp-validators-qwen3.5-4b", "openjev4b-lora"
tok = AutoTokenizer.from_pretrained(repo, subfolder=folder)
model = AutoModelForSequenceClassification.from_pretrained(repo, subfolder=folder, dtype="bfloat16")
```

Labels: 0 contradiction, 1 entailment, 2 neutral. The input is `Premise: {premise}\nHypothesis: {hypothesis}`
with right padding; the class is read from the last non-pad token. A decision is scored the way OpenJev does
it: one hypothesis per answer option, `The answer to "{question}" is {label}: {criterion}`, and the
probability of an option is its P(entailment) normalised over the options. The premise describes the
candidate microservice (name, member classes, the other services) and gives the class skeleton (name,
annotations, fields, method signatures) with the package name removed.

## Training

- Data: 8,415 (class, service) pairs from 33 open-source Java microservice projects, selected from the
  dataset of d'Aragona et al. (MSR 2024, CC BY 4.0); a build module with its own sources counts as one
  service. 7,436 pairs for training, 979 from four held-out projects for validation. None of the ten test
  applications is in the training data. The source code of the projects is not part of this repository.
- Each pair gives three rows (yes/no question with both hypotheses, and a choice question): 22,308 rows.
- Recipe of the published OpenJev trainer: LoRA r=16, alpha 32, dropout 0.05 on the attention and MLP
  projections, head trained fully, lr 1e-4, cosine schedule, 1 epoch = 758 steps, seed 0, about 40 minutes
  on one NVIDIA GH200.

## Results

Ten Java applications with a reference decomposition made by people (four from Wang et al., ASE 2024, six
from Su et al., ASE 2026): 6,758 yes/no pairs and 1,091 choice tasks, skeleton only, package hidden.

| Model | AUROC | Accuracy | F1 | ECE | Choice top-1 |
|---|---|---|---|---|---|
| OpenJev 4B as released | 0.955 | 0.899 | 0.775 | 0.091 | 0.895 |
| `openjev4b-lora` | 0.971 | 0.911 | 0.801 | 0.068 | 0.897 |
| `qwen4b-lora` | 0.975 | 0.937 | 0.844 | 0.044 | 0.326 |

Used as a validator that finds and moves misplaced classes (10 % of the classes moved to a wrong service,
3 seeds, 3,273 placements), assignment accuracy rose from 0.875 to 0.931 with OpenJev as released, to 0.927
with `openjev4b-lora` and to 0.922 with `qwen4b-lora`.

## Limits

- One training run, last checkpoint; `openjev4b-lora` was better on validation at step 400 than at the end.
- `qwen4b-lora` fails on the choice question when the options are long descriptions (0.326 above).
- Small training set, labelled by module names; Java only.
- The fine-tuning did not improve the repair of misplaced classes over OpenJev as released.

## Licences

`Qwen/Qwen3.5-4B` is released under Apache-2.0 and `AlexWortega/openjev` under MIT; these weights are
derived from them.
