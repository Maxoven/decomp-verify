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

4B sequence classifiers fine-tuned to judge one step of a monolith-to-microservices migration: does a Java
class belong in a given microservice, and which of the given microservices fits it best? They are the models
evaluated in the master's thesis "Can a Small Calibrated Model Verify LLM Microservice Decompositions? A Case
Study with OpenJev" (LUT University). Code, data and results of the experiments:
https://github.com/Maxoven/decomp-verify.

| Folder | Started from | Training set | Use it for |
|---|---|---|---|
| `qwen4b-lora-v2` | `Qwen/Qwen3.5-4B`, commit `851bf6e` (Apache-2.0), fresh 3-way head | 153 projects, 39,483 pairs | placing classes into services (default of `decomp-verify assign`) |
| `openjev4b-lora-v2` | `AlexWortega/openjev`, `qwen3.5-4b-nli-v5`, commit `a204480` (MIT) | 153 projects, 39,483 pairs | comparison |
| `openjev4b-lora` | the same OpenJev checkpoint | 33 projects, 7,436 pairs | the yes/no check of an existing assignment |
| `qwen4b-lora` | `Qwen/Qwen3.5-4B`, fresh head | 33 projects, 7,436 pairs | comparison; fails when the options are long (see below) |

Every folder holds a complete model in `transformers` format (LoRA merged into the weights, bfloat16, 9.1 GB),
the tokenizer, `train_log.jsonl` and `train_result.json`. `SHA256SUMS` lists the checksums.

## Use

Place the classes of a Java project into a given list of microservices (no LLM involved; needs a GPU, the
weights take about 9 GB of memory):

```bash
pip install "decomp-verify[assign] @ git+https://github.com/Maxoven/decomp-verify"
decomp-verify assign --src path/to/java/project --services services.json --out assignment.json
```

`services.json` maps each service name to a short description (may be empty) or, better, to a few classes
that are already known to belong to it:

```json
{
  "catalog": {"description": "", "classes": ["Product", "Category", "CatalogService"]},
  "order":   {"description": "", "classes": ["Order", "LineItem", "OrderService"]},
  "account": {"description": "", "classes": ["Account", "AccountService", "AccountMapper"]}
}
```

The output lists the classes per service, a confidence per class and the classes the model is unsure about.
`--model-folder` selects another folder of this repository.

Loading a model directly:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo, folder = "maxoven/decomp-validators-qwen3.5-4b", "qwen4b-lora-v2"
tok = AutoTokenizer.from_pretrained(repo, subfolder=folder)
model = AutoModelForSequenceClassification.from_pretrained(repo, subfolder=folder, dtype="bfloat16")
```

Labels: 0 contradiction, 1 entailment, 2 neutral. The input is `Premise: {premise}\nHypothesis: {hypothesis}`
with right padding; the class is read from the last non-pad token. A decision is scored the way OpenJev does
it: one hypothesis per answer option, `The answer to "{question}" is {label}: {criterion}`, and the
probability of an option is its P(entailment) normalised over the options. The premise describes the
candidate microservice (name, member classes, the other services) and gives the class skeleton (name,
annotations, fields, method signatures) with the package name removed. The exact wording is in
`src/decomp_verify/verifiers.py` of the code repository.

## Training

- Data: (class, service) pairs mined from open-source Java microservice projects; a build module with its own
  sources counts as one service. First set: 33 projects selected from the dataset of d'Aragona et al. (MSR
  2024, CC BY 4.0), 8,415 pairs. Second set: those plus 120 projects found with the GitHub search API (Java,
  recognised licence, at least 30 stars; services are modules with an application entry point), 48,046 pairs
  from 153 projects, 28 of them held out for validation. None of the ten test applications is in the
  training data. The source code of the projects is not part of this repository.
- Each pair gives three rows: the yes/no question with both hypotheses, and a choice question. In the `-v2`
  models the options of the choice question are worded in one of three ways (bare service name, "The X
  microservice.", name with member classes).
- Recipe of the published OpenJev trainer: LoRA r=16, alpha 32, dropout 0.05 on the attention and MLP
  projections, head trained fully, lr 1e-4, cosine schedule, one epoch, seed 0, one NVIDIA GH200. First set:
  758 steps, about 40 minutes, last step kept. Second set: 4,218 steps, about 4 hours, the step with the best
  validation score kept (2,400 for `openjev4b-lora-v2`, 2,800 for `qwen4b-lora-v2`).

## Results

Ten Java applications with a reference decomposition made by people (four from Wang et al., ASE 2024, six
from Su et al., ASE 2026), skeleton only, package hidden.

Single questions, 6,758 yes/no pairs and 1,091 choice tasks (the options of the choice task list the member
classes of every reference service):

| Model | AUROC | Accuracy | F1 | ECE | Choice top-1 |
|---|---|---|---|---|---|
| OpenJev 4B as released | 0.955 | 0.899 | 0.775 | 0.091 | 0.895 |
| `openjev4b-lora` | 0.971 | 0.911 | 0.801 | 0.068 | 0.897 |
| `qwen4b-lora` | 0.975 | 0.937 | 0.844 | 0.044 | 0.326 |
| `openjev4b-lora-v2` | 0.952 | 0.858 | 0.715 | 0.128 | 0.919 |
| `qwen4b-lora-v2` | 0.975 | 0.922 | 0.813 | 0.065 | 0.933 |

Placing all classes with `decomp-verify assign`, share of classes that end in a reference service (1,091
classes; with three known classes per service, 949 remaining classes):

| Model | Services given by name only | Three known classes per service |
|---|---|---|
| OpenJev 4B as released | 0.778 | 0.763 |
| Qwen3.5-4B, not fine-tuned (answer read from the logits) | 0.796 | 0.838 |
| `openjev4b-lora` | 0.801 | 0.821 |
| `qwen4b-lora` | 0.757 | 0.412 |
| `openjev4b-lora-v2` | 0.704 | 0.833 |
| `qwen4b-lora-v2` | 0.785 | 0.873 |

Finding and moving misplaced classes (10 % of the classes moved to a wrong service, 3 seeds, 3,273
placements; the repair options list the member classes): assignment accuracy rose from 0.875 to 0.938 with
OpenJev as released, 0.933 with `openjev4b-lora`, 0.921 with `openjev4b-lora-v2` and 0.928 with
`qwen4b-lora-v2`.

## Limits

- No fine-tuned model repairs an existing assignment better than OpenJev as released.
- The larger training set did not improve the yes/no question; for the OpenJev base it made it worse
  (`openjev4b-lora-v2`). The gain of the `-v2` models on the choice question comes mainly from the three
  option wordings: a control run on the 33 projects with the same wordings reached 0.911 (OpenJev base) and
  0.924 (Qwen base).
- With service names only, every model places about 70-80 % of the classes correctly; give a few known
  classes per service where possible.
- `qwen4b-lora` fails when the options are long descriptions (0.326 and 0.412 above).
- One training run per model, labels come from module names, Java only, ten test applications.

## Licences

`Qwen/Qwen3.5-4B` is released under Apache-2.0 and `AlexWortega/openjev` under MIT; these weights are
derived from them.
