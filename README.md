# Can a Small Calibrated Model Verify LLM Microservice Decompositions?

Code and data for my master's thesis at LUT University (Software Engineering).

Public copy of the code, data and results: https://github.com/Maxoven/decomp-verify (written from the working
repository with `scripts/publish_public.sh`). Fine-tuned validators, the artifact of the thesis:
https://huggingface.co/maxoven/decomp-validators-qwen3.5-4b.

An LLM decomposes a Java monolith into microservices. A small calibrated decision model
([OpenJev](https://huggingface.co/AlexWortega/openjev)) validates the LLM's decisions with narrow typed
questions and returns a probability for each. Low-probability decisions go back to the LLM.

## The pipeline

| Step | What happens | Who |
|---|---|---|
| 1. Skeleton | Every class with its constants, fields, method signatures, the classes it uses and the database tables it touches | parser, no model |
| 2. Descriptions | One short description per class and per method. One call per class; the model sees only that class's source and is told nothing about microservices | LLM |
| 3. Service list | The LLM proposes which microservices should exist. The validator scores the whole list, P(suitable), and finds classes without a clear home. A low-scoring list is proposed again with that feedback | LLM + validator |
| 4. Assignment | The LLM puts every class into a microservice. The validator scores every assignment, P(belongs). Low-scoring assignments go back for repair and are checked again | LLM + validator |

The unit of assignment is the class. Methods are not assigned separately, but their descriptions are part of
what the validator reads about a class.

- **RQ1:** How much does adding OpenJev as a validator improve the resulting decomposition?
- **RQ2:** How does that compare with a conventional LLM validator, in quality, cost and latency?

## Status

| Part | State |
|---|---|
| Reference decompositions: 4 ASE 2024 apps (147 classes) and 6 MicroAgent apps (960 classes) | in the repo, checked against the sources |
| Step 1, skeletons | generated for all 147 classes (998 methods) |
| Step 2, descriptions | generated with DeepSeek-V4.1-Flash for all 147 classes (`data/descriptions/deepseek-flash-v1/`) |
| Steps 3 and 4 | implemented; tested with a scripted LLM and an oracle validator only |
| Validators: OpenJev, LLM, random control | implemented; OpenJev pilot run on Roihu 26.11.2026 (see below) |
| Metrics: MoJoFM, c2c coverage, assignment accuracy/F1, AUROC, ECE, Brier | implemented; MoJo checked by brute force on every partition of up to 6 objects |
| Roihu job scripts | smoke test and pilot run; work unchanged on the ARM GPU nodes |

DeepSeek-V4.1-Flash describes and proposes; its key is read from the `DEEPSEEK_API_KEY` environment variable.
Still open: which API model is the conventional LLM validator.

## Layout

```
src/decomp_verify/
  javasrc.py     step 1: Java source -> skeleton (tree-sitter)
  describe.py    step 2: LLM descriptions per class and method
  proposer.py    steps 3-4: service list, assignment, repair prompts
  verifiers.py   OpenJev / LLM / random validators, three question types
  pipeline.py    steps 3-4 with full logging
  reference.py   reference decompositions (a class may belong to several services, or to none)
  metrics.py     decomposition metrics and decision metrics
  pairs.py       labelled tasks for scoring a validator on its own (pilot)
  cli.py         command line
configs/         settings (models, thresholds, rounds)
data/            reference data, skeletons, descriptions (see data/README.md)
scripts/         fetch_apps.sh clones the four monoliths at pinned commits
slurm/           batch scripts for CSC Roihu
tests/           unit tests
```

## Setup (laptop)

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

Steps 1 and 2 need the Java sources:

```bash
./scripts/fetch_apps.sh
decomp-verify summarize                              # step 1 -> data/summaries/
decomp-verify describe --tag <name> --config configs/local.toml   # step 2 -> data/descriptions/<name>/
```

## How the validator is asked

Three typed questions, each answered with probabilities and nothing generated:

| Question | Used in | Answer |
|---|---|---|
| Is this list of microservices a suitable decomposition for the application? | step 3 | P(yes) |
| Which microservice does this class belong to? | step 3 (finding classes without a home), pilot | probability per service |
| Does this class belong in this microservice? | step 4 | P(yes) |

For OpenJev every answer option becomes one NLI hypothesis; the probability is P(entailment) normalised over
the options, as in the model authors' own `decide()`.

## Experiments

### 1. Pilot: can OpenJev judge at all? (go/no-go gate)

No proposer involved. Tasks are built from the reference decompositions:

```bash
decomp-verify score-pairs  --verifier openjev   # 532 pairs: does this class belong in this service?
decomp-verify score-choice --verifier openjev   # 133 classes: which of the reference services?
```

`--context name|members` controls what the validator knows about a service (its name only, or name plus its
other classes). `--descriptions <tag>` switches the class text from skeleton-only to LLM-described.
Comparing these shows how much of the result comes from matching names.

If AUROC is near 0.5 and choice accuracy is near chance, the pipeline experiments make no sense before the
question format (or the model) is changed.

First pilot, 26.11.2026 (skeleton-only class text, no LLM descriptions; all four applications pooled):

| Checkpoint | Service context | Yes/no AUROC | Yes/no accuracy | ECE | Choice top-1 accuracy |
|---|---|---|---|---|---|
| 2B | name only | 0.773 | 0.703 | 0.189 | 0.880 |
| 2B | name + its classes | 0.846 | 0.793 | 0.132 | 0.865 |
| 4B | name only | 0.861 | 0.812 | 0.112 | 0.910 |
| 4B | name + its classes | 0.928 | 0.877 | 0.063 | 0.940 |

Chance for the choice task is 0.20 to 0.33. This is the easy setting: reference services with their reference
names and members, and package names that partly give the service away. A variant with the package hidden
has not been run yet.

Second round, same day: LLM-written descriptions (tag `deepseek-flash-v1`), and the untuned base model
Qwen3.5-4B used as a validator through its answer-token probabilities (`--verifier logit`). Yes/no task,
service context = name + its classes:

| Validator | Class text | AUROC | Accuracy | F1 | ECE | Choice top-1 |
|---|---|---|---|---|---|---|
| OpenJev 4B | skeleton | 0.928 | 0.877 | 0.805 | 0.063 | 0.940 |
| OpenJev 4B | + descriptions | 0.930 | 0.866 | 0.797 | 0.070 | 0.947 |
| Qwen3.5-4B base | skeleton | 0.926 | 0.812 | 0.635 | 0.173 | 0.955 |
| Qwen3.5-4B base | + descriptions | 0.906 | 0.813 | 0.640 | 0.156 | 0.955 |
| OpenJev 2B | skeleton | 0.846 | 0.793 | 0.701 | 0.132 | 0.865 |
| OpenJev 2B | + descriptions | 0.818 | 0.755 | 0.670 | 0.182 | 0.872 |

The untuned base model ranks placements as well as OpenJev 4B; OpenJev is better calibrated and better at the
fixed 0.5 threshold. The base model has not yet been scored with a tuned threshold or temperature scaling.
Descriptions did not help on these tasks.

### 2. Pipeline: three configurations plus a control

```bash
decomp-verify run --app jpetstore --mode none    --descriptions <tag>   # (1) proposer only
decomp-verify run --app jpetstore --mode openjev --descriptions <tag>   # (2) + OpenJev validator
decomp-verify run --app jpetstore --mode llm     --descriptions <tag>   # (3) + LLM validator
decomp-verify run --app jpetstore --mode random  --descriptions <tag>   # control: answers at random
```

Each run writes `result.json` (every service-list attempt with its score, initial and final decomposition,
metrics against the reference, every move, token counts, seconds), `service_list_attempts.json`,
`decisions.jsonl` and `llm_calls.jsonl` (all prompts and replies).

The random control exists because configuration 1 has no second pass at all: without it, an improvement in
configuration 2 could come from proposing or repairing again and not from the validator's judgement.

### 3. Step 4 in isolation: reference services and injected errors

```bash
decomp-verify run --app jpetstore --mode openjev --services reference --inject 0.1 --descriptions <tag>
```

`--services reference` skips step 3 and assigns into the engineers' services; `--inject` moves that share of
correctly placed classes to a random wrong service before validation. First results (26.11.2026, 4 apps x 3
seeds, 399 placements per condition, validator moves rejected classes itself):

| Injected | Validator | Fixed | Correct ones broken | Accuracy start -> end |
|---|---|---|---|---|
| 0 % | OpenJev 4B | 0 of 3 | 6 | 0.992 -> 0.977 |
| 0 % | Qwen3.5-4B base | 0 of 3 | 24 | 0.992 -> 0.932 |
| 10 % | OpenJev 4B | 29 of 37 | 6 | 0.907 -> 0.965 |
| 10 % | Qwen3.5-4B base | 31 of 37 | 22 | 0.907 -> 0.930 |
| 10 % | random | | | 0.910 -> 0.876 |
| 30 % | OpenJev 4B | 83 of 115 | 4 | 0.712 -> 0.910 |
| 30 % | Qwen3.5-4B base (11 of 12 runs) | 77 of 101 | 9 | 0.713 -> 0.906 |
| 30 % | random | | | 0.715 -> 0.688 |

The same experiment on the six MicroAgent applications (27.11.2026, 958 scored classes, see `data/README.md`):

| Injected | Validator | Fixed | Correct ones broken | Accuracy start -> end |
|---|---|---|---|---|
| 0 % | OpenJev 4B | 2 of 22 | 11 | 0.977 -> 0.968 |
| 0 % | Qwen3.5-4B base | 1 of 22 | 39 | 0.977 -> 0.937 |
| 10 % | OpenJev 4B | 221 of 352 | 28 | 0.878 -> 0.945 |
| 10 % | Qwen3.5-4B base | 236 of 352 | 120 | 0.878 -> 0.918 |
| 10 % | random | | | 0.876 -> 0.833 |
| 30 % | OpenJev 4B (17 of 18 runs) | 556 of 809 | 16 | 0.678 -> 0.893 |
| 30 % | Qwen3.5-4B base (17 of 18 runs) | 617 of 809 | 95 | 0.678 -> 0.886 |
| 30 % | random | | | 0.683 -> 0.652 |

GPU energy per decision (power sampled every second, model loading included): OpenJev about 58-65 J, base Qwen
65-91 J; OpenJev runs batched and the base model does not, so this is not yet a like-for-like comparison.
`scripts/injection_table.py` builds these tables from the run folders.

In gulimall and youlai-mall the package name contains the service name for most classes. With the package
hidden from the validator (`--hide-package`), accuracy after validation at 10 % injected errors drops from
0.963 to 0.938 (gulimall) and 0.949 to 0.926 (youlai-mall) for OpenJev, and from 0.949 to 0.835 and 0.929 to
0.897 for the base model, which on gulimall then ends below the starting 0.890.

With the proposer's own service lists (no injection) neither validator changed the result: most of the
proposer's errors come from the service list, not from single placements.

### 4. Energy and speed of the validators on their own

`scripts/energy_bench.py` (`sbatch slurm/energy.sbatch`): each validator loaded once, the same 400 yes/no
questions three times, GPU power sampled every 100 ms. Result of 27.11.2026 on one GH200 (idle 150 W):

| Configuration | Passes per decision | Time per decision | Energy per decision | Above idle |
|---|---|---|---|---|
| OpenJev 4B, one prompt at a time | 2 | 0.75 s | 133 J | 20.4 J |
| Qwen3.5-4B base (logit), one prompt at a time | 1 | 0.31 s | 59 J | 11.8 J |
| OpenJev 4B, batches of 16 | 2 | 0.089 s | 47 J | 33.8 J |

Like for like OpenJev costs about twice the base model (one pass per answer option); batched it is the
cheapest, but the base model has not been batched.

### 5. Fine-tuning the validator on code

Pairs mined from 33 open-source microservice projects (`decomp-verify build-train`, 8,415 pairs, none of the
ten test applications), LoRA after the published OpenJev recipe (`scripts/train_lora.py`,
`slurm/train_lora.sbatch`). First run, 3-4.12.2026, tested on all ten applications with skeleton-only class
text and package names hidden (`slurm/eval_ft.sbatch`; 6,758 yes/no pairs, 1,091 choice tasks):

| Model | AUROC | Accuracy | F1 | ECE | Choice top-1 |
|---|---|---|---|---|---|
| OpenJev 4B as is | 0.955 | 0.899 | 0.775 | 0.091 | 0.895 |
| OpenJev 4B + LoRA | 0.971 | 0.911 | 0.801 | 0.068 | 0.897 |
| Qwen3.5-4B + LoRA (fresh head) | 0.975 | 0.937 | 0.844 | 0.044 | 0.326 |

The fine-tuned plain Qwen is best on the yes/no question but fails on the choice question, whose options are
worded differently from the training rows; OpenJev keeps working there. The fine-tuned models of both runs
are kept as a thesis artifact at https://huggingface.co/maxoven/decomp-validators-qwen3.5-4b (public; see
`runs/ft_models/README.md`).

The injected-error experiment with these models (4.12.2026, `scripts/run_injection.py`,
`slurm/inject_ft.sbatch`): reference services, all ten applications, 3 seeds, 3,273 scored placements per
condition. Unlike section 3 there are no LLM descriptions, the package name is hidden from the validator and
the validator sees a service as its name and member classes. The proposer's assignments are cached, so every
validator starts from the same point.

| Injected | Validator | Fixed | Correct ones broken | Accuracy start -> end | Rejections: precision / recall | Best-ranked service correct |
|---|---|---|---|---|---|---|
| 0 % | OpenJev 4B as is | 13 of 93 | 61 | 0.972 -> 0.957 | 0.116 / 0.237 | |
| 0 % | OpenJev 4B + LoRA | 1 of 93 | 47 | 0.972 -> 0.958 | 0.109 / 0.151 | |
| 0 % | Qwen3.5-4B + LoRA | 8 of 93 | 65 | 0.972 -> 0.954 | 0.104 / 0.226 | |
| 0 % | random | 0 of 93 | 151 | 0.972 -> 0.925 | | |
| 10 % | OpenJev 4B as is | 230 of 408 | 48 | 0.875 -> 0.931 | 0.675 / 0.691 | 0.855 |
| 10 % | OpenJev 4B + LoRA | 216 of 408 | 47 | 0.875 -> 0.927 | 0.703 / 0.662 | 0.830 |
| 10 % | Qwen3.5-4B + LoRA | 213 of 408 | 60 | 0.875 -> 0.922 | 0.643 / 0.745 | 0.753 |
| 10 % | random | 4 of 408 | 138 | 0.875 -> 0.834 | | |
| 30 % | OpenJev 4B as is | 598 of 1,054 | 32 | 0.678 -> 0.851 | 0.870 / 0.714 | 0.826 |
| 30 % | OpenJev 4B + LoRA | 576 of 1,054 | 34 | 0.678 -> 0.844 | 0.893 / 0.694 | 0.831 |
| 30 % | Qwen3.5-4B + LoRA | 626 of 1,054 | 45 | 0.678 -> 0.855 | 0.877 / 0.810 | 0.776 |
| 30 % | random | 11 of 1,054 | 114 | 0.678 -> 0.647 | | |

"Best-ranked service correct": for rejected placements that were really wrong, how often the validator's
first choice of a new service is a correct one. The three models end within one percentage point of each
other: the fine-tuning raised the yes/no AUROC inside the pipeline (0.920 -> 0.942 at 10 %) but not the
accuracy after repair. Wording the repair options as bare service names, as in the training rows, changed
nothing (end accuracy at 10 %: 0.927 / 0.928 / 0.922; at 30 %: 0.847 / 0.845 / 0.852). Full output, also
per application set, in `runs/ft_inject/roihu_table.txt`; the runs without a validator and with the random
one are in `runs/ft_inject/`.

Second run, 9.12.2026: a larger training set and a changed recipe. `scripts/find_github_projects.py` and
`scripts/mine_github.py` add 120 projects found with the GitHub search API (Java, recognised licence, at
least 30 stars; a service is a build module with an application entry point; demo modules, libraries,
collections of examples, copies and look-alikes of the test applications are filtered out, 34 repositories
were excluded by hand). Together with the 33 projects of the first run: 153 projects, 48,046 pairs
(`data/train/stats.json`), 28 projects held out for validation. In the training rows the options of the
choice question are now worded in one of three ways (bare name, "The X microservice.", name with member
classes), the model is evaluated every 400 steps and the best step is kept. About 4 hours per model.

| Model | Training projects | AUROC | Accuracy | F1 | ECE | Choice top-1 |
|---|---|---|---|---|---|---|
| OpenJev 4B + LoRA v2 | 153 | 0.952 | 0.858 | 0.715 | 0.128 | 0.919 |
| Qwen3.5-4B + LoRA v2 | 153 | 0.975 | 0.922 | 0.813 | 0.065 | 0.933 |
| control: OpenJev 4B, new recipe | 33 | 0.969 | 0.910 | 0.796 | 0.070 | 0.911 |
| control: Qwen3.5-4B, new recipe | 33 | 0.972 | 0.937 | 0.837 | 0.047 | 0.924 |

The three option wordings repaired the choice question of the fine-tuned plain Qwen (0.326 -> 0.924 on the
same 33 projects). Five times more training pairs added little on top of that (choice 0.924 -> 0.933) and
made the yes/no question of the OpenJev-based model worse (AUROC 0.969 -> 0.952: it accepts more classes that
belong elsewhere, 842 false acceptances against 470 for the first run).

Injected errors again, now also with repair options that list the member classes of every service
(`slurm/inject_ft.sbatch <tag> <config> members`); accuracy after validation, start 0.875 at 10 % and 0.678
at 30 %, 3 seeds, 3,273 placements:

| Validator | 10 %, options "The X microservice." | 10 %, options with members | 30 %, "The X microservice." | 30 %, with members |
|---|---|---|---|---|
| OpenJev 4B as is | 0.931 | 0.938 | 0.851 | 0.863 |
| OpenJev 4B + LoRA (first run) | 0.927 | 0.933 | 0.844 | 0.861 |
| Qwen3.5-4B + LoRA (first run) | 0.922 | 0.876 | 0.855 | 0.704 |
| OpenJev 4B + LoRA v2 | 0.901 | 0.921 | 0.810 | 0.827 |
| Qwen3.5-4B + LoRA v2 | 0.916 | 0.928 | 0.842 | 0.844 |
| control: OpenJev 4B, new recipe, 33 projects | | 0.936 | | 0.846 |
| control: Qwen3.5-4B, new recipe, 33 projects | | 0.930 | | 0.853 |

Listing the members helps every validator except the first fine-tuned Qwen, which had never seen such
options. No fine-tuned model repairs better than OpenJev as released. Full output:
`runs/ft_inject/roihu_table_v2.txt`.

### 6. The generative baseline with reasoning switched on

Qwen3.5-4B can write a reasoning block before it answers (`enable_thinking` in its chat template). In the
experiments above it was switched off. `configs/qwen4b_think.toml` switches it on: the model first writes up
to 1,024 reasoning tokens (greedy decoding, 32 questions in one batch), the block is closed, and the answer
is read from the logits of the answer tokens as before (`LogitVerifier` in `src/decomp_verify/verifiers.py`).
Runs of 9.12.2026: `slurm/think_compare.sbatch`, `slurm/energy.sbatch`.

Energy and time per decision, same 400 yes/no questions as in section 4 (job 3802730, one GH200):

| Qwen3.5-4B, answer from logits | s / decision | J / decision | J above idle | Reasoning tokens |
|---|---|---|---|---|
| no reasoning, one at a time | 0.31 | 60 | 12 | 0 |
| reasoning, batches of 32 (192 questions) | 2.02 | 628 | 305 | 902 |
| reasoning, one at a time (24 questions) | 45.6 | 8,239 | 988 | 881 |

Quality against the reference decompositions (skeleton only, package hidden). The reasoning run answered a
random sample of at most 250 pairs per application (1,898 pairs) and all 1,091 choice tasks; every validator
is scored on those same questions (`scripts/compare_pilot.py`):

| Validator | AUROC | Accuracy | F1 | ECE | Choice top-1 |
|---|---|---|---|---|---|
| Qwen3.5-4B, no reasoning | 0.918 | 0.872 | 0.708 | 0.049 | 0.905 |
| Qwen3.5-4B, reasoning | 0.922 | 0.879 | 0.712 | 0.110 | 0.933 |
| OpenJev 4B as is | 0.941 | 0.888 | 0.791 | 0.052 | 0.896 |

Injected errors, reference services, all ten applications, seed 0 (1,091 placements per rate):

| Injected | Validator | Fixed | Correct ones broken | Accuracy start -> end | Rejections: precision / recall | s / decision |
|---|---|---|---|---|---|---|
| 10 % | Qwen3.5-4B, no reasoning | 81 of 133 | 91 | 0.878 -> 0.869 | 0.351 / 0.842 | 0.24 |
| 10 % | Qwen3.5-4B, reasoning | 87 of 133 | 105 | 0.878 -> 0.862 | 0.347 / 0.865 | 2.82 |
| 10 % | OpenJev 4B as is | 77 of 133 | 16 | 0.878 -> 0.934 | 0.667 / 0.692 | 0.08 |
| 30 % | Qwen3.5-4B, no reasoning | 239 of 350 | 79 | 0.679 -> 0.826 | 0.610 / 0.943 | 0.22 |
| 30 % | Qwen3.5-4B, reasoning | 269 of 350 | 93 | 0.679 -> 0.841 | 0.643 / 0.966 | 2.32 |
| 30 % | OpenJev 4B as is | 206 of 350 | 10 | 0.679 -> 0.859 | 0.886 / 0.734 | 0.08 |

Reasoning costs about ten times the energy and seven to twelve times the time of the same model without it,
and changes the quality little: the choice question improves (0.905 -> 0.933), the yes/no ranking stays the
same, the calibration gets worse (the probabilities move to 0 and 1), and the model still rejects too many
correct placements. In 42 % of the yes/no questions the reasoning did not finish within 1,024 tokens and was
cut off before the answer.

### 7. The validator on its own: `decomp-verify assign`

The fine-tuned models can place classes without an LLM (`src/decomp_verify/assign.py`):

```bash
pip install "decomp-verify[assign] @ git+https://github.com/Maxoven/decomp-verify"
decomp-verify assign --src path/to/java/project --services services.json --out assignment.json
```

`services.json` maps a service name to a description (may be empty) or to
`{"description": "...", "classes": ["KnownClass", ...]}`; `examples/jpetstore_services.json` is an example.
The model is downloaded from https://huggingface.co/maxoven/decomp-validators-qwen3.5-4b (folder
`qwen4b-lora-v2` by default, `--model-folder` for another one). Every class is first placed with the choice
question; then every placement is checked with the yes/no question and rejected classes are ranked again
against the current members of the services.

Measured on the ten applications with the reference services (`scripts/assign_bench.py`,
`slurm/assign_bench.sbatch`): share of classes that end in a reference service, when the services are given
by name only (1,091 classes) and when three classes of every service are known (949 remaining classes).

| Validator | Names only | Three known classes per service |
|---|---|---|
| OpenJev 4B as is | 0.778 | 0.763 |
| Qwen3.5-4B, no reasoning, answer from logits | 0.796 | 0.838 |
| OpenJev 4B + LoRA (first run) | 0.801 | 0.821 |
| Qwen3.5-4B + LoRA (first run) | 0.757 | 0.412 |
| OpenJev 4B + LoRA v2 | 0.704 | 0.833 |
| Qwen3.5-4B + LoRA v2 | 0.785 | 0.873 |
| control: OpenJev 4B, new recipe, 33 projects | 0.764 | 0.812 |
| control: Qwen3.5-4B, new recipe, 33 projects | 0.798 | 0.862 |

With names only all validators are close to each other; with a few known classes per service the fine-tuned
Qwen v2 is the best and about three times faster than the generative Qwen (0.19 s against 0.6 s per class
for the whole procedure). Extra passes that rank every class again against the current members (`--refine`)
did not help: 0.778 -> 0.742 for OpenJev as is and 0.785 -> 0.781 for Qwen v2 with names only.

### How quality is measured

- **Final decomposition against the reference:** MoJoFM, c2c coverage, share of classes in the right service.
  The LLM's service names are matched to the reference services by maximum overlap first.
- **Each validator decision against the reference:** was the assignment it scored actually right? Gives
  AUROC and calibration (ECE, Brier).
- **Service-list score (step 3):** only four reference lists exist, so this is evaluated indirectly: does a
  higher list score go with a better final decomposition, across several proposed lists per application.
- **Cost and latency:** LLM tokens and validator seconds per decomposition.

## Running on CSC Roihu

Project `project_2022875` (student project, valid until 23.05.2027): 10,000 GPU BU = 50 GPU-hours on one GH200.
The GPU nodes are ARM (aarch64); PyTorch comes from CSC's `python-pytorch` module.

```bash
# on roihu-gpu.csc.fi (SSH, or "Login node shell" in the web interface), once:
git clone https://github.com/Maxoven/decomp-verify.git masters_thesis && cd masters_thesis
bash slurm/setup_env.sh

sbatch slurm/smoke_gpu.sbatch                      # 15-minute test queue: loads the model, asks each question type
sbatch slurm/pilot.sbatch                          # the pilot with the 2B checkpoint
sbatch slurm/pilot.sbatch configs/openjev_4b.toml  # and with the 4B checkpoint
```

Logs go to `logs/`, results to `/scratch/project_2022875/runs/`. Check the balance with `csc-projects`.

## Notes on the metrics

- The published reference lets some classes belong to several services (e.g. `BaseEntity` in PetClinic) and
  marks others as "not in microservice". MoJoFM needs a partition, so two values are reported: `mojofm`
  (shared classes resolved in the candidate's favour) and `mojofm_unique_only` (only classes with exactly one
  correct service). The second involves no judgement call.
- c2c coverage follows the study's own script (thresholds 0.5, 0.33, 0.1).
- `tests/test_metrics.py` can also compare MoJoFM with the MoJo jar from the study's replication package
  (`MOJO_JAR=/path/to/MoJo-1.0-SNAPSHOT.jar pytest`). That comparison has not been run yet.

## Sources

- Wang, Bornais & Rubin, *Microservice Decomposition Techniques: An Independent Tool Comparison*, ASE 2024:
  benchmark applications and reference decompositions.
- AlexWortega/openjev (MIT): the validator model, pinned to commit `a20448012c213128955ca0c693e7c943865cab77`.
- Wen & Tzerpos, *An Effectiveness Measure for Software Clustering Algorithms*, IWPC 2004: MoJoFM.
