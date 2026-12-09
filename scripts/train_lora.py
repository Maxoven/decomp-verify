"""LoRA fine-tuning of a Qwen3.5 sequence classifier on the mined (class, service) pairs.

The recipe follows the published OpenJev trainer (code/train.py in AlexWortega/openjev): three labels
(0 contradiction, 1 entailment, 2 neutral), cross-entropy, LoRA r=16 / alpha=32 / dropout 0.05 on the attention
and MLP projections, the `score` head trained in full, vision tower untouched, cosine schedule with 3 % warm-up.
After training the adapter is merged and the model saved in the same layout as an OpenJev checkpoint, so the
existing validator code loads it unchanged.

    # OpenJev 4B + LoRA
    python scripts/train_lora.py --base AlexWortega/openjev --subfolder qwen3.5-4b-nli-v5 \
        --revision a20448012c213128955ca0c693e7c943865cab77 --out $FT/openjev4b-lora
    # untuned Qwen3.5-4B with a fresh 3-way head + the same LoRA
    python scripts/train_lora.py --base Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
        --out $FT/qwen4b-lora
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from decomp_verify.metrics import decision_metrics
from decomp_verify.traindata import (DECIDE_TEMPLATE, ENTAILMENT, NLI_TEMPLATE, Summaries, load_pairs,
                                     nli_examples, option_text, pair_item)

ID2LABEL = {0: "contradiction", 1: "entailment", 2: "neutral"}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv",
                "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="HF repository or local directory")
    ap.add_argument("--subfolder", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default="data/train/pairs.jsonl")
    ap.add_argument("--summaries", default="data/train/summaries")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=32, help="largest batch")
    ap.add_argument("--token-budget", type=int, default=9000,
                    help="a batch holds at most this many tokens after padding (4 rows of 837 tokens needed 16 GB)")
    ap.add_argument("--grad-accum", type=int, default=1, help="optimizer step every N batches")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--limit-pairs", type=int, default=0, help="train on a random subset of pairs (learning curve)")
    ap.add_argument("--no-rank", action="store_true", help="leave out the choice-question rows")
    ap.add_argument("--rank-wording", default="mixed", choices=["name", "sentence", "members", "mixed"],
                    help="how a service is described in the choice-question rows (the first run used: name)")
    ap.add_argument("--eval-choice", type=int, default=400,
                    help="validation classes for the choice question at every evaluation")
    ap.add_argument("--keep-last", action="store_true",
                    help="save the weights of the last step, not of the best evaluation")
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop early")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "w", encoding="utf-8")

    def emit(**row):
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    # ---------------------------------------------------------------------------------------------- data
    summaries = Summaries(Path(args.summaries))
    train_pairs = load_pairs(Path(args.pairs), "train")
    val_pairs = load_pairs(Path(args.pairs), "validation")
    if args.limit_pairs:
        train_pairs = random.Random(args.seed).sample(train_pairs, min(args.limit_pairs, len(train_pairs)))
    if args.eval_limit:  # whole classes (all pairs of a class), so that the choice question can be asked too
        by_class: dict[tuple, list[dict]] = {}
        for p in val_pairs:
            by_class.setdefault((p["project"], p["fqcn"]), []).append(p)
        keys = sorted(by_class)
        random.Random(args.seed).shuffle(keys)
        val_pairs = []
        for key in keys:
            if len(val_pairs) >= args.eval_limit:
                break
            val_pairs += by_class[key]
    rows = nli_examples(train_pairs, summaries, rank=not args.no_rank, rank_wording=args.rank_wording)

    kw = {k: v for k, v in (("subfolder", args.subfolder), ("revision", args.revision)) if v}
    tok = AutoTokenizer.from_pretrained(args.base, **kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"  # the head pools the last non-pad token
    ids = tok([t for t, _ in rows])["input_ids"]
    keep = [i for i, x in enumerate(ids) if len(x) <= args.max_len]
    data = [(ids[i], rows[i][1]) for i in keep]
    emit(event="data", train_pairs=len(train_pairs), val_pairs=len(val_pairs), rows=len(rows),
         dropped_too_long=len(rows) - len(keep), token_budget=args.token_budget, mean_tokens=float(np.mean([len(x) for x, _ in data])),
         max_tokens=max(len(x) for x, _ in data), positives=sum(lab == ENTAILMENT for _, lab in data))

    # --------------------------------------------------------------------------------------------- model
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=3, id2label=ID2LABEL, label2id={v: k for k, v in ID2LABEL.items()},
        dtype=torch.bfloat16, **kw)
    model.config.get_text_config().pad_token_id = tok.pad_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.nli_template = NLI_TEMPLATE
    model.config.use_cache = False
    if not args.no_grad_ckpt:
        # A batch of 16 short rows needed more than 95 GB without this (job 3696470): the linear-attention
        # layers keep large intermediates for the backward pass.
        model.gradient_checkpointing_enable()
        try:
            model.enable_input_require_grads()
        except (AttributeError, NotImplementedError):
            pass
    lora = dict(task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                target_modules=LORA_TARGETS, modules_to_save=["score"])
    try:
        model = get_peft_model(model, LoraConfig(exclude_modules=r".*visual.*", **lora))
    except TypeError:  # older peft without exclude_modules
        model = get_peft_model(model, LoraConfig(**lora))
    for name, p in model.named_parameters():
        if "visual" in name:
            p.requires_grad = False
        if p.requires_grad:
            p.data = p.data.float()  # train the small parts in fp32; the frozen body stays bf16 under autocast
    trainable = [p for p in model.parameters() if p.requires_grad]
    emit(event="model", base=args.base, subfolder=args.subfolder,
         trainable_params=sum(p.numel() for p in trainable), total_params=sum(p.numel() for p in model.parameters()),
         lora_modules=sum(1 for n, _ in model.named_modules() if n.endswith("lora_A")))
    model.to(device)

    def forward(batch_ids):
        width = max(len(x) for x in batch_ids)
        input_ids = torch.full((len(batch_ids), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch_ids), width), dtype=torch.long)
        for i, x in enumerate(batch_ids):
            input_ids[i, : len(x)] = torch.tensor(x)
            mask[i, : len(x)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits.float()

    # ---------------------------------------------------------------------------------------- evaluation
    val_items = [pair_item(p, summaries) for p in val_pairs]
    val_labels = [p["label"] for p in val_pairs]
    # The choice question on validation classes: the options are the services of the class's own pairs.
    groups: dict[tuple, list[dict]] = {}
    for p in val_pairs:
        groups.setdefault((p["project"], p["fqcn"]), []).append(p)
    choice_groups = [g for _, g in sorted(groups.items()) if len(g) >= 2 and sum(p["label"] for p in g) == 1]
    choice_groups = random.Random(args.seed).sample(choice_groups, min(args.eval_choice, len(choice_groups)))

    def evaluate() -> dict:
        from decomp_verify import verifiers
        from decomp_verify.verifiers import QUESTION, RUBRIC, build_state

        model.eval()
        previous, verifiers.HIDE_PACKAGE = verifiers.HIDE_PACKAGE, True
        texts = []
        for item in val_items:
            state = build_state(item, "members").strip()
            question = QUESTION.format(cls=item.cls.short, service=item.service)
            for answer in ("no", "yes"):
                hyp = DECIDE_TEMPLATE.format(instr=question, label=answer, crit=RUBRIC[answer])
                texts.append(NLI_TEMPLATE.format(premise=state, hypothesis=hyp))
        verifiers.HIDE_PACKAGE = previous
        enc = tok(texts, truncation=True, max_length=4096)["input_ids"]
        ent = []
        with torch.no_grad():
            for i in range(0, len(enc), 32):
                ent += torch.softmax(forward(enc[i:i + 32]), -1)[:, ENTAILMENT].tolist()
        probs = [ent[2 * i + 1] / max(ent[2 * i] + ent[2 * i + 1], 1e-9) for i in range(len(val_items))]
        result = decision_metrics(val_labels, probs, 0.5)
        # choice question, two wordings of the options
        from decomp_verify.verifiers import RANK_QUESTION, build_rank_state

        previous, verifiers.HIDE_PACKAGE = verifiers.HIDE_PACKAGE, True
        for wording in ("name", "members"):
            texts = []
            for group in choice_groups:
                item = pair_item(group[0], summaries)
                state = build_rank_state(item.app, item.cls).strip()
                for p in group:
                    hyp = DECIDE_TEMPLATE.format(instr=RANK_QUESTION.format(cls=item.cls.short), label=p["service"],
                                                 crit=option_text(p["service"], p["members"], wording))
                    texts.append(NLI_TEMPLATE.format(premise=state, hypothesis=hyp))
            enc = tok(texts, truncation=True, max_length=4096)["input_ids"]
            ent = []
            with torch.no_grad():
                for i in range(0, len(enc), 32):
                    ent += torch.softmax(forward(enc[i:i + 32]), -1)[:, ENTAILMENT].tolist()
            hits, at = 0, 0
            for group in choice_groups:
                scores = ent[at:at + len(group)]
                hits += group[max(range(len(group)), key=scores.__getitem__)]["label"]
                at += len(group)
            result[f"choice_{wording}"] = hits / max(len(choice_groups), 1)
        verifiers.HIDE_PACKAGE = previous
        result["choice_classes"] = len(choice_groups)
        result["selection"] = (result["auroc"] + result["choice_name"] + result["choice_members"]) / 3
        model.train()
        return result

    best = {"step": -1, "selection": -1.0, "state": None}

    def consider(step: int, result: dict) -> None:
        """Remember the trainable weights of the best evaluation so far."""
        if step > 0 and result["selection"] > best["selection"]:
            best.update(step=step, selection=result["selection"],
                        state={n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad})

    # ------------------------------------------------------------------------------------------ training
    def make_batches(rng: random.Random) -> list[list[int]]:
        """Rows of similar length together; a batch stops at --bs rows or --token-budget padded tokens.
        One forward pass costs about the same for 4 rows as for 16, so small batches are very slow here."""
        order = sorted(range(len(data)), key=lambda j: (len(data[j][0]), rng.random()))
        batches, current = [], []
        for j in order:
            width = len(data[j][0])  # the longest row of the batch, because the order is ascending
            if current and (len(current) >= args.bs or (len(current) + 1) * width > args.token_budget):
                batches.append(current)
                current = []
            current.append(j)
        if current:
            batches.append(current)
        rng.shuffle(batches)
        return batches

    rng = random.Random(args.seed)
    steps_per_epoch = math.ceil(len(make_batches(random.Random(args.seed))) / args.grad_accum)  # optimizer steps
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    warmup = max(1, int(0.03 * total))
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))

    emit(event="eval", step=0, **evaluate())
    model.train()
    step, seen, start, running = 0, 0, time.time(), []
    while step < total:
        batches = make_batches(rng)
        for batch in batches:
            if step >= total:
                break
            logits = forward([data[j][0] for j in batch])
            labels = torch.tensor([data[j][1] for j in batch], device=device)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            (loss / args.grad_accum).backward()
            running.append(loss.item())
            seen += 1
            if seen % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                emit(event="train", step=step, of=total, loss=float(np.mean(running[-25 * args.grad_accum:])),
                     lr=sched.get_last_lr()[0], minutes=(time.time() - start) / 60,
                     peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            if step % args.eval_every == 0 and step < total:
                result = evaluate()
                emit(event="eval", step=step, **result)
                consider(step, result)
    final = evaluate()
    emit(event="eval", step=step, final=True, **final)
    consider(step, final)
    if not args.keep_last and best["state"] is not None and best["step"] != step:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best["state"]:
                    p.copy_(best["state"][n].to(p.device))
        final = evaluate()
        emit(event="eval", step=best["step"], restored_best=True, **final)

    # ---------------------------------------------------------------------------------------------- save
    for p in trainable:
        p.data = p.data.to(torch.bfloat16)
    merged = model.merge_and_unload()
    merged.config.nli_template = NLI_TEMPLATE
    merged.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_result.json").write_text(json.dumps(
        {"args": vars(args), "final_validation": final, "steps": step, "saved_step": step if args.keep_last else best["step"],
         "minutes": (time.time() - start) / 60,
         "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30}, indent=2) + "\n", encoding="utf-8")
    emit(event="saved", out=str(out), peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30)


if __name__ == "__main__":
    main()
