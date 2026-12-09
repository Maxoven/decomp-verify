"""Smoke test of the reasoning mode of the Qwen3.5-4B validator (run by slurm/think_smoke.sbatch).

1. shows how the chat template opens the assistant turn with thinking on and off;
2. answers a few yes/no and choice questions with reasoning and prints probability, label, number of
   generated tokens and speed, and two of the reasoning texts;
3. checks whether prompts can be scored in a padded batch: the answer probabilities of eight prompts scored
   one at a time are compared with the same prompts in one left-padded batch (no reasoning).
"""
import json
import time

from decomp_verify.cli import get_classes, load_config
from decomp_verify.pairs import reference_choices, reference_pairs
from decomp_verify.reference import load_reference
from decomp_verify.verifiers import QUESTION, RUBRIC, LogitVerifier, build_state

APP = "jpetstore"
cfg = load_config("configs/qwen4b_think.toml")
verifier = LogitVerifier(context="members", **cfg["logit"])
tok, model, torch = verifier.tok, verifier.model, verifier.torch

messages = [{"role": "system", "content": verifier.SYSTEM}, {"role": "user", "content": "QUESTION"}]
for thinking in (True, False):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    print(f"template tail, enable_thinking={thinking}: {text[-120:]!r}")
print("think tokens:", verifier._think_open, verifier._think_close, "| yes ids", verifier._token_ids("yes"),
      "| no ids", verifier._token_ids("no"))

ref, classes = load_reference(APP), get_classes(APP)
pairs = reference_pairs(ref, classes)
pairs = [p for p in pairs if p[1] == 1][:5] + [p for p in pairs if p[1] == 0][:7]

start = time.perf_counter()
decisions = verifier.score([item for item, _ in pairs])
elapsed = time.perf_counter() - start
for (item, label), d in zip(pairs, decisions):
    print(f"label={label} p_yes={d.p_yes:.3f} {item.cls.short} -> {item.service} | {json.dumps(d.raw)} "
          f"| {d.seconds:.1f} s")
print(f"yes/no: {len(decisions)} decisions, {elapsed:.1f} s, {verifier.generated_tokens} generated tokens, "
      f"{verifier.generated_tokens / elapsed:.1f} tokens/s, forced closes {verifier.forced_closes}, "
      f"direct answers {verifier.direct_answers}")

before = verifier.generated_tokens
start = time.perf_counter()
for cls, services, correct in reference_choices(ref, classes)[:4]:
    probs = verifier.rank(APP, [cls], services)[0]
    print(f"choice {cls.short}: chosen={max(probs, key=probs.get)} correct={sorted(correct)} "
          f"p={ {k: round(v, 3) for k, v in probs.items()} } | {json.dumps(verifier.last)}")
print(f"choice: 4 decisions, {time.perf_counter() - start:.1f} s, {verifier.generated_tokens - before} tokens")

for sample in verifier.samples[:2]:
    print("\n--- reasoning sample", {k: v for k, v in sample.items() if k != "text"})
    print(sample["text"][:3000])

# 3) Can prompts be scored in one padded batch?
print("\n--- padded batch check (no reasoning)")
prompts = []
for item, _ in pairs[:8]:
    user = (build_state(item, "members") + "\n\n" + QUESTION.format(cls=item.cls.short, service=item.service)
            + f"\nyes: {RUBRIC['yes']}\nno: {RUBRIC['no']}\nAnswer with one word: yes or no.")
    prompts.append(tok.apply_chat_template(
        [{"role": "system", "content": verifier.SYSTEM}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False))
yes, no = verifier._token_ids("yes"), verifier._token_ids("no")


def p_yes(logits):
    scores = torch.stack([torch.logsumexp(logits[yes], dim=0), torch.logsumexp(logits[no], dim=0)])
    return float(torch.softmax(scores, dim=0)[0])


single = []
start = time.perf_counter()
with torch.inference_mode():
    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(verifier.device)
        single.append(p_yes(model(input_ids=ids).logits[0, -1].float()))
t_single = time.perf_counter() - start
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
enc = tok(prompts, return_tensors="pt", add_special_tokens=False, padding=True).to(verifier.device)
start = time.perf_counter()
with torch.inference_mode():
    logits = model(**enc).logits[:, -1].float()
t_batch = time.perf_counter() - start
batch = [p_yes(row) for row in logits]
lengths = enc["attention_mask"].sum(dim=1).tolist()
for n, a, b in zip(lengths, single, batch):
    print(f"tokens={n} single={a:.4f} batch={b:.4f} diff={abs(a - b):.4f}")
print(f"max difference {max(abs(a - b) for a, b in zip(single, batch)):.4f}; "
      f"one at a time {t_single:.2f} s, one batch {t_batch:.2f} s")
print(json.dumps({k: v for k, v in verifier.usage().items() if k != "samples"}))
