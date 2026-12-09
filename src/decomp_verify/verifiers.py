"""Validators. Each one can answer three kinds of typed question:

* ``score_list`` - is this list of microservices a suitable decomposition for this application?  -> P(yes)
                   (step 3 of the pipeline: checked before any class is assigned)
* ``rank``       - which of these microservices does this class belong to?  -> probability per service
                   (used in step 3 to find classes without a clear home, and in the pilot)
* ``score``      - does this class belong in this microservice?  -> P(yes)
                   (step 4: checked for every assignment the proposer makes)

Implementations:

* ``OpenJevVerifier`` - the small calibrated decision model (AlexWortega/openjev), one forward pass per option.
* ``LLMVerifier``     - a general-purpose chat LLM asked for probabilities (the conventional baseline of RQ2).
* ``RandomVerifier``  - answers at random. Control for RQ1: it separates the effect of the validator's
                        judgement from the effect of simply running another proposal or repair round.
* ``FunctionVerifier``- wraps Python functions (tests, oracle upper bound).
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol, Sequence

from .javasrc import ClassInfo
from .llm import ChatLLM, parse_json

QUESTION = 'Does the class {cls} belong in the microservice "{service}"?'
RUBRIC = {
    "yes": "The class's responsibilities, collaborators and data fit this microservice.",
    "no": "The class fits a different microservice better, or does not belong to this one.",
}
RANK_QUESTION = "Which microservice does the class {cls} belong to?"
LIST_QUESTION = "Is this list of microservices a suitable decomposition for the application?"
LIST_RUBRIC = {
    "yes": "Each microservice covers one distinct business capability, every class has a clear home in one "
           "of them, and the microservices do not overlap.",
    "no": "Some classes have no fitting microservice, a microservice is redundant or too broad, or the "
          "microservices overlap.",
}
HIDE_PACKAGE = False  # set by --hide-package: the validator does not see package names (they can name the service)
RANK_BY_NAME = False  # OpenJev ranking: an option is the bare service name (as in the fine-tuning rows), not its description
LIST_STATE_BUDGET = 9000  # characters; keeps the whole application inside one 4,096-token window


@dataclass
class VerifyItem:
    app: str
    cls: ClassInfo
    service: str
    description: str = ""  # what the service is responsible for
    members: Sequence[str] = ()  # short names of the *other* classes currently placed in the service
    other_services: Sequence[str] = ()  # names of the alternative services


@dataclass
class Decision:
    fqcn: str
    service: str
    p_yes: float
    seconds: float = 0.0
    raw: dict = field(default_factory=dict)


@dataclass
class ListDecision:
    p_yes: float
    seconds: float = 0.0
    raw: dict = field(default_factory=dict)


def build_state(item: VerifyItem, context: str = "description+members") -> str:
    """Text for ``score``. ``context`` is 'name', 'description', 'members' or 'description+members'."""
    lines = [f"A monolithic Java application ({item.app}) is being split into microservices.",
             f'Candidate microservice: "{item.service}".']
    if "description" in context and item.description:
        lines.append(f"Responsibility of this microservice: {item.description}")
    if "members" in context and item.members:
        lines.append("Other classes placed in this microservice: " + ", ".join(item.members))
    if item.other_services:
        lines.append("The other microservices are: " + ", ".join(item.other_services) + ".")
    lines += ["", "Class under review:", item.cls.summary(hide_package=HIDE_PACKAGE)]
    return "\n".join(lines)


def build_rank_state(app: str, cls: ClassInfo) -> str:
    return (f"A monolithic Java application ({app}) is being split into microservices.\n\n"
            f"Class under review:\n{cls.summary(hide_package=HIDE_PACKAGE)}")


def build_list_state(app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, str],
                     budget: int = LIST_STATE_BUDGET) -> str:
    """Text for ``score_list``: one line per class, then the proposed services."""
    service_lines = [f'- "{name}": {description}' for name, description in services.items()]
    head = f"A monolithic Java application ({app}) is being split into microservices.\n\nIts classes:\n"
    tail = "\n\nProposed microservices:\n" + "\n".join(service_lines)
    names = sorted(classes)
    per_class = max(40, (budget - len(head) - len(tail)) // max(len(names), 1) - 3)
    return head + "\n".join("- " + classes[n].one_line(per_class) for n in names) + tail


class Verifier(Protocol):
    name: str

    def score(self, items: Sequence[VerifyItem]) -> list[Decision]: ...

    def rank(self, app: str, classes: Sequence[ClassInfo], services: Mapping[str, str]) -> list[dict[str, float]]: ...

    def score_list(self, app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, str]) -> ListDecision: ...

    def usage(self) -> dict: ...


class OpenJevVerifier:
    """Typed decisions with openjev, scored the way ``OpenJev.decide`` in the model repository does it: one
    NLI hypothesis per option, probability = P(entailment) normalised over the options. The raw three-way
    probabilities are kept for analysis."""

    def __init__(self, repo: str = "AlexWortega/openjev", subfolder: str = "qwen3.5-2b-nli-v5",
                 revision: str | None = None, device: str | None = None, dtype: str = "bfloat16",
                 batch_size: int = 16, max_len: int = 4096, context: str = "description+members",
                 local_path: str = ""):
        import torch
        from huggingface_hub import snapshot_download

        # Pinned snapshot: model weights plus the authors' own loader code, so scoring matches their release.
        # ``local_path``: a fine-tuned model saved by scripts/train_lora.py is loaded from that directory
        # instead; the loader code still comes from the pinned snapshot.
        patterns = ["code/modeling_openjev.py", "code/openjev_decide.py"] + ([] if local_path else [f"{subfolder}/*"])
        local = snapshot_download(repo, revision=revision, allow_patterns=patterns)
        sys.path.insert(0, f"{local}/code")
        import openjev_decide  # noqa: E402  (from the model repository)
        from modeling_openjev import ENT, OpenJevCrossEncoder  # noqa: E402

        self._ent = ENT
        self._template = openjev_decide.TEMPLATE
        self.ce = OpenJevCrossEncoder(local_path or local, subfolder=None if local_path else subfolder,
                                      device=device, dtype=getattr(torch, dtype), bs=batch_size, max_len=max_len)
        self.jev = openjev_decide.OpenJev(self.ce)
        self.name = f"openjev:{local_path.rstrip('/').rsplit('/', 1)[-1] if local_path else subfolder}"
        self.context = context
        self.meta = {"repo": repo, "subfolder": subfolder, "revision": revision, "device": self.ce.device,
                     "dtype": dtype, "batch_size": batch_size, "max_len": max_len, "local_path": local_path}
        self.seconds, self.decisions, self.forward_passes, self.truncated = 0.0, 0, 0, 0

    def _entailment(self, state: str, question: str, options: Mapping[str, str]) -> list[tuple]:
        return [(state, self._template.format(instr=question, label=label, crit=criterion))
                for label, criterion in options.items()]

    def _predict(self, pairs: list[tuple], n_decisions: int):
        seen = set()
        for premise, hypothesis in pairs:  # count inputs that do not fit the context window
            if premise not in seen:
                seen.add(premise)
                text = self.ce.template.format(premise=premise, hypothesis=hypothesis)
                if len(self.ce.tok(text)["input_ids"]) > self.ce.max_len:
                    self.truncated += 1
        start = time.perf_counter()
        probs = self.ce.predict(pairs) if pairs else []
        elapsed = time.perf_counter() - start
        self.seconds += elapsed
        self.decisions += n_decisions
        self.forward_passes += len(pairs)
        return probs, elapsed

    def score(self, items: Sequence[VerifyItem]) -> list[Decision]:
        pairs = []
        for item in items:
            pairs += self._entailment(build_state(item, self.context),
                                      QUESTION.format(cls=item.cls.short, service=item.service),
                                      {"no": RUBRIC["no"], "yes": RUBRIC["yes"]})
        probs, elapsed = self._predict(pairs, len(items))
        out = []
        for i, item in enumerate(items):
            p_no, p_yes = probs[2 * i], probs[2 * i + 1]
            ent_no, ent_yes = float(p_no[self._ent]), float(p_yes[self._ent])
            out.append(Decision(item.cls.fqcn, item.service, ent_yes / max(ent_no + ent_yes, 1e-9),
                                elapsed / len(items),
                                {"no": [float(x) for x in p_no], "yes": [float(x) for x in p_yes]}))
        return out

    def rank(self, app: str, classes: Sequence[ClassInfo], services: Mapping[str, str]) -> list[dict[str, float]]:
        names = list(services)
        options = {name: (name if RANK_BY_NAME else services[name] or name) for name in names}
        pairs = []
        for cls in classes:
            pairs += self._entailment(build_rank_state(app, cls), RANK_QUESTION.format(cls=cls.short), options)
        probs, _ = self._predict(pairs, len(classes))
        out = []
        for i in range(len(classes)):
            ent = [float(probs[i * len(names) + j][self._ent]) for j in range(len(names))]
            total = max(sum(ent), 1e-9)
            out.append({name: e / total for name, e in zip(names, ent)})
        return out

    def score_list(self, app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, str]) -> ListDecision:
        pairs = self._entailment(build_list_state(app, classes, services), LIST_QUESTION,
                                 {"no": LIST_RUBRIC["no"], "yes": LIST_RUBRIC["yes"]})
        probs, elapsed = self._predict(pairs, 1)
        ent_no, ent_yes = float(probs[0][self._ent]), float(probs[1][self._ent])
        return ListDecision(ent_yes / max(ent_no + ent_yes, 1e-9), elapsed,
                            {"no": [float(x) for x in probs[0]], "yes": [float(x) for x in probs[1]]})

    def usage(self) -> dict:
        return {"decisions": self.decisions, "forward_passes": self.forward_passes, "seconds": self.seconds,
                "truncated_inputs": self.truncated, **self.meta}


LLM_SCORE_SYSTEM = (
    "You review one step of a monolith-to-microservices migration. You are given a candidate microservice "
    "and one Java class. Judge whether the class belongs in that microservice. "
    'Reply with JSON only: {"probability_yes": <number between 0 and 1>}.')
LLM_RANK_SYSTEM = (
    "You review one step of a monolith-to-microservices migration. You are given one Java class and a list "
    "of microservices. Give the probability that the class belongs to each microservice; the probabilities "
    'must sum to 1. Reply with JSON only: {"probabilities": {"<microservice name>": <number>}}.')
LLM_LIST_SYSTEM = (
    "You review one step of a monolith-to-microservices migration. You are given the classes of an "
    "application and a proposed list of microservices. Judge whether the list is a suitable decomposition. "
    'Reply with JSON only: {"probability_yes": <number between 0 and 1>}.')


class LLMVerifier:
    def __init__(self, llm: ChatLLM, context: str = "description+members", workers: int | None = None):
        self.llm, self.context = llm, context
        # Questions are independent, so they are sent in parallel (a local vLLM server batches them).
        self.workers = workers or int(os.environ.get("LLM_VERIFIER_WORKERS", "8"))
        self.name = f"llm:{llm.cfg.model}"
        self.failures = 0
        self._lock = threading.Lock()

    def _probability(self, system: str, user: str, tag: str) -> tuple[float, float, str]:
        start = time.perf_counter()
        reply = self.llm.chat(system, user, tag=tag)
        elapsed = time.perf_counter() - start
        try:
            p = min(1.0, max(0.0, float(parse_json(reply)["probability_yes"])))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            with self._lock:
                self.failures += 1
            p = 0.5  # unparseable reply: no information either way
        return p, elapsed, reply

    def _map(self, fn, items):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(fn, items))

    def score(self, items: Sequence[VerifyItem]) -> list[Decision]:
        def one(item: VerifyItem) -> Decision:
            user = build_state(item, self.context) + "\n\n" + QUESTION.format(cls=item.cls.short,
                                                                              service=item.service)
            p, elapsed, reply = self._probability(LLM_SCORE_SYSTEM, user, f"verify:{item.cls.fqcn}")
            return Decision(item.cls.fqcn, item.service, p, elapsed, {"reply": reply})

        return self._map(one, items)

    def rank(self, app: str, classes: Sequence[ClassInfo], services: Mapping[str, str]) -> list[dict[str, float]]:
        listing = "\n".join(f'- "{name}": {description}' for name, description in services.items())

        def one(cls: ClassInfo) -> dict[str, float]:
            user = (build_rank_state(app, cls) + f"\n\nMicroservices:\n{listing}\n\n"
                    + RANK_QUESTION.format(cls=cls.short))
            reply = self.llm.chat(LLM_RANK_SYSTEM, user, tag=f"rank:{cls.fqcn}")
            try:
                raw = parse_json(reply)["probabilities"]
                values = {name: max(0.0, float(raw.get(name, 0.0))) for name in services}
                total = sum(values.values())
                if total <= 0:
                    raise ValueError("all probabilities are zero")
                return {name: v / total for name, v in values.items()}
            except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
                with self._lock:
                    self.failures += 1
                return {name: 1.0 / len(services) for name in services}

        return self._map(one, classes)

    def score_list(self, app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, str]) -> ListDecision:
        user = build_list_state(app, classes, services, budget=60_000) + "\n\n" + LIST_QUESTION
        p, elapsed, reply = self._probability(LLM_LIST_SYSTEM, user, "verify-list")
        return ListDecision(p, elapsed, {"reply": reply})

    def usage(self) -> dict:
        return {**self.llm.usage(), "unparseable_replies": self.failures}


class LogitVerifier:
    """A generative model used as a validator through its next-token probabilities, with no fine-tuning.

    The model reads the same text as OpenJev and is asked to answer with one word (yes/no) or one letter
    (choice). The probability is read from the logits of the answer tokens, so nothing is generated and the
    numbers can be compared with OpenJev's on calibration. Default model: Qwen3.5-4B, the base model that
    OpenJev 4B was fine-tuned from. Prompts are scored one at a time: Qwen3.5 has recurrent linear-attention
    layers, so padded batches are avoided.

    With ``enable_thinking`` the model first reasons. The reasoning is generated greedily until the model
    closes its thinking block, at most ``max_think_tokens`` tokens; if the block is still open then, it is
    closed for the model (counted in ``forced_closes``). The probability is then read with one more forward
    pass, from the logits of the first token after the block. ``think_batch`` questions are reasoned about
    at the same time (left-padded batch); 1 means one question at a time.
    """

    SYSTEM = "You review one step of a monolith-to-microservices migration. Answer exactly as instructed."
    BATCH_TOKENS = 80_000  # upper limit of rows x (prompt + reasoning) tokens in one reasoning batch

    def __init__(self, model: str = "Qwen/Qwen3.5-4B", revision: str | None = None, device: str = "cuda",
                 dtype: str = "bfloat16", max_len: int = 8192, enable_thinking: bool = False,
                 max_think_tokens: int = 1024, think_batch: int = 1, keep_samples: int = 40,
                 context: str = "description+members"):
        import torch
        import transformers

        self.torch = torch
        self.name, self.context, self.max_len, self.device = f"logit:{model}", context, max_len, device
        self.enable_thinking, self.max_think_tokens, self.think_batch = enable_thinking, max_think_tokens, think_batch
        if enable_thinking:
            self.name += ":think"
        self.tok = transformers.AutoTokenizer.from_pretrained(model, revision=revision)
        kwargs = dict(revision=revision, dtype=getattr(torch, dtype))
        try:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(model, **kwargs)
        except (ValueError, KeyError):  # registered only as an image-text-to-text model
            self.model = transformers.AutoModelForImageTextToText.from_pretrained(model, **kwargs)
        self.model.to(device).eval()
        self.config = {"model": model, "revision": revision, "device": device, "dtype": dtype,
                       "max_len": max_len, "enable_thinking": enable_thinking,
                       **({"max_think_tokens": max_think_tokens, "think_batch": think_batch}
                          if enable_thinking else {})}
        self.seconds, self.decisions, self.forward_passes, self.truncated = 0.0, 0, 0, 0
        self.generated_tokens, self.forced_closes = 0, 0
        self.samples: list[dict] = []  # the first ``keep_samples`` reasoning texts, for reading
        self.keep_samples = keep_samples
        self.last: dict = {}  # details of the most recent decision (thinking mode)
        self._ids: dict[str, list[int]] = {}
        if enable_thinking:
            self._think_close = self._special("</think>")
            self._specials = set(self.tok.all_special_ids)
            self._pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
            end_of_turn = self.tok.convert_tokens_to_ids("<|im_end|>")
            self._stop_ids = sorted({self._think_close, self.tok.eos_token_id, self._pad}
                                    | ({end_of_turn} if isinstance(end_of_turn, int) and end_of_turn >= 0 else set()))
            blank = self.tok.encode("\n\n", add_special_tokens=False)
            self._tail_closed = [self._think_close] + blank
            self._tail_forced = self.tok.encode("\n", add_special_tokens=False) + [self._think_close] + blank

    def _special(self, text: str) -> int:
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text!r} is not a single token of this tokenizer: {ids}")
        return ids[0]

    def _finish_row(self, prompt: list[int], row: list[int]) -> tuple[list[int], dict]:
        """``row``: the tokens generated after ``prompt``. It ends where the model closed its thinking block,
        at the token budget, or (padded after that) at an end-of-turn token. Returns the full input for
        reading the answer and the details of this decision."""
        closed = self._think_close in row
        reasoning = [t for t in (row[: row.index(self._think_close)] if closed else row) if t not in self._specials]
        detail = {"new_tokens": len(reasoning) + int(closed), "forced_close": not closed}
        return prompt + reasoning + (self._tail_closed if closed else self._tail_forced), detail

    def _pad_left(self, rows: list[list[int]]):
        torch, width = self.torch, max(len(r) for r in rows)
        ids = torch.full((len(rows), width), self._pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, width - len(row):] = torch.tensor(row, dtype=torch.long)
            mask[i, width - len(row):] = 1
        return ids.to(self.device), mask.to(self.device)

    def _reason(self, prompts: list[list[int]]) -> tuple[list, list[dict]]:
        """Reasoning for one batch of prompts; the answer-token logits and the details of every row."""
        torch = self.torch
        ids, mask = self._pad_left(prompts)
        with torch.inference_mode():
            out = self.model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                      max_new_tokens=self.max_think_tokens, eos_token_id=self._stop_ids,
                                      pad_token_id=self._pad)
        finished = [self._finish_row(prompt, row) for prompt, row in zip(prompts, out[:, ids.shape[1]:].tolist())]
        del out
        logits = []
        for i in range(0, len(finished), 4):  # few rows at a time: the logits of every position are computed
            ids, mask = self._pad_left([full for full, _ in finished[i:i + 4]])
            with torch.inference_mode():
                logits += list(self.model(input_ids=ids, attention_mask=mask).logits[:, -1].float())
        for (full, detail), prompt in zip(finished, prompts):
            self.generated_tokens += detail["new_tokens"]
            self.forward_passes += detail["new_tokens"] + 1
            self.forced_closes += int(detail["forced_close"])
            if len(self.samples) < self.keep_samples:
                self.samples.append({**detail, "text": self.tok.decode(full[len(prompt):])})
        return logits, [detail for _, detail in finished]

    def _reason_all(self, prompts: list[list[int]]) -> list[tuple]:
        """(logits, details, seconds) for every prompt, in the given order. Prompts of similar length share a
        batch; a batch that does not fit into memory is split in two."""
        torch = self.torch
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        results: list = [None] * len(prompts)
        queue, i = [], 0
        while i < len(order):
            longest = len(prompts[order[i]]) + self.max_think_tokens
            size = max(1, min(self.think_batch, self.BATCH_TOKENS // longest))
            queue.append(order[i:i + size])
            i += size
        while queue:
            batch = queue.pop(0)
            start = time.perf_counter()
            try:
                logits, details = self._reason([prompts[j] for j in batch])
            except torch.cuda.OutOfMemoryError:
                if len(batch) == 1:
                    raise
                torch.cuda.empty_cache()
                queue[:0] = [batch[: len(batch) // 2], batch[len(batch) // 2:]]
                continue
            seconds = (time.perf_counter() - start) / len(batch)
            for j, row_logits, detail in zip(batch, logits, details):
                results[j] = (row_logits, detail, seconds)
        return results

    def _token_ids(self, word: str) -> list[int]:
        """Single-token spellings of an answer word: 'yes', 'Yes', ' yes', ' Yes'."""
        if word not in self._ids:
            ids = set()
            for variant in (word, word.capitalize(), word.lower(), word.upper()):
                for text in (variant, " " + variant):
                    enc = self.tok.encode(text, add_special_tokens=False)
                    if len(enc) == 1:
                        ids.add(enc[0])
            if not ids:
                raise ValueError(f"no single-token spelling for answer {word!r}")
            self._ids[word] = sorted(ids)
        return self._ids[word]

    def _prompt_ids(self, user: str) -> list[int]:
        messages = [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=self.enable_thinking)
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > self.max_len:
            self.truncated += 1
            ids = ids[: self.max_len // 2] + ids[-(self.max_len - self.max_len // 2):]
        return ids

    def _answer_probs(self, users: Sequence[str], answers: Sequence[str]) -> list[tuple[dict[str, float], float, dict]]:
        """For every question: P(answer) over the given answer words, read from the logits of the first
        answer token; the seconds it took; and (thinking mode) the details of the reasoning."""
        torch = self.torch
        prompts = [self._prompt_ids(user) for user in users]
        start = time.perf_counter()
        if self.enable_thinking:
            rows = self._reason_all(prompts)
        else:
            rows = []
            for ids in prompts:  # one question at a time
                t0 = time.perf_counter()
                with torch.inference_mode():
                    logits = self.model(input_ids=torch.tensor([ids], device=self.device)).logits[0, -1].float()
                self.forward_passes += 1
                rows.append((logits, {}, time.perf_counter() - t0))
        self.seconds += time.perf_counter() - start
        self.decisions += len(prompts)
        out = []
        for logits, detail, seconds in rows:
            scores = torch.stack([torch.logsumexp(logits[self._token_ids(a)], dim=0) for a in answers])
            if self.enable_thinking:  # share of the next-token probability that lies on the answer words at all
                detail = {**detail, "answer_mass": float(torch.exp(torch.logsumexp(scores, dim=0)
                                                                   - torch.logsumexp(logits, dim=0)))}
                self.last = detail
            out.append((dict(zip(answers, torch.softmax(scores, dim=0).tolist())), seconds, detail))
        return out

    def score(self, items: Sequence[VerifyItem]) -> list[Decision]:
        users = [(build_state(item, self.context) + "\n\n"
                  + QUESTION.format(cls=item.cls.short, service=item.service)
                  + f"\nyes: {RUBRIC['yes']}\nno: {RUBRIC['no']}\nAnswer with one word: yes or no.")
                 for item in items]
        return [Decision(item.cls.fqcn, item.service, probs["yes"], seconds, detail)
                for item, (probs, seconds, detail) in zip(items, self._answer_probs(users, ("yes", "no")))]

    def rank(self, app: str, classes: Sequence[ClassInfo], services: Mapping[str, str]) -> list[dict[str, float]]:
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(services)]
        if len(letters) < len(services):
            raise ValueError("more than 26 services")
        listing = "\n".join(f'{letter}. "{name}": {description}'
                            for letter, (name, description) in zip(letters, services.items()))
        users = [(build_rank_state(app, cls) + f"\n\nMicroservices:\n{listing}\n\n"
                  + RANK_QUESTION.format(cls=cls.short) + "\nAnswer with the letter only.") for cls in classes]
        return [{name: probs[letter] for letter, name in zip(letters, services)}
                for probs, _, _ in self._answer_probs(users, list(letters))]

    def rank_tasks(self, app: str, tasks: Sequence[tuple[ClassInfo, Mapping[str, str]]]) -> list[dict[str, float]]:
        """Like ``rank``, but every class has its own option texts (all with the same number of options), so
        that the questions can still share reasoning batches."""
        if not tasks:
            return []
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(tasks[0][1])]
        users = []
        for cls, services in tasks:
            if len(services) != len(letters):
                raise ValueError("tasks with different numbers of options")
            listing = "\n".join(f'{letter}. "{name}": {description}'
                                for letter, (name, description) in zip(letters, services.items()))
            users.append(build_rank_state(app, cls) + f"\n\nMicroservices:\n{listing}\n\n"
                         + RANK_QUESTION.format(cls=cls.short) + "\nAnswer with the letter only.")
        return [{name: probs[letter] for letter, name in zip(letters, services)}
                for (_, services), (probs, _, _) in zip(tasks, self._answer_probs(users, list(letters)))]

    def score_list(self, app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, str]) -> ListDecision:
        user = (build_list_state(app, classes, services, budget=20_000) + "\n\n" + LIST_QUESTION
                + f"\nyes: {LIST_RUBRIC['yes']}\nno: {LIST_RUBRIC['no']}\nAnswer with one word: yes or no.")
        probs, seconds, _ = self._answer_probs([user], ("yes", "no"))[0]
        return ListDecision(probs["yes"], seconds)

    def usage(self) -> dict:
        extra = {}
        if self.enable_thinking:
            extra = {"generated_tokens": self.generated_tokens, "forced_closes": self.forced_closes,
                     "samples": self.samples}
        return {"decisions": self.decisions, "forward_passes": self.forward_passes, "seconds": self.seconds,
                "truncated_inputs": self.truncated, **self.config, **extra}


class RandomVerifier:
    def __init__(self, reject_rate: float, threshold: float = 0.5, seed: int = 0):
        self.reject_rate, self.threshold = reject_rate, threshold
        self.rng = random.Random(seed)
        self.name = f"random:{reject_rate}"
        self.decisions = 0

    def _draw(self) -> float:
        reject = self.rng.random() < self.reject_rate
        return self.rng.uniform(0.0, self.threshold) if reject else self.rng.uniform(self.threshold, 1.0)

    def score(self, items: Sequence[VerifyItem]) -> list[Decision]:
        self.decisions += len(items)
        return [Decision(item.cls.fqcn, item.service, self._draw()) for item in items]

    def rank(self, app: str, classes: Sequence[ClassInfo], services: Mapping[str, str]) -> list[dict[str, float]]:
        self.decisions += len(classes)
        out = []
        for _ in classes:
            weights = [self.rng.random() + 1e-9 for _ in services]
            out.append({name: w / sum(weights) for name, w in zip(services, weights)})
        return out

    def score_list(self, app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, str]) -> ListDecision:
        self.decisions += 1
        return ListDecision(self._draw())

    def usage(self) -> dict:
        return {"decisions": self.decisions}


class FunctionVerifier:
    def __init__(self, score_fn: Callable[[VerifyItem], float],
                 rank_fn: Callable[[ClassInfo, Mapping[str, str]], dict[str, float]] | None = None,
                 list_fn: Callable[[Mapping[str, str]], float] | None = None, name: str = "function"):
        self.score_fn, self.rank_fn, self.list_fn = score_fn, rank_fn, list_fn
        self.name, self.decisions = name, 0

    def score(self, items: Sequence[VerifyItem]) -> list[Decision]:
        self.decisions += len(items)
        return [Decision(i.cls.fqcn, i.service, float(self.score_fn(i))) for i in items]

    def rank(self, app: str, classes: Sequence[ClassInfo], services: Mapping[str, str]) -> list[dict[str, float]]:
        self.decisions += len(classes)
        if self.rank_fn is None:
            return [{name: 1.0 / len(services) for name in services} for _ in classes]
        return [self.rank_fn(cls, services) for cls in classes]

    def score_list(self, app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, str]) -> ListDecision:
        self.decisions += 1
        return ListDecision(float(self.list_fn(services)) if self.list_fn else 1.0)

    def usage(self) -> dict:
        return {"decisions": self.decisions}
