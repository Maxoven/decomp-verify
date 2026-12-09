"""Steps 3 and 4 of the pipeline (steps 1 and 2, skeleton and descriptions, are prepared once per application).

Step 3  The LLM proposes a list of microservices. The validator scores the whole list, P(suitable), and ranks
        every class against it to find classes without a clear home. A list scoring below ``list_threshold``
        is proposed again with that feedback; the best-scoring list is kept.
Step 4  The LLM assigns every class to a microservice. The validator scores every assignment, P(belongs).
        Assignments below ``threshold`` are repaired and the moved classes are checked again. Repair is
        done either by the validator (it ranks the class against all services and moves it to the best one)
        or by the LLM (it is asked to reconsider).

Configurations compared in the thesis (``mode``):
  none     (1) proposer only: one list, one assignment, no checks
  openjev  (2) proposer + OpenJev validator
  llm      (3) proposer + general-purpose LLM validator
  random   control: proposer + a validator that answers at random (same machinery, no judgement)
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from .javasrc import ClassInfo
from .metrics import decomposition_metrics
from .proposer import Decomposition, Proposer
from .reference import Reference
from .traindata import MAX_MEMBERS, option_text
from .verifiers import Decision, Verifier, VerifyItem


@dataclass
class PipelineConfig:
    list_threshold: float = 0.5  # step 3: a service list scoring below this is proposed again
    list_max_attempts: int = 3  # step 3: proposals in total
    list_feedback_classes: int = 8  # step 3: how many weakly placed classes are named in the feedback
    threshold: float = 0.5  # step 4: assignments with P(yes) below this go back for repair
    max_rounds: int = 2  # step 4: verify/repair rounds
    repair: str = "proposer"  # step 4: who moves a rejected class: "proposer" (the LLM reconsiders) or "validator"
    move_margin: float = 0.2  # "validator" repair: move only if the best service beats the current one by this much
    context: str = "description+members"
    rank_options: str = "description"  # "validator" repair: an option is the service description, or "members": its name and member classes


def make_items(app: str, classes: Mapping[str, ClassInfo], decomposition: Decomposition,
               targets: list[str]) -> list[VerifyItem]:
    items = []
    for fqcn in targets:
        service = decomposition.assignment[fqcn]
        members = [classes[c].short for c in decomposition.members(service) if c != fqcn]
        others = [s for s in decomposition.services if s != service]
        items.append(VerifyItem(app=app, cls=classes[fqcn], service=service,
                                description=decomposition.services.get(service, ""), members=members,
                                other_services=others))
    return items


def choose_services(app: str, classes: Mapping[str, ClassInfo], proposer: Proposer, verifier: Verifier,
                    cfg: PipelineConfig) -> tuple[dict[str, str], list[dict]]:
    """Step 3. Returns the accepted service list and the log of every attempt."""
    names = sorted(classes)
    attempts: list[dict] = []
    feedback = None
    for attempt in range(1, cfg.list_max_attempts + 1):
        services = proposer.propose_services(app, classes, feedback)
        if not services:
            attempts.append({"attempt": attempt, "services": {}, "p_list": 0.0, "error": "no services returned"})
            continue
        verdict = verifier.score_list(app, classes, services)
        ranking = verifier.rank(app, [classes[n] for n in names], services)
        best = {n: max(r.items(), key=lambda kv: kv[1]) for n, r in zip(names, ranking)}
        weakest = sorted(names, key=lambda n: best[n][1])[: cfg.list_feedback_classes]
        claimed = {service for service, _ in best.values()}
        attempts.append({
            "attempt": attempt, "services": services, "p_list": verdict.p_yes,
            "mean_fit": sum(p for _, p in best.values()) / len(names),
            "unclaimed_services": sorted(set(services) - claimed),
            "weakest_classes": {n: {"service": best[n][0], "p": best[n][1]} for n in weakest},
            "ranking": {n: r for n, r in zip(names, ranking)},
        })
        if verdict.p_yes >= cfg.list_threshold:
            break
        listing = "\n".join(f'- "{s}": {d}' for s, d in services.items())
        feedback = (f"Your previous proposal was:\n{listing}\n\nA reviewer rated the probability that this "
                    f"list is suitable at {verdict.p_yes:.2f}. Classes with the weakest fit to any of these "
                    "microservices: " + ", ".join(classes[n].short for n in weakest) + ". "
                    + ("No class clearly belongs to: " + ", ".join(sorted(set(services) - claimed)) + ". "
                       if set(services) - claimed else "")
                    + "Propose an improved list.")
    scored = [a for a in attempts if a["services"]]
    chosen = max(scored, key=lambda a: a["p_list"])["services"] if scored else {}
    return chosen, attempts


def run_pipeline(app: str, classes: Mapping[str, ClassInfo], proposer: Proposer, verifier: Verifier | None,
                 cfg: PipelineConfig, reference: Reference | None = None, out_dir: Path | None = None,
                 fixed_services: Mapping[str, str] | None = None, inject_rate: float = 0.0,
                 inject_seed: int = 0) -> dict:
    """``fixed_services``: skip step 3 and assign into this given list (e.g. the engineers' reference
    services). This isolates step 4: every error is then a misplaced class, which a validator can fix."""
    start = time.perf_counter()
    decisions_log: list[dict] = []
    history: list[dict] = []

    # Step 3: the list of microservices.
    if fixed_services is not None:
        services, list_attempts = dict(fixed_services), []
    elif verifier is None:
        services, list_attempts = proposer.propose_services(app, classes), []
    else:
        services, list_attempts = choose_services(app, classes, proposer, verifier, cfg)

    # Step 4: assignment, validation, repair.
    decomposition = proposer.assign(app, classes, services)
    injected: dict[str, list[str]] = {}
    if inject_rate > 0 and reference is not None and len(decomposition.services) > 1:
        # Controlled errors: a fixed share of the classes with a reference service is moved to a random other
        # service before validation. Only correctly placed classes are corrupted, so the error rate is known.
        rng = random.Random(inject_seed)
        scored = sorted(c for c in decomposition.assignment if reference.allowed.get(c))
        right = [c for c in scored if decomposition.assignment[c] in reference.allowed[c]]
        for fqcn in rng.sample(right, min(len(right), round(inject_rate * len(scored)))):
            wrong = sorted(s for s in decomposition.services if s not in reference.allowed[fqcn])
            if wrong:
                injected[fqcn] = [decomposition.assignment[fqcn], rng.choice(wrong)]
                decomposition.assignment[fqcn] = injected[fqcn][1]
    initial = decomposition.copy()
    if verifier is not None:
        to_check = sorted(decomposition.assignment)
        for round_no in range(1, cfg.max_rounds + 1):
            if not to_check:
                break
            decisions: list[Decision] = verifier.score(make_items(app, classes, decomposition, to_check))
            for d in decisions:
                decisions_log.append({"round": round_no, "kind": "score", **asdict(d)})
            rejected = {d.fqcn: d.p_yes for d in decisions if d.p_yes < cfg.threshold}
            before = dict(decomposition.assignment)
            if cfg.repair == "validator":
                # The validator itself picks the destination: it ranks the rejected class against all
                # services, and the class moves when the best service clearly beats the current one.
                names = sorted(rejected)
                if cfg.rank_options == "members":
                    # Every option lists the classes now placed in that service (without the class in question),
                    # the wording of the choice question in the pilot and of `decomp-verify assign`.
                    placed: dict[str, list[str]] = {s: [] for s in decomposition.services}
                    for c, s in sorted(before.items()):
                        placed[s].append(c)
                    ranking = []
                    for fqcn in names:
                        options = {s: option_text(s, [classes[c].short for c in placed[s] if c != fqcn][:MAX_MEMBERS],
                                                  "members") for s in decomposition.services}
                        ranking += verifier.rank(app, [classes[fqcn]], options)
                else:
                    ranking = verifier.rank(app, [classes[c] for c in names], decomposition.services) if names else []
                for fqcn, ranks in zip(names, ranking):
                    best, p_best = max(ranks.items(), key=lambda kv: kv[1])
                    p_current = ranks.get(before[fqcn], 0.0)
                    if best != before[fqcn] and p_best - p_current >= cfg.move_margin:
                        decomposition.assignment[fqcn] = best
                    decisions_log.append({"round": round_no, "fqcn": fqcn, "kind": "rank", "service": before[fqcn],
                                          "best": best, "p_best": p_best, "p_current": p_current})
            else:
                proposer.repair(app, classes, decomposition, rejected)
            moved = sorted(c for c in rejected if decomposition.assignment[c] != before[c])
            history.append({"round": round_no, "checked": len(to_check), "rejected": len(rejected),
                            "moved": len(moved),
                            "moves": {c: [before[c], decomposition.assignment[c]] for c in moved}})
            to_check = moved  # only re-verify what changed; a class the proposer kept is not asked again

    result = {
        "app": app,
        "verifier": verifier.name if verifier is not None else "none",
        "config": asdict(cfg),
        "services_source": "fixed" if fixed_services is not None else "proposed",
        "inject_rate": inject_rate, "injected": injected,
        "seconds_total": time.perf_counter() - start,
        "service_list_attempts": [{k: v for k, v in a.items() if k != "ranking"} for a in list_attempts],
        "history": history,
        "initial": initial.to_json(),
        "final": decomposition.to_json(),
        "usage": {"proposer": proposer.llm.usage(), "verifier": verifier.usage() if verifier else {}},
    }
    if reference is not None:
        result["metrics_initial"] = decomposition_metrics(initial.assignment, reference)
        result["metrics_final"] = decomposition_metrics(decomposition.assignment, reference)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "service_list_attempts.json").write_text(
            json.dumps(list_attempts, indent=2, ensure_ascii=False), encoding="utf-8")
        with open(out_dir / "decisions.jsonl", "w", encoding="utf-8") as f:
            for row in decisions_log:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return result
