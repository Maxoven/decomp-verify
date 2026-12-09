"""Place the classes of a Java application into a given list of microservices with a validator model, no LLM.

This is the stand-alone use of the fine-tuned models (the thesis artifact):

    decomp-verify assign --src path/to/java/project --services services.json --out assignment.json

``services.json`` maps a service name to a description (may be empty), or to
``{"description": "...", "classes": ["SeedClass", ...]}`` when some classes of the service are already known.

How a class is placed:
  1. first placement: the choice question, "which microservice does the class belong to?", over all services;
  1b. optional refinement passes (``refine``): every class is asked the choice question again, with the classes
     now placed in each service listed, and moves when another service is clearly better;
  2. review rounds: every class is asked the yes/no question with the classes currently in its service shown;
     a rejected class is asked the choice question again, now with the members of every service listed, and
     moves when another service is clearly better (the repair step of the thesis pipeline).
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from .javasrc import ClassInfo, extract_classes, parse_file
from .traindata import MAX_MEMBERS, option_text
from .verifiers import Verifier, VerifyItem

DEFAULT_REPO = "maxoven/decomp-validators-qwen3.5-4b"
DEFAULT_FOLDER = "openjev4b-lora-v2"


def classes_from_source(src_dir: Path) -> dict[str, ClassInfo]:
    """Skeletons of all classes under ``src_dir`` (test sources are ignored)."""
    src_dir = Path(src_dir)
    universe = []
    for path in sorted(src_dir.rglob("*.java")):
        if "/src/test/" in path.as_posix() or "/test/java/" in path.as_posix() or "/.mvn/" in path.as_posix():
            continue
        try:
            universe += [d["fqcn"] for d in parse_file(path)]
        except (OSError, ValueError, RecursionError):
            continue
    return extract_classes(src_dir, universe)


def load_finetuned(repo: str = DEFAULT_REPO, folder: str = DEFAULT_FOLDER, **kwargs):
    """A fine-tuned validator from the Hugging Face Hub (or from a local directory given as ``repo``)."""
    from .verifiers import OpenJevVerifier

    if Path(repo).is_dir():
        local = Path(repo) / folder if folder and (Path(repo) / folder).is_dir() else Path(repo)
    else:
        from huggingface_hub import snapshot_download

        local = Path(snapshot_download(repo, allow_patterns=[f"{folder}/*"])) / folder
    return OpenJevVerifier(repo="AlexWortega/openjev", revision="a20448012c213128955ca0c693e7c943865cab77",
                           subfolder=folder, local_path=str(local), **{"context": "members", **kwargs})


def _members(placed: Mapping[str, str], classes: Mapping[str, ClassInfo], service: str, skip: str) -> list[str]:
    names = sorted(classes[c].short for c, s in placed.items() if s == service and c != skip)
    return names[:MAX_MEMBERS]


def assign(app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, object], verifier: Verifier,
           rounds: int = 2, threshold: float = 0.5, move_margin: float = 0.2, hide_package: bool = False,
           refine: int = 0) -> dict:
    from . import verifiers

    described, seeds = {}, {}
    for name, value in services.items():
        if isinstance(value, Mapping):
            described[name], seeds[name] = str(value.get("description") or ""), list(value.get("classes") or [])
        else:
            described[name], seeds[name] = str(value or ""), []
    by_short: dict[str, list[str]] = {}
    for fqcn in classes:
        by_short.setdefault(classes[fqcn].short, []).append(fqcn)
    fixed = {}  # seed classes stay where the user put them
    for name, listed in seeds.items():
        for cls in listed:
            for fqcn in ([cls] if cls in classes else by_short.get(cls, [])):
                fixed[fqcn] = name
    names = sorted(classes)
    previous, verifiers.HIDE_PACKAGE = verifiers.HIDE_PACKAGE, hide_package
    try:
        # 1. first placement
        options = {s: described[s] or option_text(s, sorted(classes[c].short for c, t in fixed.items() if t == s),
                                                  "members" if any(t == s for t in fixed.values()) else "sentence")
                   for s in services}
        free = [n for n in names if n not in fixed]
        ranking = verifier.rank(app, [classes[n] for n in free], options) if free else []
        placed = dict(fixed)
        confidence = {n: 1.0 for n in fixed}
        for fqcn, ranks in zip(free, ranking):
            placed[fqcn], confidence[fqcn] = max(ranks.items(), key=lambda kv: kv[1])
        history = []
        # 1b. refinement passes: every class is asked the choice question again with the classes now placed in
        # each service listed, and moves when another service is clearly better
        for pass_no in range(1, refine + 1):
            snapshot, moved = dict(placed), []
            for fqcn in free:
                options = {s: option_text(s, _members(snapshot, classes, s, fqcn), "members") for s in services}
                ranks = verifier.rank(app, [classes[fqcn]], options)[0]
                best, p_best = max(ranks.items(), key=lambda kv: kv[1])
                if best != snapshot[fqcn] and p_best - ranks.get(snapshot[fqcn], 0.0) >= move_margin:
                    moved.append((fqcn, snapshot[fqcn], best))
                    placed[fqcn] = best
                confidence[fqcn] = ranks[placed[fqcn]]
            history.append({"round": 0, "stage": "refine", "pass": pass_no, "checked": len(free), "rejected": 0,
                            "moved": [{"class": c, "from": a, "to": b} for c, a, b in moved]})
            if not moved:
                break
        # 2. review rounds
        to_check = list(free)
        for round_no in range(1, rounds + 1):
            if not to_check:
                break
            items = [VerifyItem(app=app, cls=classes[c], service=placed[c], description=described[placed[c]],
                                members=_members(placed, classes, placed[c], c),
                                other_services=[s for s in services if s != placed[c]]) for c in to_check]
            decisions = verifier.score(items)
            rejected = [d.fqcn for d in decisions if d.p_yes < threshold]
            for d in decisions:
                confidence[d.fqcn] = d.p_yes
            moved = []
            for fqcn in rejected:
                options = {s: option_text(s, _members(placed, classes, s, fqcn), "members") for s in services}
                ranks = verifier.rank(app, [classes[fqcn]], options)[0]
                best, p_best = max(ranks.items(), key=lambda kv: kv[1])
                if best != placed[fqcn] and p_best - ranks.get(placed[fqcn], 0.0) >= move_margin:
                    moved.append((fqcn, placed[fqcn], best))
                    placed[fqcn], confidence[fqcn] = best, p_best
            history.append({"round": round_no, "checked": len(to_check), "rejected": len(rejected),
                            "moved": [{"class": c, "from": a, "to": b} for c, a, b in moved]})
            to_check = [c for c, _, _ in moved]
    finally:
        verifiers.HIDE_PACKAGE = previous
    return {"app": app, "validator": verifier.name,
            "services": {s: sorted(c for c, t in placed.items() if t == s) for s in services},
            "assignment": {c: placed[c] for c in names}, "confidence": {c: round(confidence[c], 4) for c in names},
            "doubtful": sorted(c for c in names if confidence[c] < threshold), "history": history}
