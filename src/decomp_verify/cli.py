"""Command line entry point.

Preparation (once per application):
    decomp-verify summarize                    step 1: parse the Java sources into skeletons (data/summaries/)
    decomp-verify describe --tag T             step 2: an LLM describes every class and method (data/descriptions/T/)

Pilot: the validator on its own, against the reference decompositions:
    decomp-verify pairs-stats
    decomp-verify score-pairs --verifier V     yes/no: does this class belong in this service?
    decomp-verify score-choice --verifier V    choice: which of the reference services does this class belong to?

Pipeline:
    decomp-verify run --app A --mode M         steps 3 and 4 (mode: none | openjev | llm | random)

Stand-alone use of a fine-tuned validator:
    decomp-verify assign --src DIR --services services.json    place the classes of a project into given services

Add --descriptions T to the pilot and run commands to use the LLM-written descriptions of tag T.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import tomllib
from dataclasses import asdict
from pathlib import Path

from . import ALL_APPS, APPS, DATA_DIR, REPO_ROOT
from .javasrc import extract_classes, load_classes, save_classes
from .metrics import decision_metrics
from .reference import load_reference

SUMMARY_DIR = DATA_DIR / "summaries"
DESCRIPTION_DIR = DATA_DIR / "descriptions"


def load_config(path: str | None) -> dict:
    cfg = tomllib.loads((REPO_ROOT / "configs" / "default.toml").read_text(encoding="utf-8"))
    if path:
        for section, values in tomllib.loads(Path(path).read_text(encoding="utf-8")).items():
            cfg.setdefault(section, {}).update(values)
    return cfg


def get_classes(app: str, descriptions: str | None = None):
    path = SUMMARY_DIR / f"{app}.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `decomp-verify summarize` first")
    classes = load_classes(path)
    if descriptions:
        from .describe import apply_descriptions

        described = DESCRIPTION_DIR / descriptions / f"{app}.json"
        if not described.exists():
            raise SystemExit(f"{described} is missing; run `decomp-verify describe --tag {descriptions}` first")
        apply_descriptions(classes, json.loads(described.read_text(encoding="utf-8")))
    return classes


def make_llm(section: dict, role: str, log_dir: Path, seed: int | None = None, cache_dir: Path | None = None):
    from .llm import ChatLLM, LLMConfig

    return ChatLLM(LLMConfig(**{**section, **({"seed": seed} if seed is not None else {})}), role,
                   log_dir / "llm_calls.jsonl", cache_dir)


def make_verifier(kind: str, cfg: dict, log_dir: Path, seed: int, context: str | None = None):
    from .verifiers import LLMVerifier, LogitVerifier, OpenJevVerifier, RandomVerifier

    context = context or cfg["pipeline"]["context"]
    if kind == "none":
        return None
    if kind == "openjev":
        return OpenJevVerifier(context=context, **cfg["openjev"])
    if kind == "logit":
        return LogitVerifier(context=context, **cfg["logit"])
    if kind == "llm":
        return LLMVerifier(make_llm(cfg["llm_verifier"], "verifier", log_dir), context=context)
    if kind == "random":
        return RandomVerifier(cfg["random"]["reject_rate"], cfg["pipeline"]["threshold"], seed)
    raise SystemExit(f"unknown verifier: {kind}")


def cmd_summarize(args) -> None:
    for app in args.apps:
        ref = load_reference(app)
        app_dir = DATA_DIR / "apps" / app
        if not app_dir.exists():
            raise SystemExit(f"{app_dir} is missing; run scripts/fetch_apps.sh first")
        classes = extract_classes(app_dir, list(ref.classes), app)
        missing = sorted(set(ref.classes) - set(classes))
        if missing:
            raise SystemExit(f"{app}: no source found for {missing}")
        save_classes(classes, SUMMARY_DIR / f"{app}.json")
        print(f"{app}: {len(classes)} classes, {sum(len(c.methods) for c in classes.values())} methods "
              f"-> {SUMMARY_DIR / f'{app}.json'}")


def cmd_describe(args) -> None:
    from .describe import apply_descriptions, coverage, describe_app

    cfg = load_config(args.config)
    out_dir = DESCRIPTION_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = make_llm(cfg["describer"], "describer", out_dir)
    for app in args.apps:
        target = out_dir / f"{app}.json"
        app_dir = DATA_DIR / "apps" / app
        if not app_dir.exists():
            raise SystemExit(f"{app_dir} is missing; run scripts/fetch_apps.sh first")
        classes = get_classes(app)
        descriptions, todo = {}, classes
        if target.exists() and not args.force:
            # Keep what is there and redo only the classes whose description is missing (e.g. a cut-off reply).
            descriptions = json.loads(target.read_text(encoding="utf-8"))
            todo = {c: classes[c] for c in classes if not descriptions.get(c, {}).get("class")}
            if not todo:
                print(f"{app}: {target} is complete, skipping (use --force to redo)")
                continue
            print(f"{app}: describing {len(todo)} missing classes: {sorted(todo)}")
        descriptions.update(describe_app(llm, todo, app_dir))
        descriptions = {c: descriptions[c] for c in sorted(descriptions)}
        target.write_text(json.dumps(descriptions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        apply_descriptions(classes, descriptions)
        print(app, json.dumps(coverage(classes)))
    meta_path = out_dir / "meta.json"
    usage = llm.usage()
    if meta_path.exists() and not args.force:  # a gap-filling run adds to the earlier usage
        before = json.loads(meta_path.read_text(encoding="utf-8")).get("usage", {})
        usage = {k: usage.get(k, 0) + before.get(k, 0) for k in set(usage) | set(before)}
    meta_path.write_text(json.dumps({"model": cfg["describer"]["model"],
                                     "base_url": cfg["describer"].get("base_url", ""),
                                     "usage": usage}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("usage", json.dumps(usage))


def cmd_pairs_stats(args) -> None:
    from .pairs import reference_pairs

    total = positives = 0
    for app in args.apps:
        pairs = reference_pairs(load_reference(app), get_classes(app))
        pos = sum(label for _, label in pairs)
        total, positives = total + len(pairs), positives + pos
        print(f"{app}: {len(pairs)} pairs, {pos} positive, {len(pairs) - pos} negative")
    print(f"all: {total} pairs, {positives} positive, {total - positives} negative")


def _pilot_dir(args, kind: str) -> Path:
    tag = f"{kind}_{args.verifier}_{args.context}_{args.descriptions or 'skeleton'}"
    out_dir = Path(args.out or REPO_ROOT / "runs" / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def cmd_score_pairs(args) -> None:
    if args.hide_package:
        from . import verifiers

        verifiers.HIDE_PACKAGE = True
    from .pairs import reference_pairs

    cfg = load_config(args.config)
    out_dir = _pilot_dir(args, "pairs")
    verifier = make_verifier(args.verifier, cfg, out_dir, args.seed, context=args.context)
    labels_all, probs_all = [], []
    report = {"task": "pairs", "verifier": verifier.name, "context": args.context,
              "descriptions": args.descriptions or "", "apps": {}}
    with open(out_dir / "decisions.jsonl", "w", encoding="utf-8") as f:
        for app in args.apps:
            pairs = reference_pairs(load_reference(app), get_classes(app, args.descriptions),
                                    members="members" in args.context)
            if args.limit:
                pairs = pairs[: args.limit]
            if args.sample and len(pairs) > args.sample:
                keep = sorted(random.Random(f"{args.seed}:{app}").sample(range(len(pairs)), args.sample))
                pairs = [pairs[i] for i in keep]
            decisions = verifier.score([item for item, _ in pairs])
            labels, probs = [label for _, label in pairs], [d.p_yes for d in decisions]
            for d, label in zip(decisions, labels):
                f.write(json.dumps({"app": app, "label": label, **asdict(d)}, ensure_ascii=False) + "\n")
            report["apps"][app] = decision_metrics(labels, probs, cfg["pipeline"]["threshold"])
            labels_all += labels
            probs_all += probs
            print(app, json.dumps(report["apps"][app]))
    report["all"] = decision_metrics(labels_all, probs_all, cfg["pipeline"]["threshold"])
    report["usage"] = verifier.usage()
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("all", json.dumps(report["all"]))
    print("usage", json.dumps(report["usage"]))
    print(f"written to {out_dir}")


def cmd_score_choice(args) -> None:
    if args.hide_package:
        from . import verifiers

        verifiers.HIDE_PACKAGE = True
    from .pairs import reference_choices

    cfg = load_config(args.config)
    out_dir = _pilot_dir(args, "choice")
    verifier = make_verifier(args.verifier, cfg, out_dir, args.seed, context=args.context)
    report = {"task": "choice", "verifier": verifier.name, "context": args.context,
              "descriptions": args.descriptions or "", "apps": {}}
    hits_all = n_all = 0
    with open(out_dir / "choices.jsonl", "w", encoding="utf-8") as f:
        for app in args.apps:
            tasks = reference_choices(load_reference(app), get_classes(app, args.descriptions),
                                      members="members" in args.context)
            if args.limit:
                tasks = tasks[: args.limit]
            if args.sample and len(tasks) > args.sample:
                keep = sorted(random.Random(f"{args.seed}:{app}").sample(range(len(tasks)), args.sample))
                tasks = [tasks[i] for i in keep]
            hits, mass = 0, 0.0
            if hasattr(verifier, "rank_tasks"):  # all questions of the application in one call (batches)
                ranked = verifier.rank_tasks(app, [(cls, services) for cls, services, _ in tasks])
            else:
                ranked = [verifier.rank(app, [cls], services)[0] for cls, services, _ in tasks]
            for (cls, services, correct), probabilities in zip(tasks, ranked):
                chosen = max(probabilities, key=probabilities.get)
                hits += chosen in correct
                mass += sum(probabilities[s] for s in correct)
                f.write(json.dumps({"app": app, "fqcn": cls.fqcn, "correct": sorted(correct), "chosen": chosen,
                                    "probabilities": probabilities}, ensure_ascii=False) + "\n")
            report["apps"][app] = {"n": len(tasks), "accuracy": hits / len(tasks),
                                   "mean_probability_on_correct": mass / len(tasks),
                                   "chance": 1.0 / len(tasks[0][1])}
            hits_all, n_all = hits_all + hits, n_all + len(tasks)
            print(app, json.dumps(report["apps"][app]))
    report["all"] = {"n": n_all, "accuracy": hits_all / n_all}
    report["usage"] = verifier.usage()
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("all", json.dumps(report["all"]))
    print("usage", json.dumps(report["usage"]))
    print(f"written to {out_dir}")


def cmd_run(args) -> None:
    from .pipeline import PipelineConfig, run_pipeline
    from .proposer import Proposer

    cfg = load_config(args.config)
    descriptions = args.descriptions or cfg["pipeline"].get("descriptions") or None
    out_dir = Path(args.out or REPO_ROOT / "runs" /
                   f"{args.app}_{args.mode}_s{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}")
    cache = cfg["pipeline"].get("proposer_cache")
    proposer = Proposer(make_llm(cfg["proposer"], "proposer", out_dir, args.seed,
                                 REPO_ROOT / cache / (descriptions or "skeleton") if cache else None),
                        cfg["pipeline"].get("n_services") or None)
    verifier = make_verifier(args.mode, cfg, out_dir, args.seed)
    fields = ("list_threshold", "list_max_attempts", "list_feedback_classes", "threshold", "max_rounds", "context",
              "repair", "move_margin")
    pipeline_cfg = PipelineConfig(**{k: cfg["pipeline"][k] for k in fields})
    if args.hide_package:
        from . import verifiers

        verifiers.HIDE_PACKAGE = True
    reference = load_reference(args.app)
    fixed = ({name: f"The {name} microservice." for name in reference.services}
             if args.services == "reference" else None)
    result = run_pipeline(args.app, get_classes(args.app, descriptions), proposer, verifier, pipeline_cfg,
                          reference, out_dir, fixed_services=fixed,
                          inject_rate=args.inject, inject_seed=args.seed)
    print(json.dumps({
        "service_lists": [{"attempt": a["attempt"], "p_list": a["p_list"], "services": list(a["services"])}
                          for a in result["service_list_attempts"]],
        "initial": result.get("metrics_initial"), "final": result.get("metrics_final"),
        "history": [{k: v for k, v in h.items() if k != "moves"} for h in result["history"]]}, indent=2))
    print(f"written to {out_dir}")


def cmd_build_train(args) -> None:
    from .traindata import build

    summary = build(Path(args.apps), Path(args.out), args.seed)
    print(json.dumps({k: v for k, v in summary.items() if k != "projects"}))
    for row in sorted((r for r in summary["projects"] if r.get("used")), key=lambda r: -r["pairs"])[:15]:
        print(row)


def cmd_assign(args) -> None:
    from .assign import assign, classes_from_source, load_finetuned

    services = json.loads(Path(args.services).read_text(encoding="utf-8"))
    classes = load_classes(Path(args.src)) if Path(args.src).is_file() else classes_from_source(Path(args.src))
    if not classes:
        raise SystemExit(f"no Java classes found under {args.src}")
    if args.config:
        verifier = make_verifier("openjev", load_config(args.config), Path("."), 0, context="members")
    else:
        verifier = load_finetuned(args.model_repo, args.model_folder)
    result = assign(args.app or Path(args.src).resolve().stem, classes, services, verifier, rounds=args.rounds,
                    hide_package=args.hide_package, refine=args.refine)
    result["usage"] = verifier.usage()
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for service, members in result["services"].items():
        print(f"{service} ({len(members)}): " + ", ".join(m.rsplit(".", 1)[-1] for m in members))
    print(f"{len(classes)} classes, {len(result['doubtful'])} doubtful"
          + (f", written to {args.out}" if args.out else ""))


def cmd_analyze(args) -> None:
    """Was the validator right inside the pipeline? Labels every first-round decision with the reference
    (after matching the proposed services to the reference ones) and reports how good the rejections were."""
    from sklearn.metrics import roc_auc_score

    from .metrics import match_services

    for run in sorted(p.parent for d in args.dirs for p in Path(d).rglob("result.json")):
        result = json.loads((run / "result.json").read_text(encoding="utf-8"))
        ref = load_reference(result["app"])
        assignment = {c: body["name"] for body in result["initial"]["services"] for c in body["classes"]}
        mapping = match_services(assignment, ref)
        threshold = result["config"]["threshold"]
        rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
        rows = [r for r in rows if r["round"] == 1 and r.get("kind", "score") == "score" and ref.allowed.get(r["fqcn"])]
        if not rows:
            print(json.dumps({"run": run.name, "decisions": 0}))
            continue
        wrong = [mapping.get(r["service"]) not in ref.allowed[r["fqcn"]] for r in rows]
        rejected = [r["p_yes"] < threshold for r in rows]
        hits = sum(w and r for w, r in zip(wrong, rejected))
        out = {"run": run.name, "decisions": len(rows), "truly_wrong": sum(wrong), "rejected": sum(rejected),
               "rejected_and_wrong": hits,
               "precision": round(hits / sum(rejected), 3) if sum(rejected) else None,
               "recall": round(hits / sum(wrong), 3) if sum(wrong) else None,
               "auroc": round(roc_auc_score([not w for w in wrong], [r["p_yes"] for r in rows]), 3)
               if 0 < sum(wrong) < len(rows) else None}
        print(json.dumps(out))


def main() -> None:
    parser = argparse.ArgumentParser(prog="decomp-verify", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def apps_arg(p):
        p.add_argument("--apps", nargs="+", default=list(APPS), choices=ALL_APPS)

    p = sub.add_parser("summarize")
    apps_arg(p)
    p.set_defaults(fn=cmd_summarize)

    p = sub.add_parser("describe")
    apps_arg(p)
    p.add_argument("--tag", required=True, help="name for this set of descriptions, e.g. the model name")
    p.add_argument("--config")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_describe)

    p = sub.add_parser("analyze", help="how good were the validator's rejections in finished pipeline runs")
    p.add_argument("dirs", nargs="+")
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("build-train", help="mine fine-tuning pairs from the projects under data/train_apps")
    p.add_argument("--apps", default=str(DATA_DIR / "train_apps"))
    p.add_argument("--out", default=str(DATA_DIR / "train"))
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_build_train)

    p = sub.add_parser("assign", help="place the classes of a Java project into given microservices "
                                      "with a fine-tuned validator (no LLM)")
    p.add_argument("--src", required=True, help="directory with Java sources, or a skeleton file from `summarize`")
    p.add_argument("--services", required=True, help="JSON: service name -> description, or "
                                                     '{"description": ..., "classes": [known classes]}')
    p.add_argument("--app", help="name of the application (default: the directory name)")
    p.add_argument("--out")
    p.add_argument("--model-repo", default="maxoven/decomp-validators-qwen3.5-4b",
                   help="Hugging Face repository or local directory with the fine-tuned models")
    p.add_argument("--model-folder", default="openjev4b-lora-v2")
    p.add_argument("--config", help="use the [openjev] section of this config file instead of --model-repo")
    p.add_argument("--rounds", type=int, default=2, help="review rounds after the first placement")
    p.add_argument("--refine", type=int, default=0,
                   help="passes in which every class is ranked again against the current members of the services")
    p.add_argument("--hide-package", action="store_true", help="the validator does not see package names")
    p.set_defaults(fn=cmd_assign)

    p = sub.add_parser("pairs-stats")
    apps_arg(p)
    p.set_defaults(fn=cmd_pairs_stats)

    for name, fn in (("score-pairs", cmd_score_pairs), ("score-choice", cmd_score_choice)):
        p = sub.add_parser(name)
        p.add_argument("--verifier", required=True, choices=["openjev", "logit", "llm", "random"])
        apps_arg(p)
        p.add_argument("--hide-package", action="store_true", help="the validator does not see package names")
        p.add_argument("--context", default="members", choices=["name", "members"],
                       help="what characterises a reference service: its name only, or name plus its classes")
        p.add_argument("--descriptions", help="tag of LLM-written descriptions to use (default: skeleton only)")
        p.add_argument("--config")
        p.add_argument("--out")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--limit", type=int, default=0, help="only the first N items per app (smoke tests)")
        p.add_argument("--sample", type=int, default=0,
                       help="at most N items per app, drawn at random with --seed (for slow validators)")
        p.set_defaults(fn=fn)

    p = sub.add_parser("run")
    p.add_argument("--app", required=True, choices=ALL_APPS)
    p.add_argument("--mode", required=True, choices=["none", "openjev", "logit", "llm", "random"])
    p.add_argument("--descriptions", help="tag of LLM-written descriptions to use")
    p.add_argument("--config")
    p.add_argument("--out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--services", default="proposed", choices=["proposed", "reference"],
                   help="reference = skip step 3 and assign into the engineers' reference services")
    p.add_argument("--hide-package", action="store_true",
                   help="the validator does not see package names (the proposer's prompt is unchanged)")
    p.add_argument("--inject", type=float, default=0.0,
                   help="share of classes moved to a wrong service before validation (controlled errors)")
    p.set_defaults(fn=cmd_run)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
