"""`decomp-verify assign` measured against the reference decompositions: the validator alone places every class.

    python scripts/assign_bench.py --out <dir> [--seed-classes 0 3] name=[kind:]config.toml [...]

For every application the services of the reference decomposition are given by name only (--seed-classes 0)
or with a few of their classes already placed (--seed-classes 3, drawn at random from the classes that
belong to exactly one service). No LLM is involved. A placement counts as correct when the class is in one of
its reference services; seed classes are not scored. `kind` is the validator type, "openjev" (default, also
for the fine-tuned models) or "logit" (the generative baseline). The class text is the skeleton without the
package name.

One JSON line per (validator, seed classes, application) and a total line are printed and written to
<out>/<name>.jsonl: accuracy after the first placement (the choice question only), after the refinement passes
(--refine, see `assign`) and after the review rounds.
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path

from decomp_verify import ALL_APPS
from decomp_verify.assign import assign
from decomp_verify.cli import get_classes, load_config, make_verifier
from decomp_verify.reference import load_reference

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--apps", nargs="+", default=list(ALL_APPS))
parser.add_argument("--seed-classes", nargs="+", type=int, default=[0, 3])
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--refine", nargs="+", type=int, default=[0], help="refinement passes before the review")
parser.add_argument("validators", nargs="+", help="name=[kind:]config.toml")
args = parser.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

for spec in args.validators:
    name, config = spec.split("=", 1)
    kind, config = config.split(":", 1) if ":" in config else ("openjev", config)
    verifier = make_verifier(kind, load_config(config), out, 0, context="members")
    lines = []
    for k, refine in [(k, r) for k in args.seed_classes for r in args.refine]:
        total = {"n": 0, "first": 0, "refined": 0, "final": 0, "moved": 0, "doubtful": 0, "seconds": 0.0}
        for app in args.apps:
            classes, ref = get_classes(app), load_reference(app)
            rng = random.Random(f"{app}:{k}")
            services = {}
            for service in ref.services:
                own = sorted(c for c in ref.unique_classes if service in ref.allowed[c] and c in classes)
                services[service] = {"description": "", "classes": rng.sample(own, min(k, max(len(own) - 1, 0)))}
            seeded = {c for body in services.values() for c in body["classes"]}
            start = time.perf_counter()
            result = assign(app, classes, services, verifier, rounds=args.rounds, hide_package=True,
                            refine=refine)
            seconds = time.perf_counter() - start
            final = result["assignment"]
            refined = dict(final)  # the placement before the review rounds
            for step in reversed([h for h in result["history"] if h.get("stage") != "refine"]):
                for move in step["moved"]:
                    refined[move["class"]] = move["from"]
            first = dict(refined)  # the placement after the first choice question
            for step in reversed([h for h in result["history"] if h.get("stage") == "refine"]):
                for move in step["moved"]:
                    first[move["class"]] = move["from"]
            scored = [c for c in ref.scored_classes if c in final and c not in seeded]
            row = {"validator": name, "seed_classes": k, "refine": refine, "app": app, "services": len(services),
                   "n": len(scored), "first": sum(first[c] in ref.allowed[c] for c in scored),
                   "refined": sum(refined[c] in ref.allowed[c] for c in scored),
                   "final": sum(final[c] in ref.allowed[c] for c in scored),
                   "moved": sum(len(step["moved"]) for step in result["history"]),
                   "doubtful": len(result["doubtful"]), "seconds": round(seconds, 1)}
            for key in total:
                total[key] += row[key]
            lines.append({**row, "first_acc": round(row["first"] / max(row["n"], 1), 4),
                          "refined_acc": round(row["refined"] / max(row["n"], 1), 4),
                          "final_acc": round(row["final"] / max(row["n"], 1), 4)})
            print(json.dumps(lines[-1]), flush=True)
        lines.append({"validator": name, "seed_classes": k, "refine": refine, "app": "ALL", **total,
                      "seconds": round(total["seconds"], 1),
                      "first_acc": round(total["first"] / max(total["n"], 1), 4),
                      "refined_acc": round(total["refined"] / max(total["n"], 1), 4),
                      "final_acc": round(total["final"] / max(total["n"], 1), 4)})
        print(json.dumps(lines[-1]), flush=True)
    (out / f"{name}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    del verifier
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass
