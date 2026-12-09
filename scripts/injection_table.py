"""Fixed/broken counts and GPU energy per validator for pipeline runs with reference services.

    python scripts/injection_table.py [--apps] [--groups] [--seed=N] <label>=<run dir>[,<run dir>...] [...]

Prints one line per (label, validator) and, with --apps, one per application as well; with --groups, one per
application set (the four ASE 2024 apps, the six MicroAgent apps). --seed=N keeps only the runs of that seed
(to compare with a validator that was run with one seed).

Detection and repair are also reported separately, from the first-round decisions: precision and recall of the
rejections against the truly wrong placements, AUROC of P(yes), and "dest", the share of rejected wrong
placements for which the validator's best-ranked service is a correct one.
"""
import collections
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score

from decomp_verify import APPS
from decomp_verify.reference import load_reference

per_app = "--apps" in sys.argv
groups = "--groups" in sys.argv
only_seed = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--seed=")), None)
for spec in [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]:
    label, dirs = spec.split("=", 1)
    table: dict = collections.defaultdict(collections.Counter)
    scores: dict = collections.defaultdict(lambda: ([], []))
    for d in dirs.split(","):
        for f in sorted(Path(d).rglob("result.json")):
            if only_seed is not None and f.parent.name.rsplit("_s", 1)[-1] != only_seed:
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            ref = load_reference(r["app"])
            mode = f.parent.name.rsplit("_", 2)[1]
            ini = {c: b["name"] for b in r["initial"]["services"] for c in b["classes"]}
            fin = {c: b["name"] for b in r["final"]["services"] for c in b["classes"]}
            scored = [c for c in ini if ref.allowed.get(c)]
            keys = [(mode, "ALL")] + ([(mode, r["app"])] if per_app else [])
            if groups:
                keys.append((mode, "ASE4" if r["app"] in APPS else "MA6"))
            first, ranks = [], []
            log = f.with_name("decisions.jsonl")
            if log.exists():
                rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
                rows = [d for d in rows if d["round"] == 1 and ref.allowed.get(d["fqcn"])]
                first = [d for d in rows if d.get("kind", "score") == "score"]
                ranks = [d for d in rows if d.get("kind") == "rank"]
            threshold = r["config"]["threshold"]
            watts = []
            power = f.with_name("gpu_power.csv")
            if power.exists():
                for row in list(csv.reader(power.open(encoding="utf-8")))[1:]:
                    try:
                        watts.append(float(row[1]))
                    except (IndexError, ValueError):
                        pass
            usage = r["usage"]["verifier"]
            for key in keys:
                a = table[key]
                a["runs"] += 1
                a["n"] += len(scored)
                a["right_start"] += sum(ini[c] in ref.allowed[c] for c in scored)
                a["right_end"] += sum(fin[c] in ref.allowed[c] for c in scored)
                a["wrong_start"] += sum(ini[c] not in ref.allowed[c] for c in scored)
                a["fixed"] += sum(ini[c] not in ref.allowed[c] and fin[c] in ref.allowed[c] for c in scored)
                a["broken"] += sum(ini[c] in ref.allowed[c] and fin[c] not in ref.allowed[c] for c in scored)
                a["rejected"] += sum(h["rejected"] for h in r["history"])
                a["decisions"] += usage.get("decisions", 0)
                a["passes"] += usage.get("forward_passes", 0)
                a["tokens"] += usage.get("generated_tokens", 0)
                a["truncated"] += usage.get("truncated_inputs", 0)
                a["val_seconds"] += usage.get("seconds", 0.0)
                a["joules"] += sum(watts)
                a["power_seconds"] += len(watts)
                for d in first:
                    wrong = d["service"] not in ref.allowed[d["fqcn"]]
                    a["det_wrong"] += wrong
                    a["det_rejected"] += d["p_yes"] < threshold
                    a["det_hit"] += wrong and d["p_yes"] < threshold
                    scores[key][0].append(not wrong)
                    scores[key][1].append(d["p_yes"])
                for d in ranks:
                    if d["service"] not in ref.allowed[d["fqcn"]]:
                        a["dest_n"] += 1
                        a["dest_ok"] += d["best"] in ref.allowed[d["fqcn"]]
    for (mode, app), a in sorted(table.items(), key=lambda kv: (kv[0][1] != "ALL", kv[0][1], kv[0][0])):
        n = a["n"] or 1
        energy = f" J/dec={a['joules'] / a['decisions']:.0f}" if a["decisions"] and a["joules"] else ""
        truth, p = scores[(mode, app)]
        detection = ""
        if a["det_rejected"]:
            auroc = f"{roc_auc_score(truth, p):.3f}" if 0 < sum(truth) < len(truth) else "-"
            detection = (f" | prec={a['det_hit'] / a['det_rejected']:.3f} "
                         f"rec={a['det_hit'] / max(a['det_wrong'], 1):.3f} auroc={auroc} "
                         f"dest={a['dest_ok']}/{a['dest_n']}")
        print(f"{label:6s} {app[:14]:14s} {mode:8s} runs={a['runs']:2d} n={a['n']:4d} wrong={a['wrong_start']:3d} "
              f"fixed={a['fixed']:3d} broken={a['broken']:3d} rej={a['rejected']:4d} "
              f"acc {a['right_start'] / n:.3f}->{a['right_end'] / n:.3f} dec={a['decisions']} "
              f"s/dec={a['val_seconds'] / max(a['decisions'], 1):.2f} "
              f"tok/dec={a['tokens'] / max(a['decisions'], 1):.0f} trunc={a['truncated']}{energy}{detection}")
