"""Injected-error experiment with the validator loaded once: reference services, several seeds and error rates.

    python scripts/run_injection.py --tag ftqwen4b --config configs/ft_qwen4b.toml --out <dir> --hide-package

One run per (rate, app, seed) is written to <out>/inject_<rate>/<app>_<tag>_s<seed>/, the layout that
scripts/injection_table.py reads. The class text is the skeleton only (no LLM descriptions) unless
--descriptions is given.
"""
import argparse
import json
from pathlib import Path

from decomp_verify import ALL_APPS, verifiers
from decomp_verify.cli import REPO_ROOT, get_classes, load_config, make_llm, make_verifier
from decomp_verify.pipeline import PipelineConfig, run_pipeline
from decomp_verify.proposer import Proposer
from decomp_verify.reference import load_reference

parser = argparse.ArgumentParser()
parser.add_argument("--tag", required=True, help="name of the validator in the output directories, no underscore")
parser.add_argument("--mode", default="openjev", choices=["none", "openjev", "logit", "random"])
parser.add_argument("--config")
parser.add_argument("--out", required=True)
parser.add_argument("--apps", nargs="+", default=list(ALL_APPS))
parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
parser.add_argument("--rates", nargs="+", type=float, default=[0.0, 0.1, 0.3])
parser.add_argument("--context", default="members", help="what the validator sees about a service")
parser.add_argument("--descriptions", default="")
parser.add_argument("--hide-package", action="store_true")
parser.add_argument("--rank-by-name", action="store_true",
                    help="repair options are bare service names, the wording of the fine-tuning rows")
parser.add_argument("--rank-members", action="store_true",
                    help="repair options are the service name with its member classes (as in `decomp-verify assign`)")
args = parser.parse_args()
assert "_" not in args.tag

cfg = load_config(args.config)
verifiers.HIDE_PACKAGE = args.hide_package
verifiers.RANK_BY_NAME = args.rank_by_name
fields = ("list_threshold", "list_max_attempts", "list_feedback_classes", "threshold", "max_rounds", "repair",
          "move_margin")
pipeline_cfg = PipelineConfig(**{k: cfg["pipeline"][k] for k in fields}, context=args.context,
                              rank_options="members" if args.rank_members else "description")
cache = cfg["pipeline"].get("proposer_cache")
cache_dir = REPO_ROOT / cache / (args.descriptions or "skeleton") if cache else None
out = Path(args.out)
shared = make_verifier(args.mode, cfg, out, 0, context=args.context) if args.mode in ("openjev", "logit") else None

for rate in args.rates:
    for app in args.apps:
        classes = get_classes(app, args.descriptions or None)
        reference = load_reference(app)
        fixed = {name: f"The {name} microservice." for name in reference.services}
        for seed in args.seeds:
            run_dir = out / f"inject_{rate:g}" / f"{app}_{args.tag}_s{seed}"
            if (run_dir / "result.json").exists():
                continue
            proposer = Proposer(make_llm(cfg["proposer"], "proposer", run_dir, seed, cache_dir), None)
            verifier = shared or make_verifier(args.mode, cfg, run_dir, seed, context=args.context)
            for counter in ("seconds", "decisions", "forward_passes", "truncated", "generated_tokens",
                            "forced_closes"):  # usage per run, not cumulative
                if hasattr(verifier, counter):
                    setattr(verifier, counter, 0)
            result = run_pipeline(app, classes, proposer, verifier, pipeline_cfg, reference, run_dir,
                                  fixed_services=fixed, inject_rate=rate, inject_seed=seed)
            print(json.dumps({"rate": rate, "app": app, "seed": seed, "injected": len(result["injected"]),
                              "acc": [result["metrics_initial"]["assignment_accuracy"],
                                      result["metrics_final"]["assignment_accuracy"]],
                              "proposer_cache_hits": proposer.llm.cache_hits,
                              "history": [{k: v for k, v in h.items() if k != "moves"} for h in result["history"]]}),
                  flush=True)
