"""Pilot results of several validators side by side, on the same questions.

    python scripts/compare_pilot.py [--subset <run dir>] name=<run dir> [name=<run dir> ...]

A run directory holds score-pairs/decisions.jsonl and score-choice/report.json (written by `decomp-verify
score-pairs` and `score-choice`). With --subset, the yes/no metrics of every validator are computed only on
the (application, class, service) questions that the given run answered; this is how a slow validator that
saw a random sample is compared with validators that saw every question.
"""
import argparse
import json
from pathlib import Path

from decomp_verify.metrics import decision_metrics


def load(run: Path) -> dict[tuple, dict]:
    rows = [json.loads(line) for line in (run / "score-pairs" / "decisions.jsonl").read_text("utf-8").splitlines()]
    return {(r["app"], r["fqcn"], r["service"]): r for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset")
    parser.add_argument("--json")
    parser.add_argument("runs", nargs="+", help="name=directory")
    args = parser.parse_args()
    keys = set(load(Path(args.subset))) if args.subset else None
    table = []
    print(f"{'validator':22s} {'n':>5s} {'AUROC':>6s} {'acc':>6s} {'F1':>6s} {'ECE':>6s} {'Brier':>6s} "
          f"{'choice':>6s} {'n':>5s} {'s/dec':>7s} {'tok/dec':>7s} {'forced':>6s}")
    for spec in args.runs:
        name, directory = spec.split("=", 1)
        run = Path(directory)
        rows = load(run)
        chosen = [r for k, r in sorted(rows.items()) if keys is None or k in keys]
        m = decision_metrics([r["label"] for r in chosen], [r["p_yes"] for r in chosen], 0.5)
        usage = json.loads((run / "score-pairs" / "report.json").read_text("utf-8")).get("usage", {})
        decisions = max(usage.get("decisions", 0), 1)
        choice = {}
        if (run / "score-choice" / "report.json").exists():
            choice = json.loads((run / "score-choice" / "report.json").read_text("utf-8"))["all"]
        row = {"validator": name, **m, "choice_accuracy": choice.get("accuracy"), "choice_n": choice.get("n"),
               "seconds_per_decision": usage.get("seconds", 0.0) / decisions,
               "tokens_per_decision": usage.get("generated_tokens", 0) / decisions,
               "forced_close_share": usage.get("forced_closes", 0) / decisions}
        table.append(row)
        print(f"{name:22s} {m['n']:5d} {m['auroc']:6.3f} {m['accuracy']:6.3f} {m['f1']:6.3f} {m['ece']:6.3f} "
              f"{m['brier']:6.3f} {row['choice_accuracy'] or float('nan'):6.3f} {row['choice_n'] or 0:5d} "
              f"{row['seconds_per_decision']:7.3f} {row['tokens_per_decision']:7.1f} {row['forced_close_share']:6.2f}")
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
