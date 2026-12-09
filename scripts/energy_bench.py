"""Like-for-like energy and speed of the validators, outside the pipeline.

    python scripts/energy_bench.py --out <dir> [--n 400] [--repeats 3] [--descriptions <tag>]
                                   [--validators <name> ...] [--think-n 100]

Each validator is loaded once, warmed up, and then answers the same N yes/no questions ("does this class
belong in this service?", reference pairs from all ten applications) R times. No proposer, no API calls.
GPU power is sampled with nvidia-smi every 100 ms; energy is the integral over the measured window only.
Idle power (model loaded, nothing running) is measured too, so both gross energy and energy above idle are
reported.

Configurations:
  openjev-4b, batch 1      one prompt per forward pass, as the base model below
  logit Qwen3.5-4B         the untuned base model read through its answer-token logits (always one at a time)
  openjev-4b, batch 16     OpenJev as it is normally run
  logit Qwen3.5-4B, think  the base model with reasoning switched on (configs/qwen4b_think.toml), one question
                           at a time; it answers only the first --think-n questions, once, because one
                           decision takes most of a minute
  ..., think, batch 32     the same with 32 questions reasoned about at a time (first --think-batch-n questions)
  ft:<config>              a fine-tuned validator given by its config file, batch 1 (e.g. ft:configs/ft_qwen4b.toml)
"""
import argparse
import gc
import json
import random
import subprocess
import threading
import time
from pathlib import Path

from decomp_verify import ALL_APPS
from decomp_verify.cli import get_classes, load_config
from decomp_verify.pairs import reference_pairs
from decomp_verify.reference import load_reference
from decomp_verify.verifiers import LogitVerifier, OpenJevVerifier, build_state


class PowerMeter:
    """Samples GPU power in a background thread; ``energy(t0, t1)`` integrates it over a time window."""

    def __init__(self, interval_ms: int = 100):
        self.samples: list[tuple[float, float]] = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", str(interval_ms)],
            stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                self.samples.append((time.time(), float(line.strip().split(",")[0])))
            except ValueError:
                pass

    def window(self, t0: float, t1: float) -> dict:
        points = [(t, w) for t, w in self.samples if t0 <= t <= t1]
        if len(points) < 2:
            return {"joules": float("nan"), "mean_watts": float("nan"), "peak_watts": float("nan"), "samples": 0}
        joules = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(points, points[1:]))
        joules += (points[0][0] - t0) * points[0][1] + (t1 - points[-1][0]) * points[-1][1]  # window edges
        watts = [w for _, w in points]
        return {"joules": joules, "mean_watts": sum(watts) / len(watts), "peak_watts": max(watts),
                "samples": len(points)}

    def stop(self) -> None:
        self.proc.terminate()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--descriptions", default="deepseek-flash-v1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validators", nargs="+",
                        default=["openjev-4b-bs1", "logit-qwen3.5-4b-bs1", "openjev-4b-bs16"])
    parser.add_argument("--think-n", type=int, default=24,
                        help="questions answered by the reasoning validator one at a time")
    parser.add_argument("--think-batch-n", type=int, default=192,
                        help="questions answered by the reasoning validator in batches")
    parser.add_argument("--think-repeats", type=int, default=1)
    args = parser.parse_args()

    import torch

    cfg = load_config("configs/openjev_4b.toml")
    pairs = []
    for app in ALL_APPS:
        pairs += reference_pairs(load_reference(app), get_classes(app, args.descriptions))
    random.Random(args.seed).shuffle(pairs)
    items = [item for item, _ in pairs[: args.n]]
    warmup = [item for item, _ in pairs[args.n: args.n + 32]]
    chars = [len(build_state(item, "members")) for item in items]
    print(f"{len(items)} questions, mean {sum(chars) / len(chars):.0f} characters of state, max {max(chars)}")

    meter = PowerMeter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def build(name: str):
        if name.startswith("openjev"):
            return OpenJevVerifier(context="members", **{**cfg["openjev"], "batch_size": int(name.split("bs")[1])})
        if name.startswith("ft:"):
            return OpenJevVerifier(context="members", **{**load_config(name[3:])["openjev"], "batch_size": 1})
        if "think" in name:
            batch = int(name.split("bs")[1]) if "bs" in name.split("think")[1] else 1
            return LogitVerifier(context="members", **{**load_config("configs/qwen4b_think.toml")["logit"],
                                                       "think_batch": batch})
        return LogitVerifier(context="members", **cfg["logit"])

    all_items = items
    for name in args.validators:
        verifier = build(name)
        thinking = "think" in name
        batched = thinking and verifier.think_batch > 1
        items = all_items[: args.think_batch_n if batched else args.think_n] if thinking else all_items
        verifier.score((warmup[: verifier.think_batch] if batched else warmup[:1]) if thinking else warmup)
        torch.cuda.synchronize()
        time.sleep(3)
        t0 = time.time()
        time.sleep(10)
        idle = meter.window(t0, time.time())
        for repeat in range(args.think_repeats if thinking else args.repeats):
            passes_before = verifier.forward_passes
            tokens_before = getattr(verifier, "generated_tokens", 0)
            torch.cuda.synchronize()
            t0 = time.time()
            decisions = verifier.score(items)
            torch.cuda.synchronize()
            t1 = time.time()
            power = meter.window(t0, t1)
            seconds = t1 - t0
            row = {"validator": name, "repeat": repeat, "decisions": len(decisions),
                   "forward_passes": verifier.forward_passes - passes_before, "seconds": seconds,
                   "generated_tokens": getattr(verifier, "generated_tokens", 0) - tokens_before,
                   "idle_watts": idle["mean_watts"], **power,
                   "joules_above_idle": power["joules"] - idle["mean_watts"] * seconds,
                   "joules_per_decision": power["joules"] / len(decisions),
                   "joules_above_idle_per_decision": (power["joules"] - idle["mean_watts"] * seconds) / len(decisions),
                   "seconds_per_decision": seconds / len(decisions),
                   "mean_p_yes": sum(d.p_yes for d in decisions) / len(decisions)}
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        del verifier
        gc.collect()
        torch.cuda.empty_cache()
    meter.stop()

    (out_dir / "energy_bench.json").write_text(json.dumps(
        {"n": len(all_items), "think_n": args.think_n, "think_batch_n": args.think_batch_n,
         "think_repeats": args.think_repeats, "repeats": args.repeats, "descriptions": args.descriptions, "mean_state_chars":
         sum(chars) / len(chars), "gpu": torch.cuda.get_device_name(0), "rows": rows}, indent=2) + "\n",
        encoding="utf-8")
    print("\nvalidator                 s/dec   J/dec  J/dec above idle  mean W  peak W  passes/dec  tokens/dec")
    for name in dict.fromkeys(r["validator"] for r in rows):
        rs = [r for r in rows if r["validator"] == name]
        mean = lambda key: sum(r[key] for r in rs) / len(rs)  # noqa: E731
        print(f"{name:24s} {mean('seconds_per_decision'):6.3f} {mean('joules_per_decision'):7.1f} "
              f"{mean('joules_above_idle_per_decision'):17.1f} {mean('mean_watts'):7.0f} {mean('peak_watts'):7.0f} "
              f"{mean('forward_passes') / mean('decisions'):8.1f} "
              f"{mean('generated_tokens') / mean('decisions'):8.1f}")


if __name__ == "__main__":
    main()
