"""Summary of pipeline runs: python scripts/summarize_runs.py <runs dir> [...]. One line per mode."""
import collections
import json
import sys
from pathlib import Path

rows = collections.defaultdict(list)
for d in sys.argv[1:]:
    for f in sorted(Path(d).rglob("result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        app, mode, seed = f.parent.name.rsplit("_", 2)
        i, m = r["metrics_initial"], r["metrics_final"]
        rej = sum(h["rejected"] for h in r["history"])
        mov = sum(h["moved"] for h in r["history"])
        rows[mode].append((app, seed, i, m, rej, mov, len(r["service_list_attempts"])))
        print(f"{app:17s} {mode:8s} {seed} svc={m['n_services']} lists={len(r['service_list_attempts'])} "
              f"acc {i['assignment_accuracy']:.2f}->{m['assignment_accuracy']:.2f} "
              f"mojofm {i['mojofm']:.1f}->{m['mojofm']:.1f} rejected={rej} moved={mov}")
print()
for mode, rs in sorted(rows.items()):
    n = len(rs)
    print(f"{mode:8s} runs={n} acc {sum(r[2]['assignment_accuracy'] for r in rs)/n:.3f}->"
          f"{sum(r[3]['assignment_accuracy'] for r in rs)/n:.3f} mojofm {sum(r[2]['mojofm'] for r in rs)/n:.1f}->"
          f"{sum(r[3]['mojofm'] for r in rs)/n:.1f} rejected={sum(r[4] for r in rs)} moved={sum(r[5] for r in rs)} "
          f"better={sum(r[3]['assignment_accuracy'] > r[2]['assignment_accuracy'] for r in rs)} "
          f"worse={sum(r[3]['assignment_accuracy'] < r[2]['assignment_accuracy'] for r in rs)}")
