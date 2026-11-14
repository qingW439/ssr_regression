#!/usr/bin/env python3
import json
import collections
from pathlib import Path

OUT = Path("/root/autodl-tmp/rankup_project/cleanup_20261103")
assets = [json.loads(l) for l in (OUT / "assets.jsonl").read_text().splitlines() if l.strip()]
agg = collections.defaultdict(lambda: [0, 0])
for a in assets:
    k = (a["tier"], a["cluster"])
    agg[k][0] += 1
    agg[k][1] += max(a["bytes"], 0)

tier = collections.defaultdict(lambda: [0, 0])
for (t, c), (n, b) in agg.items():
    tier[t][0] += n
    tier[t][1] += b

print(f"{'tier':<10}{'cluster':<28}{'files':>6}{'GB':>10}")
for (t, c), (n, b) in sorted(agg.items()):
    print(f"{t:<10}{c:<28}{n:>6}{b/2**30:>10.2f}")
print("-" * 54)
for t, (n, b) in sorted(tier.items()):
    print(f"{t:<10}{'TOTAL':<28}{n:>6}{b/2**30:>10.2f}")

print("\nP0 by repo / run group:")
repo = collections.defaultdict(lambda: [0, 0])
for a in assets:
    if a["tier"] != "P0":
        continue
    parts = a["path"].split("/")
    top = parts[0].replace("Semi-Supervised-Regression", "SSR")
    key = top + " / " + (parts[3] if len(parts) > 3 else "")
    repo[key][0] += 1
    repo[key][1] += max(a["bytes"], 0)
for k, (n, b) in sorted(repo.items(), key=lambda x: -x[1][1]):
    print(f"{k:<50}{n:>4}{b/2**30:>9.2f}")

man = json.loads((OUT / "deletion_manifest.json").read_text())
print(f"\nmanifest: {len(man['files'])} files, {man['bytes']/2**30:.2f} GB")
