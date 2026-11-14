import json
from collections import Counter

for arm in ("LU", "LL"):
    p = f"phase8/causal_phase8/seed0_{arm}_fold0/pair_map_{arm}.json"
    d = json.load(open(p))
    rows = d["rows"]
    cs = [r["cosine"] for r in rows]
    ids = [r["partner_id"] for r in rows]
    c = Counter(ids)
    print(arm, "n", len(rows), "unique", len(c), "max_reuse", max(c.values()),
          "reuse_hist", dict(sorted(Counter(c.values()).items())),
          "cos_mean", round(sum(cs) / len(cs), 4), "min", round(min(cs), 4), "max", round(max(cs), 4))
