import json

for arm in ("P1", "P2"):
    print("==", arm)
    for s in (0, 1, 2):
        p = f"work/m1_baseline/causal/causal_p0p1p2/seed{s}_{arm}_fold0/result.json"
        d = json.load(open(p))
        print("seed", s, "rank", round(d["rank_acc"], 4), "margin", round(d["margin_mean"], 3))
        for g in d["grad_logs"]:
            print(" ", g["step"], round(g["l1_grad"], 4), round(g["arc_grad"], 4), round(g["cosine"], 3))
