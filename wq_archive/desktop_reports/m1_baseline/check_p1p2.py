import json
import pandas as pd

for arm in ("P1", "P2"):
    d = pd.read_csv(f"causal_v2/causal_v2/seed0_{arm}_fold0/predictions.csv")
    mae = (d[["p_V", "p_A", "p_D"]].to_numpy() - d[["y_V", "y_A", "y_D"]].to_numpy())
    print(arm, len(d), d["id"].nunique(), round(float(abs(mae).mean() * 4), 6))
p1 = set(pd.read_csv("causal_v2/causal_v2/seed0_P1_fold0/predictions.csv")["id"])
p2 = set(pd.read_csv("causal_v2/causal_v2/seed0_P2_fold0/predictions.csv")["id"])
print("ids same", p1 == p2, len(p1), len(p2))
