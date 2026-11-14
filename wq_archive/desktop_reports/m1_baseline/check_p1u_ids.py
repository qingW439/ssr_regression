import pandas as pd

p1 = pd.read_csv("causal_v2/causal_v2/seed0_P1_fold0/predictions.csv")
p2 = pd.read_csv("causal_v2/causal_v2/seed0_P2_fold0/predictions.csv")
u = pd.read_csv("causal_v2/seed0_P1U_fold0_predictions.csv")
print("n", len(u), "ids p1", set(u.id) == set(p1.id), "ids p2", set(u.id) == set(p2.id))
