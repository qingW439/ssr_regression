import glob, json, os
import numpy as np
import pandas as pd

base = "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0"
paths = {
    "sup96": os.path.join(base, "sup96/oof_predictions.parquet"),
    "p0": os.path.join(base, "p0_teacher/oof_predictions.parquet"),
    "p0_fgrc": os.path.join(base, "p0_fgrc_w0.05/oof_predictions.parquet"),
    "repcon": os.path.join(base, "c2_repcon_w0.1/oof_predictions.parquet"),
    "repcon_shuf": os.path.join(base, "c2_repcon_shuf_w0.1/oof_predictions.parquet"),
    "p0_uniform": os.path.join(base, "p0_uniform/oof_predictions.parquet"),
    "p0_a1": os.path.join(base, "p0_a1/oof_predictions.parquet"),
    "p0_a1_shuf": os.path.join(base, "p0_a1_shuf/oof_predictions.parquet"),
}
first = pd.read_parquet(paths["sup96"])
print("columns:", list(first.columns))
print(first.head(3).to_string())
print("shape", first.shape)

def metrics(df):
    out = {}
    for d in ["V","A","D"]:
        y = df[f"y_{d}"].to_numpy(float)
        p = df[f"raw_{d}"].to_numpy(float)
        mae = np.mean(np.abs(y-p))
        r = np.corrcoef(y,p)[0,1]
        sd = np.std(p)/np.std(y)
        ccc = 2*r*np.std(y)*np.std(p)/(np.var(y)+np.var(p)+(np.mean(y)-np.mean(p))**2)
        r2 = 1 - np.sum((y-p)**2)/np.sum((y-np.mean(y))**2)
        out[d] = dict(mae=float(mae), r=float(r), ccc=float(ccc), r2=float(r2), gamma=float(sd), pred_std=float(np.std(p)), true_std=float(np.std(y)))
    out["macro"] = {k: float(np.mean([out[d][k] for d in "VAD"])) for k in ["mae","r","ccc","r2","gamma"]}
    return out

for name, p in paths.items():
    if not os.path.exists(p):
        print(name, "MISSING"); continue
    df = pd.read_parquet(p)
    m = metrics(df)
    print(f"{name:12s} MAE={m['macro']['mae']:.6f} r={m['macro']['r']:.4f} CCC={m['macro']['ccc']:.4f} R2={m['macro']['r2']:.4f} gamma={m['macro']['gamma']:.4f} n={len(df)}")
    print("   per-dim MAE/CCC:", {d:(round(m[d]['mae'],4),round(m[d]['ccc'],4)) for d in "VAD"})
