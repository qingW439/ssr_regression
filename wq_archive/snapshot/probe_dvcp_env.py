import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers

print("torch", torch.__version__, "tf", transformers.__version__, "sk", sklearn.__version__)
p = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
print("simcse files", sorted(x.name for x in p.iterdir()))
z = np.load("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-gdro/outputs/gdro/clusters/clusters.npz",
            allow_pickle=True)
print("keys", z.files, "n_ulb", len(z["ulb_ids"]), "n_fit", len(z["fit_ids"]))
m = json.loads(Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json").read_text())
print("manifest keys", list(m.keys()), "fold0", len(m["fold_ids"]["0"]))
print("freeMB", shutil.disk_usage("/root/autodl-tmp").free // 1048576)
print("fit first", z["fit_ids"][:2])
