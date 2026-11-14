#!/bin/bash
set -e
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
$PY - <<'PY'
import pandas as pd
p="/root/autodl-tmp/rankup_project/data/emobank_source/EmoBank/corpus/meta.tsv"
d=pd.read_csv(p, sep="\t")
print(d.columns.tolist(), len(d))
print(d.head(10).to_string())
print(d.nunique())
for c in d.columns:
    if d[c].nunique()<20: print(c, d[c].value_counts().to_dict())
PY
