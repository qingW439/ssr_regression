cd /root/autodl-tmp/rankup_project
envs/rankup/bin/python - <<'PY'
import pandas as pd, numpy as np
u=pd.read_parquet('data/emobank_processed/lb500_s0/train_ulb.parquet')
print(u.columns.tolist(), len(u))
for t in u.text.head(8): print('---',t[:300])
lex=pd.read_csv('data/nrc_vad/NRC-VAD_valence_English.tsv',sep='\t')
print(lex.columns.tolist(), len(lex)); print(lex.head())
PY
