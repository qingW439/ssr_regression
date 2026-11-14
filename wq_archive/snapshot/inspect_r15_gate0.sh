#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import json
g=json.load(open("outputs/apa/gate0/gate0.json"))
print(json.dumps(g["checks"],indent=2))
print(json.dumps(g["stats"],indent=2))
PY
wc -l outputs/apa/gate0/paraphrases.jsonl outputs/apa/gate0/random_paraphrases.jsonl
sha256sum outputs/apa/gate0/gate0.json outputs/apa/gate0/run_config.json
