#!/bin/bash
set -e
ls -l /root/autodl-tmp/rankup_project/pretrained/roberta-base-dapt
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import json
p="/root/autodl-tmp/rankup_project/pretrained/roberta-base-dapt/config.json"
print(json.load(open(p)))
PY
