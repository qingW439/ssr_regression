#!/bin/bash
set -e
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa
git add docs/M1_APA_RESULT_20261106.md
git -c user.name="M1 Worker" -c user.email="m1@local" commit -m "result apa seed0 fold0 pilot no-go at CI"
git log --oneline -2
