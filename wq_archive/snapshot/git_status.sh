#!/bin/bash
ROOT=/root/autodl-tmp/rankup_project
for d in Semi-Supervised-Regression-vadswap Semi-Supervised-Regression-lcrankup Semi-Supervised-Regression-cpr; do
  echo "== $d"
  cd "$ROOT/$d" || continue
  git status --short | head -20
  echo "-- HEAD: $(git log -1 --oneline)"
  echo
done
