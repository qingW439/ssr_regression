#!/bin/bash
ROOT=/root/autodl-tmp/rankup_project
commit_tag() {
  d=$1; msg=$2; tag=$3
  cd "$ROOT/$d" || return 1
  echo "== $d"
  if [ -n "$(git status --porcelain)" ]; then
    git add -A
    git -c user.email=vad@local -c user.name=vad commit -m "$msg" 2>&1 | tail -2
  else
    echo "  (clean, nothing to commit)"
  fi
  if git rev-parse "$tag" >/dev/null 2>&1; then
    echo "  tag $tag already exists"
  else
    git tag -a "$tag" -m "$msg" && echo "  tagged $tag"
  fi
  git log -1 --oneline
  echo
}
commit_tag Semi-Supervised-Regression-cpr "record: CPR 3-seed metrics snapshot (C1/M1/A1)" "cpr-nogo-20261029"
commit_tag Semi-Supervised-Regression-lcrankup "record: P0 ablation + 250/500/1000 three-seed metrics snapshot" "p0-snapshot-20261029"
commit_tag Semi-Supervised-Regression-vadswap "record: main/baseline/test metrics snapshot" "vadswap-main-20261029"
