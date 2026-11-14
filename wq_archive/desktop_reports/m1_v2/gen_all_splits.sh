set -e
cd /root/autodl-tmp/rankup_project
PY=envs/rankup/bin/python
for s in 0 1 2; do
  for f in 0 1 2 3 4; do
    $PY m1_v2/make_xfit_splits.py --phase B --seed $s --fold $f
  done
done
