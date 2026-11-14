set -e
cd /root/autodl-tmp/rankup_project
PY=envs/rankup/bin/python
for s in 0 1 2; do
  for f in 0 1 2 3 4; do
    $PY m1_v2/make_targets.py --seed "$s" --fold "$f" --out "m1_v2_assets/targets/B_s${s}_f${f}.npz"
  done
done
