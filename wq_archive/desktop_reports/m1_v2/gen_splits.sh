set -e
cd /root/autodl-tmp/rankup_project
PY=envs/rankup/bin/python
for s in 0; do
  for f in 0 1; do
    $PY m1_v2/make_xfit_splits.py --phase A --seed $s --fold $f
    $PY m1_v2/make_xfit_splits.py --phase B --seed $s --fold $f
  done
done
echo '--- A_s0_f0 split ---'
head -40 m1_v2_assets/splits/A_s0_f0/split.json
