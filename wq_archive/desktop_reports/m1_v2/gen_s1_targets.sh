set -e
cd /root/autodl-tmp/rankup_project
for f in 0 1 2 3 4; do
  envs/rankup/bin/python m1_v2/make_targets.py --seed 1 --fold "$f" --out "m1_v2_assets/targets/B_s1_f${f}.npz" > "m1_v2_assets/targets/B_s1_f${f}.log" 2>&1
  echo "target s1 f${f} done"
done
