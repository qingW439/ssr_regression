cd /root/autodl-tmp/rankup_project
for j in 0 1 2 3; do
  echo "== $j"
  tail -1 "m1_v2_runs/xfit/B_s0_f2/j${j}.log" 2>/dev/null
done
