cd /root/autodl-tmp/rankup_project
for f in m1_v2_runs/xfit/A_s0_f0/j1.log m1_v2_runs/xfit/A_s0_f0/j2.log m1_v2_runs/xfit/A_s0_f0/j3.log m1_v2_runs/xfit/B_s0_f0/j0.log; do
  echo "== $f"
  tail -2 "$f" 2>/dev/null
done
