set -e
cd /root/autodl-tmp/rankup_project
for d in m1_v2_runs/xfit/*/*; do
  if [ ! -f "$d/base.pth" ]; then rm -rf "$d"; fi
done
ls m1_v2_runs/xfit/*/ || true
nohup bash m1_v2/run_xfit_units.sh > m1_v2_runs/xfit_batch.log 2>&1 &
echo launched
sleep 8
tail -8 m1_v2_runs/xfit_batch.log
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
