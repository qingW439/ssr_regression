#!/bin/bash
echo "== date =="; date
echo "== mem =="; free -g | head -2
echo "== cgroup =="; cat /sys/fs/cgroup/memory.max 2>/dev/null
echo "== probe procs =="
ps -eo pid,etime,pcpu,pmem,rss,cmd | grep -E 'probe_anchor|train_acvr|train_rankup3d' | grep -v grep || echo "none"
echo "== gpu =="
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
echo "== outputs =="
ls -la /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-acvr/outputs/ 2>/dev/null || echo "no outputs"
echo "== probe log tail =="
tail -8 /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-acvr/logs/arcl_probe.log 2>/dev/null || echo "no log"
