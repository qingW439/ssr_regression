#!/bin/bash
# Harness Supervisor: adopts an already-running 135-unit queue, then runs B-F.
# Mutex lock prevents a second supervisor. State is persisted to JSON.
set -u
ROOT=/root/autodl-tmp/rankup_project
REPO=$ROOT/04_Shared/repositories/wq_m1
LOG=$ROOT/matched/logs_250_1000
STATE=$LOG/harness_state.json
LOCK=$LOG/harness.lock
PY=$ROOT/envs/rankup/bin/python
mkdir -p "$LOG"
exec 9>"$LOCK"
if ! flock -n 9; then echo "SUPERVISOR_ALREADY_RUNNING"; exit 0; fi

st() { echo "$1" > "$STATE"; }
count_done() {
  local n1 n2
  n1=$(find "$ROOT/matched/formal/lb250" "$ROOT/matched/formal/lb1000" -name result.json 2>/dev/null | wc -l)
  n2=$(ls "$ROOT/m1_clean_final/formal/lb1000/init-uvr_clean/target-gauss/students"/hpl_s*_f*/result.json 2>/dev/null | wc -l)
  echo $((n1+n2))
}
queue_pid() { pgrep -f 'bash tools/queue/run_compare_250_1000.sh' | head -1; }
train_pid() { pgrep -f 'train_m1_clean|train_mean_teacher|train_rankuprda|train_rcus|train_hpl' | head -1; }

stage_a() {
  st '{"stage":"A","note":"adopt queue"}'
  local n
  while true; do
    n=$(count_done)
    if [ "$n" -ge 135 ]; then st "{\"stage\":\"A_DONE\",\"n\":$n}"; return 0; fi
    if [ -z "$(queue_pid)" ] && [ -z "$(train_pid)" ]; then
      echo "[SUPERVISOR] queue+child gone at n=$n; restarting $(date '+%F %T')" >> "$LOG/queue.log"
      ( cd "$REPO" && bash tools/queue/run_compare_250_1000.sh >> "$LOG/queue.log" 2>&1 ) &
      sleep 20
    fi
    sleep 60
  done
}

stage_b() {
  st '{"stage":"B"}'
  ( cd "$REPO" && $PY tools/compare_results.py ) > "$LOG/compare_results_8model.log" 2>&1
}

stage_c() {
  st '{"stage":"C"}'
  ( cd "$REPO" && PYTHONPATH=$REPO:$REPO/src:$REPO/src/hdtm:$REPO/src/matched \
      $PY src/matched/train_srv_slstm.py --budget 250 --seed 0 --fold 0 --steps 2 --readout-steps 2 --device cuda ) > "$LOG/srv_gpu_admission.log" 2>&1
  local rc=$?
  rm -rf "$ROOT/matched/formal/lb250/srv_slstm/srv_slstm_b250_s0_f0"
  return $rc
}

stage_d() {
  st '{"stage":"D"}'
  ( cd "$REPO" && bash tools/queue/run_srv_queue.sh ) > "$LOG/srv_queue.log" 2>&1
}

stage_e() {
  st '{"stage":"E"}'
  ( cd "$REPO" && $PY tools/compare_results.py ) > "$LOG/compare_results_9model.log" 2>&1
}

stage_f() {
  st '{"stage":"F"}'
  ( cd "$REPO" && git add -A && \
    git -c user.name="WQ Research Archiver" -c user.email="wq-archive@local" \
      commit -m "archive: main comparison 135 units + SRV-SLSTM 45 units" && \
    git tag -a "wq-m1-expansion-$(date +%Y%m%d)" -m "first-innovation main comparison complete" ) > "$LOG/archive.log" 2>&1
}

st '{"stage":"START"}'
stage_a
stage_b
stage_c
stage_d
stage_e
stage_f
st '{"stage":"DONE"}'
