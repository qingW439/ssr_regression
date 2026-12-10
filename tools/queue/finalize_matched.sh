#!/bin/bash
# Wait for the matched queue to finish, then produce acceptance-gated final results.
set -u
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
REPO=/root/autodl-tmp/rankup_project/ssr_clean
ROOT=/root/autodl-tmp/rankup_project
R=$ROOT/matched/reports
mkdir -p "$R"
cd "$REPO"
export PYTHONPATH=$REPO:$REPO/src:$REPO/src/hdtm:$REPO/tools

for i in $(seq 1 720); do
  n=$(find "$ROOT/matched/formal/lb500" -name result.json 2>/dev/null | wc -l)
  if [ "$n" -ge 60 ]; then break; fi
  if ! pgrep -f 'run_matched_queue.sh' >/dev/null 2>&1; then break; fi
  sleep 30
done

n=$(find "$ROOT/matched/formal/lb500" -name result.json 2>/dev/null | wc -l)
{
  echo "=== final reader $(date '+%F %T') n=$n ==="
  $PY tools/matched_results.py 2>&1
  echo "=== render ==="
  $PY tools/render_final_tables.py 2>&1
} > "$ROOT/matched/logs/final_reader.log" 2>&1

printf '{"done": true, "result_units": %s, "time": "%s"}\n' "$n" "$(date '+%F %T')" > "$R/DONE.json"
cat "$R/DONE.json"
