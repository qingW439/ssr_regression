#!/bin/bash
# Server-side: block until the finalizer writes DONE.json, emitting heartbeats.
for i in $(seq 1 720); do
  if [ -f /root/autodl-tmp/rankup_project/matched/reports/DONE.json ]; then
    echo "=== DONE ==="
    cat /root/autodl-tmp/rankup_project/matched/reports/DONE.json
    exit 0
  fi
  echo "tick $(date +%T) n=$(find /root/autodl-tmp/rankup_project/matched/formal/lb500 -name result.json 2>/dev/null | wc -l)"
  sleep 30
done
echo "TIMEOUT waiting for DONE.json"
